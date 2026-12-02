from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger

from app.analyzer import run_command
from app.config import Settings


# Floor for the plausibility check in extract_rpu, in bytes of RPU per second
# of video. Real Profile 7 remuxes measure ~4800; a truncated extraction that
# still exited 0 measured 2.
_RPU_MIN_BYTES_PER_SECOND = 50


def _duration_seconds(settings: Settings, source: Path) -> float:
    """Runtime of `source` in seconds, or 0.0 when it cannot be read."""
    try:
        rc, out = run_command(
            [settings.tool_path("ffprobe"), "-v", "error", "-show_entries",
             "format=duration", "-of", "default=nw=1:nk=1", str(source)],
            timeout=120)
        return float(out.strip().splitlines()[-1]) if rc == 0 and out.strip() else 0.0
    except Exception:  # noqa: BLE001 - a missing duration must not fail the job
        return 0.0


def extract_rpu(settings: Settings, source: Path, dest: Path, profile: int) -> bool:
    """Extract the Dolby Vision RPU into a standalone .rpu file for archival."""
    dovi = settings.tool_path("dovi_tool")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    try:
        # Always through ffmpeg, never dovi_tool's own Matroska reader. Handing
        # it an .mkv directly looks like the obvious thing and silently
        # extracts almost nothing on some remuxes: on a 46-minute Blu-ray
        # remux written by DVDFab it stopped after about 29 frames, wrote
        # 5819 bytes, exited 0 and printed no warning, so `rc == 0 and size >
        # 0` called it a success. The same file through this pipe gives
        # 13,389,697 bytes in 54s, and a 120-second cut of it - remuxed by
        # ffmpeg, which normalises whatever the parser trips on - extracts
        # correctly either way, which is what hid this for a whole season.
        #
        # NB dovi_tool's "-o -" does NOT mean stdout: it creates a file named
        # "-" while its actual stdout only carries log lines. So point -o at
        # the real destination file.
        ffmpeg = settings.tool_path("ffmpeg")
        proc_in = subprocess.Popen(
            [ffmpeg, "-loglevel", "error", "-i", str(source),
             "-c:v", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        try:
            proc = subprocess.run(
                [dovi, "extract-rpu", "-", "-o", str(dest)],
                stdin=proc_in.stdout,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=1800,
            )
            rc, out = proc.returncode, (proc.stderr or b"").decode(errors="replace")
        finally:
            # Drop the parent's copy of the pipe so ffmpeg gets EPIPE when
            # dovi_tool exits, then make sure it is gone: without this an
            # early dovi_tool exit leaves ffmpeg blocked on a full pipe,
            # decoding a whole 4K movie into nothing.
            if proc_in.stdout:
                proc_in.stdout.close()
            try:
                proc_in.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc_in.kill()
                proc_in.wait(timeout=10)
        if rc != 0 or not dest.exists() or dest.stat().st_size == 0:
            logger.error("RPU extraction failed for {}: {}", source, out[-500:])
            if dest.exists():
                dest.unlink()
            return False
        size = dest.stat().st_size
        # An RPU carries per-frame metadata, so its size tracks the runtime.
        # Measured on P7 FEL remuxes it runs about 4.8KB per second of video;
        # the silent truncation above came to 2 bytes per second. Anything
        # under this floor did not extract, whatever the exit code said - and
        # saying so is the whole point, because the failure it exists for
        # produced a valid, parseable, useless file.
        secs = _duration_seconds(settings, source)
        if secs and size < _RPU_MIN_BYTES_PER_SECOND * secs:
            logger.error(
                "RPU extraction produced {} bytes for {:.0f}s of {} - about {:.1f} "
                "bytes/second against the {} floor. The file is a valid RPU but "
                "covers only the opening frames; treating it as a failure.",
                size, secs, source.name, size / secs, _RPU_MIN_BYTES_PER_SECOND)
            dest.unlink(missing_ok=True)
            return False
        logger.info("Extracted RPU from {} -> {} ({} bytes)", source, dest, size)
        return True
    except Exception as e:  # noqa: BLE001
        logger.error("RPU extraction error for {}: {}", source, e)
        return False


def dv_apply_chain(settings: Settings) -> Tuple[List[str], str]:
    """(ffmpeg pre-input args, filter chain) that applies a Dolby Vision RPU.

    libplacebo is the only thing in ffmpeg that can APPLY an RPU - dovi_rpu can
    only strip or compress the metadata, and the hevc decoder has no switch for
    it - so a Profile 5 base layer (ICtCp) has no other route to HDR10.

    `-init_hw_device vulkan=vk` + `-filter_hw_device` gives libplacebo a device:
    the host GPU when one is passed into the container, Mesa's lavapipe software
    renderer when not. `format=` on both sides of the hwupload/hwdownload pair
    keeps the hwframe sw-formats consistent, and it must stay 10-bit - nv12 is
    8 bits per component and truncating there quantises the base layer BEFORE
    the mapping is applied, baking banding into a PQ signal.

    range=tv, because the P5 base layer is full range and libplacebo's output
    range is otherwise whatever the filter graph negotiates. Into FFV1 that
    came out limited, frame-identical to this chain (framemd5, 2026-12-02);
    saying so keeps every reader - the encoder, a shard, the grain service's
    raw reads - on the same, standard HDR10 range.
    """
    device = (settings.transcode.dovi.vulkan_device or "").strip()
    pre = [
        "-init_hw_device", f"vulkan=vk:{device}" if device else "vulkan=vk",
        "-filter_hw_device", "vk",
    ]
    chain = (
        "format=yuv420p10le,hwupload,"
        "libplacebo=apply_dolbyvision=1:format=yuv420p10le"
        ":colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084:range=tv,"
        "hwdownload,format=yuv420p10le"
    )
    return pre, chain


# ---------- HDR10 static metadata of a Profile 5 source ----------
#
# A P5 stream has no HDR10 metadata outside its RPU: no VUI colour description
# (its base layer is IPTPQc2, which H.273 has no code for), no mastering display
# or content light level SEI. The DSNP WEB-DL of Alien: Earth reports nothing
# but a full colour range. So the HDR10 the conversion produces would leave
# with BT.2020/PQ tags and no static metadata at all, unless it is taken from
# the RPU - which carries exactly that, for the displays that cannot use the
# dynamic part: L6 (mastering display luminance, MaxCLL/MaxFALL as authored),
# L9 (the mastering display's primaries) and, per shot, L1 (min/avg/max PQ)
# from which a MaxCLL/MaxFALL can be measured.

# dovi_tool's names for L9's source_primary_index -> (rx, ry, gx, gy, bx, by,
# wx, wy), as dolby_vision's PREDEFINED_COLORSPACE_PRIMARIES lists them. ACES
# and the S-Gamuts are left out: no real mastering display, and coordinates
# outside the CIE diagram that a mastering display cannot express.
_L9_PRIMARIES: Dict[str, Tuple[float, ...]] = {
    "DCI-P3 D65": (0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.329),
    "BT.709": (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.329),
    "BT.2020": (0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.329),
    "SMPTE-C": (0.63, 0.34, 0.31, 0.595, 0.155, 0.07, 0.3127, 0.329),
    "BT.601": (0.64, 0.33, 0.29, 0.60, 0.15, 0.06, 0.3127, 0.329),
    "DCI-P3": (0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.314, 0.351),
}
# CM v2.9 RPUs have no L9: their mastering display is P3 D65, which is also
# what dolby_vision reads an unknown index as.
_DEFAULT_PRIMARIES = "DCI-P3 D65"

_NITS_PAIR = re.compile(r"([\d.]+)/([\d.]+) nits")


@dataclass
class Hdr10Metadata:
    """HDR10 static metadata in the plan's spellings: master_display as
    G(gx,gy)B(bx,by)R(rx,ry)WP(wx,wy)L(max,min) in x265's integer units, and
    max_cll as "MaxCLL,MaxFALL" in nits (None when nothing measured one).
    `sources` says where each part came from, for the job log."""
    master_display: str
    max_cll: Optional[str]
    sources: str


def _summary_line(text: str, prefix: str) -> Optional[str]:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return None


def _l6_entries(text: str) -> List[Tuple[float, float, int, int]]:
    """Every distinct L6 block dovi_tool lists: (min nits, max nits, MaxCLL,
    MaxFALL). One block prints on the "L6 metadata:" line itself, several
    print one per indented line under it."""
    out: List[Tuple[float, float, int, int]] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.strip().startswith("L6 metadata"):
            continue
        block = [line] + [l for l in lines[i + 1:]
                          if l.startswith("    ") and "Mastering display" in l]
        for l in block:
            m = re.search(r"Mastering display: ([\d.]+)/([\d.]+) nits\. "
                          r"MaxCLL: (\d+) nits, MaxFALL: (\d+) nits", l)
            if m:
                out.append((float(m.group(1)), float(m.group(2)),
                            int(m.group(3)), int(m.group(4))))
        break
    return out


def parse_rpu_summary(text: str) -> Optional[Hdr10Metadata]:
    """HDR10 static metadata from `dovi_tool info --summary`, or None when the
    summary has no mastering display at all.

    Mastering display luminance: the L6 block (the largest peak when there are
    several), else the source_min_pq / source_max_pq every RPU carries.
    Primaries: L9, the one covering the most frames, else P3 D65. MaxCLL /
    MaxFALL: L6 when it was authored (non-zero), else measured from L1 over
    the whole RPU, which is what dovi_tool prints and what a P5 -> HDR10
    conversion conventionally ships. Alien: Earth S01E01 has an L6 with a
    1000-nit display and MaxCLL / MaxFALL left at 0, L9 BT.2020, and L1 gives
    1000.6 / 60.1 over its first ten minutes.
    """
    l6 = [e for e in _l6_entries(text) if e[1] > 0]
    lum: Optional[Tuple[float, float]] = None
    lum_from = ""
    if l6:
        mn, mx, _, _ = max(l6, key=lambda e: e[1])
        lum, lum_from = (mx, mn), "L6"
    else:
        pairs = [(float(a), float(b)) for a, b in
                 _NITS_PAIR.findall(_summary_line(text, "RPU mastering display:") or "")]
        pairs = [p for p in pairs if p[1] > 0]
        if pairs:
            mn, mx = max(pairs, key=lambda p: p[1])
            lum, lum_from = (mx, mn), "RPU source range"
    if lum is None:
        return None

    prim_name, prim_from = _DEFAULT_PRIMARIES, "default P3 D65"
    l9 = _summary_line(text, "L9 MDP:")
    if l9:
        best = None
        for part in l9.split(","):
            m = re.match(r"\s*(.+?)(?:\s+\((\d+)\))?\s*$", part)
            if not m:
                continue
            frames = int(m.group(2)) if m.group(2) else float("inf")
            if best is None or frames > best[1]:
                best = (m.group(1), frames)
        if best is not None and best[0] in _L9_PRIMARIES:
            prim_name, prim_from = best[0], f"L9 {best[0]}"
    rx, ry, gx, gy, bx, by, wx, wy = _L9_PRIMARIES[prim_name]

    def c(v: float) -> int:          # chromaticity in 0.00002 units
        return int(round(v * 50000))

    def n(v: float) -> int:          # luminance in 0.0001 cd/m2 units
        return int(round(v * 10000))

    md = (f"G({c(gx)},{c(gy)})B({c(bx)},{c(by)})R({c(rx)},{c(ry)})"
          f"WP({c(wx)},{c(wy)})L({n(lum[0])},{n(lum[1])})")

    cll: Optional[str] = None
    cll_from = "none"
    authored = [(e[2], e[3]) for e in l6 if e[2] > 0 and e[3] > 0]
    if authored:
        cll = "{},{}".format(*max(authored))
        cll_from = "L6"
    else:
        m = re.search(r"MaxCLL: ([\d.]+) nits, MaxFALL: ([\d.]+) nits",
                      _summary_line(text, "RPU content light level (L1):") or "")
        if m and float(m.group(1)) > 0:
            cll = f"{int(round(float(m.group(1))))},{int(round(float(m.group(2))))}"
            cll_from = "L1"
    return Hdr10Metadata(md, cll, f"luminance {lum_from}, primaries {prim_from}, "
                                  f"MaxCLL/MaxFALL {cll_from}")


def rpu_hdr10_metadata(settings: Settings, rpu: Path) -> Optional[Hdr10Metadata]:
    """HDR10 static metadata from an extracted RPU file, or None when dovi_tool
    cannot summarise it. Parses the whole RPU (seconds for an episode), so the
    MaxCLL / MaxFALL measured from L1 covers every frame."""
    rc, out = run_command([settings.tool_path("dovi_tool"), "info", "-i", str(rpu),
                           "--summary"], timeout=600)
    if rc != 0:
        logger.warning("dovi_tool could not summarise {}: {}", rpu.name, out[-300:])
        return None
    meta = parse_rpu_summary(out)
    if meta is None:
        logger.warning("the RPU summary of {} has no mastering display", rpu.name)
    return meta


def svt_hdr_params(master_display: Optional[str], max_cll: Optional[str]) -> Dict[str, str]:
    """SVT-AV1 parameters writing this HDR10 metadata into the AV1 stream as
    metadata OBUs - where players and TVs that read the bitstream look for it,
    and where an HDR10 source's own SEI ends up through ffmpeg (see
    grain._copy_hdr10). A P5 source has no such SEI to hand over, so it is
    said explicitly. Real units, as SVT-AV1's parser takes them."""
    from app.transcoder import _parse_master_display  # local import avoids a cycle

    params: Dict[str, str] = {}
    fields = _parse_master_display(master_display) if master_display else None
    if fields:
        def xy(name: str) -> str:
            return (f"{fields[f'chromaticity-coordinates-{name}-x']:.4f},"
                    f"{fields[f'chromaticity-coordinates-{name}-y']:.4f}")
        params["mastering-display"] = (
            f"G({xy('green')})B({xy('blue')})R({xy('red')})"
            f"WP({fields['white-coordinates-x']:.4f},{fields['white-coordinates-y']:.4f})"
            f"L({fields['max-luminance']:.4f},{fields['min-luminance']:.4f})")
    if max_cll:
        try:
            a, b = (int(float(v)) for v in str(max_cll).split(","))
            params["content-light"] = f"{a},{b}"
        except ValueError:
            pass
    return params


def convert_p5_to_hdr10(settings: Settings, source: str, out: str,
                        method: str = "libplacebo") -> Optional[str]:
    """Convert a whole Dolby Vision Profile 5 BL (ICtCp) into an HDR10 file.

    Writes a lossless FFV1 10-bit Matroska, which at 4K runs to ~100GB for a
    45-minute episode. The shot-based engine avoids it entirely by converting
    one shot at a time (see optimizer); this whole-file path is what the av1an
    engine needs, since av1an owns its own chunking.
    """
    pre, filt = dv_apply_chain(settings)
    cmd = [
        settings.tool_path("ffmpeg"), "-y", "-loglevel", "error",
        *pre,
        "-i", source,
        "-vf", filt,
        "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv420p10le",
        "-f", "matroska",
        "-an", "-sn",
        str(out),
    ]
    rc, log = run_command(cmd, timeout=3600 * 6)
    if rc != 0 or not Path(out).exists():
        if rc != 0:
            logger.error("P5->HDR10 conversion failed: {}", log[-800:])
        else:
            logger.error("P5->HDR10 conversion produced no output")
        return None
    return str(out)


