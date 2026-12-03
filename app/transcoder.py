from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from loguru import logger

from app.analyzer import MediaInfo, _mastering_display, _max_cll, analyze
from app.config import Settings, VideoParams
from app.decisions import TranscodePlan


class TranscodeError(Exception):
    pass


def _to_svt_flags(params: str) -> str:
    """Normalize "key=value key=value" input to "--key value --key value".
    Also accepts "--key=value" and converts to "--key value".

    av1an forwards --probe-video-params verbatim to the encoder binary, and
    SvtAv1EncApp (SVT-AV1 v4) only accepts the "--key value" form.
    """
    parts = []
    for tok in params.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            # If key already starts with '-', don't add another '--'
            if k.startswith("-"):
                parts.append(f"{k} {v}")
            else:
                parts.append(f"--{k} {v}")
        else:
            parts.append(tok)
    return " ".join(parts)


def av1_video_params(video: VideoParams) -> List[str]:
    """svt-av1 flags passed via av1an --video-params."""
    parts = [
        f"--preset {video.preset}",
        f"--crf {video.crf}",
        f"--keyint {video.keyint}",
        f"--tune {video.tune}",
    ]
    if video.film_grain:
        parts.append(f"--film-grain {video.film_grain}")
        if not video.film_grain_denoise:
            parts.append("--film-grain-denoise 0")
    if video.additional_video_params:
        parts.append(_to_svt_flags(video.additional_video_params))
    return parts


def build_av1an_cmd(
    settings: Settings,
    video: VideoParams,
    src_input: Path,
    output: Path,
    tempdir: Path,
    scenes: Optional[str] = None,
    workers: Optional[int] = None,
) -> List[str]:
    av1an = settings.tool_path("av1an")
    cmd = [
        av1an, "-i", str(src_input), "-o", str(output),
        "--encoder", "svt-av1",
        "--video-params", " ".join(av1_video_params(video)),
        "--pix-format", video.pixel_format,
        "--min-scene-len", str(video.min_scene_len),
        "-y",
    ]
    if video.target_quality:
        # Per-scene target quality: av1an picks a per-chunk quantizer to hit
        # the target metric score (--crf in video-params is the search start).
        cmd += ["--target-quality", video.target_quality]
        cmd += ["--vmaf-path", "/usr/share/model/vmaf_v0.6.1.json"]
        if video.probes:
            cmd += ["--probes", str(video.probes)]
        if video.probing_rate:
            cmd += ["--probing-rate", str(video.probing_rate)]
        if video.probe_res:
            cmd += ["--probe-res", video.probe_res]
        if video.probing_vmaf_features:
            cmd += ["--probing-vmaf-features", *video.probing_vmaf_features.split()]
        if video.vmaf_threads:
            cmd += ["--vmaf-threads", str(video.vmaf_threads)]
        if video.probe_video_params:
            # SvtAv1EncApp only accepts "--key value" style args; av1an passes
            # probe params through verbatim, so normalize "key=value" input.
            cmd += ["--probe-video-params", _to_svt_flags(video.probe_video_params)]
    if workers:
        cmd += ["--workers", str(workers)]
    # `video`, not settings.transcode.video: every other flag here comes from
    # the preset this job was given, and reading the global one meant a
    # preset's own extra_split_sec was never applied - the default preset's
    # value was used for every preset.
    if video.extra_split_sec:
        cmd += ["--extra-split-sec", str(video.extra_split_sec)]
    if scenes:
        cmd += ["--scenes", scenes]
    if video.passes > 1:
        cmd += ["--passes", str(video.passes)]
    cmd += ["--temp", str(tempdir)]
    return cmd


def run_av1an(
    cmd: List[str],
    log_path: Optional[Path] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
    stage_cb: Optional[Callable[[str], None]] = None,
) -> None:
    """Run av1an under a pty, streaming stdout to log, reporting progress %.

    av1an only renders its progress bar when stdout is a terminal, so it is
    started on a pty (master/slave pair): the slave is the child's stdout, the
    parent drains the stream. Progress lines like "NN% frames/total" are parsed
    and forwarded to progress_cb. Cancel is honored by polling both the pty
    and the cancel flag, killing the whole process group on cancel.

    For "--target-quality" jobs the VMAF probe phase runs silently on the pty:
    progress is then derived from the per-chunk probe files that av1an writes
    into its temp dir (split/v_AAAAA_<q>.ivf): each new chunk index means one
    more chunk has been probed. The chunk count is known from av1an's scenecut
    line ("found N scene(s) [with extra_splits (..): M scene(s)]" where M is
    the final chunk count, or N when no extra splits), so the probe progress is
    reported as (chunks probed / total chunks). Once the real encode progress
    bar appears the probe phase ends and normal frame-based progress resumes.
    """
    import pty  # noqa: PLC0415

    env = dict(os.environ)
    env.setdefault("AV1AN_LOG_LEVEL", "info")
    # enable full backtrace for panics
    env["RUST_BACKTRACE"] = "full"
    logger.debug("av1an env: {}", env)
    log_handle = open(log_path, "w", buffering=1) if log_path else None
    proc: Optional[subprocess.Popen] = None
    master_fd: Optional[int] = None

    def _read_available() -> str:
        """Non-blocking read of everything currently buffered on the pty."""
        out = []
        while True:
            try:
                chunk = os.read(master_fd, 65536)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            if not chunk:
                break
            out.append(chunk)
        return b"".join(out).decode("utf-8", errors="replace")

    try:
        master_fd, slave_fd = pty.openpty()
        os.set_blocking(master_fd, False)
        proc = subprocess.Popen(
            cmd,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            start_new_session=True,  # own process group so we can kill children
        )
        os.close(slave_fd)

        buf = ""
        last_report: float = -1.0
        last_done: Optional[int] = None
        last_stage: Optional[str] = None
        last_output = time.monotonic()
        # target-quality probe tracking: av1an silently runs VMAF probes per
        # chunk, writing split/v_AAAAA_<q>.ivf files. The last probed chunk
        # index is our probe progress denominator-free numerator.
        probing: bool = "--target-quality" in cmd
        probe_total_chunks: Optional[int] = None
        probe_done_chunks: int = 0
        probe_last_pct: float = -1.0
        temp_dir: Optional[Path] = None
        for i, arg in enumerate(cmd):
            if arg == "--temp" and i + 1 < len(cmd):
                temp_dir = Path(cmd[i + 1])
                break
        while True:
            if cancel_flag and cancel_flag():
                logger.info("Cancel requested - terminating av1an pid {}", proc.pid)
                _terminate_proc(proc)
                raise TranscodeError("Job cancelled by user")
            # drain whatever the pty has buffered
            raw = _read_available()
            if raw:
                last_output = time.monotonic()
                buf += raw
            # split on newlines; keep a trailing partial line as buf
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.rstrip("\r")
                # progress bar redraws combine many \r-separated states into one
                # line: keep only the latest redraw for the log
                if "\r" in line:
                    line = line.rsplit("\r", 1)[-1]
                clean = _strip_ansi(line)
                if log_handle and clean:
                    log_handle.write(clean + "\n")
                last_output = time.monotonic()
                if progress_cb:
                    stats = parse_progress_stats(clean)
                    if stats and stats["pct"] > last_report:
                        progress_cb(stats["pct"], stats)
                        last_report = stats["pct"]
                logger.debug("av1an: {}", clean)
                # surface av1an milestones at INFO so stage transitions are visible
                if any(k in clean for k in ("Scene detection", "scenecut", "Encoding", "Queue", "Params", "Worker")):
                    logger.info("av1an: {}", clean)
                # report coarse stage to the UI: scenedetect -> probing -> encoding
                if stage_cb:
                    new_stage = None
                    if "Scene detection" in clean:
                        new_stage = "scenedetect"
                    elif "scenecut" in clean:
                        # scene detection finished: VMAF probing begins now
                        new_stage = "probing"
                    elif "Chunking" in clean or "Queue" in clean:
                        # chunk queue built: probing done, real encoding starts
                        new_stage = "encoding"
                        probing = False
                    if new_stage and new_stage != last_stage:
                        stage_cb(new_stage)
                        last_stage = new_stage
                        # the progress bar restarts from 0 at each stage:
                        # allow the fresh lower % to be reported
                        last_report = -1.0
                        last_done = None
                # av1an's chunk count is the denominator for probe progress.
                # Two sources, whichever appears first:
                #   scenecut: found 4 scene(s) [with extra_splits (300 frames): 5 scene(s)]
                #   Queue 5 Workers ...   (workers line has total chunk count)
                if probing and probe_total_chunks is None:
                    m = re.search(
                        r"scenecut: found \d+ scene\(s\)"
                        r"(?: \[with extra_splits \(\d+ frames\): (\d+) scene\(s\)\])?",
                        clean,
                    )
                    if m:
                        probe_total_chunks = int(m.group(1) or re.search(r"found (\d+)", clean).group(1))
                    else:
                        m = re.search(r"Queue (\d+) Worker", clean)
                        if m:
                            probe_total_chunks = int(m.group(1))
            # av1an's progress bar redraws in-place with \r, never \n, and can
            # accumulate in buf for the whole encode: keep only the latest
            # redraw, then scan it so the UI percentage stays current.
            if buf:
                if "\r" in buf:
                    buf = buf.rsplit("\r", 1)[-1]
                if progress_cb:
                    stats = parse_progress_stats(_strip_ansi(buf))
                    if stats:
                        # probing normally ends at the Queue line; the scene
                        # detection bar also carries fps>0, so only treat an
                        # fps>0 bar as encode progress once probing has started
                        # (stage=probing) and the pty suddenly emits frames
                        if probing and last_stage == "probing" and stats.get("fps", 0) > 0:
                            probing = False
                            last_report = -1.0
                            last_done = None
                            if stage_cb and last_stage != "encoding":
                                stage_cb("encoding")
                                last_stage = "encoding"
                        # bar restarted (new chunk): old values are stale
                        if last_done is not None and stats["done"] < last_done:
                            last_report = -1.0
                        if stats["pct"] > last_report:
                            progress_cb(stats["pct"], stats)
                            last_report = stats["pct"]
                        last_done = stats["done"]
            # VMAF probe phase: av1an emits nothing on the pty while probing, but it
            # writes a probe-encode file split/v_AAAAA_<q>.ivf as each chunk's
            # probing starts (one file per CRF sample). The set of chunk
            # indices seen so far is a reliable, monotonic probe progress.
            if probing and progress_cb and temp_dir is not None:
                probed = 0
                split_dir = temp_dir / "split"
                if split_dir.is_dir():
                    try:
                        chunks = set()
                        for p in split_dir.iterdir():
                            m = re.match(r"v_(\d{5})_", p.name)
                            if m:
                                chunks.add(int(m.group(1)))
                        probed = len(chunks)
                    except OSError:
                        pass
                if probed > probe_done_chunks:
                    probe_done_chunks = probed
                    last_output = time.monotonic()
                    # total chunk count may still be unknown while probing is
                    # in flight: report probed chunks as done/total whenever
                    # possible; progress_cb sees done>0 either way
                    if probe_total_chunks:
                        pct = min(probe_done_chunks / probe_total_chunks * 100, 99.0)
                    else:
                        pct = 0.0
                    if pct > probe_last_pct or (not probe_total_chunks and probe_done_chunks):
                        probe_last_pct = pct
                        progress_cb(
                            pct,
                            {
                                "pct": pct,
                                "done": probe_done_chunks,
                                "total": probe_total_chunks or 0,
                                "fps": 0.0,
                            },
                        )
                    if stage_cb and last_stage != "probing":
                        stage_cb("probing")
                        last_stage = "probing"
            rc = proc.poll()
            if rc is not None:
                if rc != 0:
                    # try to extract more detail from the log file
                    tail = []
                    lines = []
                    if log_path and log_path.exists():
                        try:
                            with open(log_path) as f:
                                lines = f.read().strip().splitlines()
                                tail = lines[-20:]  # last 20 lines
                        except Exception:
                            pass
                        # if log ends with "Scene detection" with no further output,
                        # likely scene detection failed
                        if len(lines) >= 1 and "Scene detection" in lines[-1]:
                            raise TranscodeError(
                                f"av1an scene detection failed (no scenes found?); exit code {rc}; "
                                f"log: {log_path}"
                            )
                    error_msg = f"av1an exited with code {rc}; log: {log_path}"
                    if tail:
                        error_msg += "\nLast log lines:\n" + "\n".join(tail[-10:])
                    raise TranscodeError(error_msg)
                break
            # watchdog: no output for 90s => log a warning (scene detection
            # on long files is single-threaded and can look stalled)
            if time.monotonic() - last_output > 90:
                pstate = "alive" if proc.poll() is None else "dead"
                logger.warning(
                    "av1an produced no output for {}s (pstate={}); cmd: {}",
                    90, pstate, " ".join(cmd),
                )
                last_output = time.monotonic()
            time.sleep(1.5)
    finally:
        if log_handle:
            log_handle.close()
        if master_fd is not None:
            try:
                os.close(master_fd)
            except OSError:
                pass
        if proc is not None and proc.poll() is None:
            logger.info("Cleaning up leftover av1an process (pid {})", proc.pid)
            _terminate_proc(proc)


def _terminate_proc(proc: "subprocess.Popen") -> None:
    """Kill av1an and its whole process group (av1an spawns ffmpeg/svt children)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=15)
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("av1an (pid {}) did not die after SIGKILL", proc.pid)


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences (colours, cursor movement) from a line."""
    return re.sub(r"\x1b(?:\[[0-9;?]*[A-Za-z]|\][^\x07\x1b]*(?:\x07|\x1b\\)|\(B|\)[0-9A-B])", "", text)


def parse_progress_stats(line: str) -> Optional[dict]:
    """Parse av1an's progress bar line into structured stats.

    Bar format (ANSI stripped): "00:00:07 [1/5 Chunks] ▐▌  60% 724/1200
    (97.15 fps, eta 5s, ...)". Returns {pct, done, total, fps} from the LAST
    redraw found (in-place redraws accumulate in one text buffer), or None.
    """
    hits = re.findall(
        r"([\d.]+)\s*%\s+(\d+)/(\d+)\s+\(([\d.]+)\s*fps",
        line,
    )
    for raw_pct, raw_done, raw_total, raw_fps in reversed(hits):
        pct = float(raw_pct)
        if 0 <= pct <= 100:
            return {
                "pct": pct,
                "done": int(raw_done),
                "total": int(raw_total),
                "fps": float(raw_fps),
            }
    return None


def run_full_transcode(
    settings: Settings,
    info: MediaInfo,
    plan: TranscodePlan,
    source: Path,
    output: Path,
    log_path: Optional[Path] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
    stage_cb: Optional[Callable[[str], None]] = None,
    resume=None,
) -> None:
    """Execute the full encode of a plan: DV preprocessing, av1an, mux, metadata.

    resume: the job's kept progress (app/resume.py Resume), or None. With it, the RPU, the grain analysis and
    denoised base, the scdet pass and every finished shot's probes and encode are kept in its directory - not
    removed by this function's cleanup - and taken from there when the job runs again."""
    from app import dovi  # local import avoids cycles

    work_dir = settings.dirs.work
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_files: List[Path] = []
    encode_input = source
    video = plan.params or settings.transcode.video

    # --- Dolby Vision pre-processing ---
    if info.dovi.present:
        dovi_cfg = settings.transcode.dovi
        # A P5 source keeps its HDR10 static metadata in the RPU and nowhere
        # else, so its RPU is read even when it is not being saved.
        p5_meta = bool(plan.p5 and dovi_cfg.enabled and settings.transcode.hdr.preserve)
        rpu_file = plan.rpu_path
        if rpu_file is None and p5_meta:
            if resume is not None:
                rpu_file = resume.dir / "p5.rpu"
            else:
                rpu_file = work_dir / f"{source.stem}.p5_{time.time_ns()}.rpu"
                tmp_files.append(rpu_file)
        rpu_ok = False
        if rpu_file is not None:
            from app import prefetch  # extracted while the job before this one encoded, when it was

            if resume is not None and resume.get("rpu") == str(rpu_file) and rpu_file.is_file() \
                    and rpu_file.stat().st_size > 0:
                rpu_ok = True
                logger.info("RPU of {} kept from before the job stopped -> {}", source.name, rpu_file)
            else:
                rpu_ok = prefetch.take_rpu(settings, source, info.dovi.profile, rpu_file)
                if rpu_ok:
                    logger.info("RPU of {} extracted ahead, while the previous job encoded -> {}",
                                source.name, rpu_file)
                else:
                    rpu_ok = dovi.extract_rpu(settings, source, rpu_file, info.dovi.profile)
                if rpu_ok and resume is not None:
                    resume.put("rpu", str(rpu_file))
            if not rpu_ok:
                logger.warning("RPU extraction failed for {}, continuing without it", source)
        if p5_meta:
            meta = dovi.rpu_hdr10_metadata(settings, rpu_file) if rpu_ok else None
            if meta is not None:
                plan.master_display = meta.master_display
                plan.max_cll = meta.max_cll or plan.max_cll
                logger.info("P5: HDR10 metadata from the RPU: mastering display {}, "
                            "MaxCLL/MaxFALL {} ({})", plan.master_display,
                            plan.max_cll, meta.sources)
            else:
                logger.warning("P5: no HDR10 metadata could be read from the RPU of {}; "
                               "the output carries the configured defaults ({}, {})",
                               source.name, plan.master_display, plan.max_cll)

        if dovi_cfg.enabled:
            if plan.p5 and video.engine == "optimizer":
                # The shot-based engine applies the RPU per shot, into tmpfs.
                # Converting the whole file up front instead would write a
                # lossless intermediate of ~100GB for a 45-minute 4K episode
                # and then re-read it 11 times per shot.
                logger.info("P5: RPU applied per shot by the optimizer engine "
                            "(no whole-file intermediate)")
            elif plan.p5:
                method = plan.p5_method
                intermediate = work_dir / f"{source.stem}.dv_p5.mkv"
                ok_file = dovi.convert_p5_to_hdr10(settings, str(source), str(intermediate), method)
                if not ok_file:
                    raise TranscodeError(f"P5->HDR10 conversion failed ({method})")
                tmp_files.append(intermediate)
                encode_input = intermediate
            elif info.dovi.profile in (7, 8):
                # Read the original: the decoder returns the base layer and
                # ignores the enhancement layer and the RPU on its own,
                # frame-identical (framemd5, software and QSV) to the
                # dovi_split=bl remux this used to write first - which cost
                # about three minutes and a 27GB write per 4K episode. The
                # RPU was saved by extract_rpu above.
                logger.info("P{}: base layer decoded in place, no remux",
                            info.dovi.profile)
            else:
                logger.warning("Unsupported DV profile {} - encoding BL directly", info.dovi.profile)

    # --- automatic grain handling: the grain service may swap in a denoised
    # intermediate here (or decide the source is not one to denoise) ---
    grain_ctx = None
    if video.grain_auto:
        from app import grain as grain_auto  # the service client stays out of other jobs' imports
        # SVT-AV1's own film grain stays off with it (both engines read plan.params)
        video = plan.params = grain_auto.without_film_grain(video)
        try:
            encode_input, grain_ctx = grain_auto.prepare(
                settings, info, video, bool(plan.p5), encode_input, work_dir, tmp_files,
                stage_cb, progress_cb, cancel_flag, log_path, resume)
        except grain_auto.GrainError as e:   # only a cancel gets here: prepare() degrades everything else
            raise TranscodeError("Job cancelled by user") from e
        if grain_ctx is not None and plan.p5:
            # the denoised intermediate was built from the converted picture
            plan.rpu_applied = True
            logger.info("P5: the denoised intermediate already has the RPU applied; "
                        "the engine reads it as HDR10")

    # --- av1an encode ---
    if resume is not None and video.engine == "optimizer":
        tempdir = resume.engine_dir()            # kept with the job's progress; resume.drop() removes it
    else:
        tempdir = work_dir / f"av1an_{time.time_ns()}"
        tempdir.mkdir(parents=True, exist_ok=True)
        tmp_files.append(tempdir)

    def on_progress(pct: float, stats: Optional[dict] = None) -> None:
        if progress_cb:
            progress_cb(pct, stats)

    # What the encode's own mux reported doing to the source's subtitle
    # streams; nothing, for an engine that does no mux of ours (av1an).
    subs_dropped = subs_added = 0
    try:
        if video.engine == "optimizer":
            from app.optimizer import run_shot_transcode

            logger.info("Starting optimizer engine (shot-based): {} -> {}", encode_input, output)
            t0 = time.monotonic()
            mux = run_shot_transcode(
                settings, info, plan, encode_input, output, tempdir,
                log_path=log_path, progress_cb=on_progress, cancel_flag=cancel_flag,
                stage_cb=stage_cb, resume=resume,
            )
            # What that mux did to the source's subtitle streams, for the
            # output check below: this engine drops the source's EMPTY
            # subtitle tracks and can add an srt companion beside an ASS one,
            # so the output's stream count is deliberately not the source's.
            # Reported by the mux, never recomputed here - _verify_output also
            # runs for the av1an engine, which does neither. A build (or a
            # test stub) that returns nothing leaves this at "changed
            # nothing", which is what the av1an branch is.
            if mux is not None:
                subs_dropped, subs_added = mux.dropped, mux.added
            logger.info("optimizer finished in {:.1f}s", time.monotonic() - t0)
            if grain_ctx is not None:
                try:
                    grain_auto.finish(settings, grain_ctx, output, mux.shots if mux is not None else (),
                                      work_dir, stage_cb, on_progress, cancel_flag)
                except grain_auto.GrainError as e:
                    # denoised and left without its grain, the output is not one to keep (and not one a
                    # retry may mistake for a finished file)
                    if output.exists():
                        try:
                            output.unlink()
                        except OSError:
                            pass
                    if cancel_flag is not None and cancel_flag():
                        raise TranscodeError("Job cancelled by user") from e
                    raise TranscodeError(f"grain synthesis failed: {e}") from e
        else:
            cmd = build_av1an_cmd(
                settings, video, encode_input, output, tempdir,
                workers=settings.workers.av1an_workers,
            )
            logger.info("Starting av1an: {} -> {}", encode_input, output)
            logger.debug("av1an full command: {}", " ".join(cmd))
            t0 = time.monotonic()
            run_av1an(cmd, log_path=log_path, progress_cb=on_progress, cancel_flag=cancel_flag,
                      stage_cb=stage_cb)
            logger.info("av1an finished in {:.1f}s", time.monotonic() - t0)

        try:
            _verify_output(settings, info, output, subs_dropped, subs_added)
        except TranscodeError:
            # A file that failed verification must not stay next to the source:
            # it is the thing that later gets mistaken for a finished archive.
            # The encode is reproducible and the job log keeps the reason.
            if output.exists():
                try:
                    output.unlink()
                except OSError:
                    pass
            raise

        # --- the header: the video track's flags, language, colour and HDR,
        # and no release group's advertising ---
        finish_metadata(settings, output, info, plan)
    finally:
        # NB: a finally, not the tail of the happy path. Every intermediate
        # here is source-sized or larger (the per-shot encodes under tempdir,
        # a stripped DV base layer, a lossless P5 convert), and a job that
        # raises is exactly the job that gets retried twice more - so leaking
        # on failure meant three copies per file that never encodes.
        _cleanup_temp(tmp_files, keep=settings.transcode.keep_temp)


# What run_full_transcode creates under dirs.work. A sweep only ever removes
# these patterns: dirs.work is a directory the operator configured and may well
# hold things this program did not put there.
_WORK_ARTEFACTS = ("av1an_*", "*.dv_p5.mkv", "*.dv_bl.mkv", "*.p5_*.rpu")
# grain_auto's denoised video, base and timestamps (app/grain.py) - also a base denoised ahead for a job that never
# ran (app/prefetch.py), ~9 GB at 4K, unless a fresh prefetch record still offers it (prefetch.kept_bases). Not when
# grain.keep_intermediate asks for the base to be kept.
_GRAIN_ARTEFACTS = ("*.grain_dn_*.mkv", "*.grain_base_*.mkv", "*.grain_ts_*.txt")


def sweep_stale_work(settings: Settings) -> int:
    """Remove working files a job left behind by never reaching its `finally`.

    _cleanup_temp runs in a finally, which covers a job that fails or is
    cancelled but NOT a process that is killed outright - a container restart,
    an OOM kill, a SIGKILL. Everything abandoned that way is source-sized or
    larger (the per-shot encodes of a 4K feature run to tens of GB, a lossless
    P5 convert to ~100GB), and nothing ever looks at dirs.work again, so the
    only thing that noticed was the disk filling up.

    Called once at startup, before any worker thread exists, so nothing matched
    here can be a tempdir a live job is still writing into. That ordering IS
    the safety argument, and it only holds for one scheduler per dirs.work:
    do not move this into a periodic loop, and do not point two running
    instances at the same work directory, without first giving this a way to
    tell a live job's tempdir from an abandoned one.
    """
    if settings.transcode.keep_temp:
        return 0
    work = settings.dirs.work
    if not work.is_dir():
        return 0
    removed = 0
    patterns = _WORK_ARTEFACTS + (() if settings.transcode.grain.keep_intermediate else _GRAIN_ARTEFACTS)
    from app import prefetch, resume

    spared = prefetch.kept_bases(settings)      # denoised ahead for a job still to come: it survives the restart
    held = resume.kept_bases(settings)          # denoised ahead, taken by a job that was stopped: its progress holds it
    for pattern in patterns:
        for path in sorted(work.glob(pattern)):
            if path in spared:
                logger.info("Kept {}: denoised ahead for a job still to come", path.name)
                continue
            if path in held:
                logger.info("Kept {}: part of a stopped job's kept progress", path.name)
                continue
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            except OSError as e:  # noqa: PERF203
                logger.warning("could not remove stale work file {}: {}", path, e)
                continue
            removed += 1
            logger.info("Removed {} left by an interrupted job", path)
    return removed


def _cleanup_temp(tmp_files: List[Path], keep: bool) -> None:
    """Remove the working files of a finished (or failed) job.

    tmp_files mixes directories (av1an/optimizer temp trees) with plain files
    (the stripped DV base layer, the lossless P5 convert). shutil.rmtree only
    handles the former - on a file it raises NotADirectoryError, which
    ignore_errors=True then swallowed - so every Dolby Vision job used to leave
    a source-sized intermediate behind in dirs.work.
    """
    if keep:
        return
    for path in tmp_files:
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        except OSError as e:  # noqa: PERF203
            logger.warning("could not remove temp {}: {}", path, e)


def _verify_output(settings: Settings, info: MediaInfo, output: Path,
                   subtitles_dropped: int = 0, subtitles_added: int = 0) -> None:
    """Check the finished file against the source before the job is called done.

    Existence and a non-zero size were the only checks, so a truncated encode -
    or one that silently lost its audio and subtitle streams - was reported as
    a success, and with transcode.delete_source that is the point at which the
    source gets deleted. Everything read here comes from the container header,
    so this costs one ffprobe rather than a pass over the file.

    `subtitles_dropped` and `subtitles_added` are what the mux REPORTED doing
    (see optimizer.MuxReport), not a predicate recomputed here: this runs for
    both engines while only the optimizer engine muxes anything of ours, and
    the numbers have to stay right when its settings are off and when its
    detection degraded to keeping a track it could not read.
    """
    if not output.exists() or output.stat().st_size == 0:
        raise TranscodeError("the encoder produced no output file")
    out = analyze(settings, str(output))
    if out is None:
        raise TranscodeError(f"could not probe the encoded file {output.name}")
    if not out.video_codec:
        raise TranscodeError(f"{output.name} has no video stream")

    problems: List[str] = []
    # Duration catches the dropped tail: a shot list that did not reach the end
    # of the source, or a chunk missing from the concat. The tolerance absorbs
    # container timestamp rounding (measured ~1ms on a 46-minute encode), not a
    # missing scene.
    if info.duration > 0 and out.duration > 0:
        tolerance = max(1.0, info.duration * 0.005)
        drift = abs(out.duration - info.duration)
        if drift > tolerance:
            problems.append(
                f"duration {out.duration:.2f}s against the source's "
                f"{info.duration:.2f}s (off by {drift:.2f}s, tolerated "
                f"{tolerance:.2f}s)")
    elif info.duration > 0:
        problems.append("the output reports no duration")
    # Stream counts catch the mux going wrong - an encode fed a video-only
    # intermediate, or a subtitle stream the container silently refused.
    if out.audio_count != info.audio_count:
        problems.append(f"{out.audio_count} audio stream(s) against the "
                        f"source's {info.audio_count}")
    # Still an equality, not a "<=": this check exists to catch a container
    # silently refusing a stream, and a mux that drops or adds one says so.
    expected_subs = max(0, info.subtitle_count - subtitles_dropped + subtitles_added)
    if out.subtitle_count != expected_subs:
        detail = (f" (the source's {info.subtitle_count}, "
                  f"-{subtitles_dropped} empty, +{subtitles_added} srt)"
                  if subtitles_dropped or subtitles_added else "")
        problems.append(f"{out.subtitle_count} subtitle stream(s) against the "
                        f"expected {expected_subs}{detail}")
    if problems:
        raise TranscodeError(
            f"output verification failed for {output.name}: " + "; ".join(problems))
    logger.info(
        "Verified {}: {:.2f}s, {} audio, {} subtitle stream(s)",
        output.name, out.duration, out.audio_count, out.subtitle_count)


def _md_number(token: str, scale: float, real_limit: float) -> float:
    """One mastering-display number, normalised to real units.

    Three spellings reach us:
      "11408507/16777216"  ffprobe side data, an arbitrary rational that IS
                           already the real value (this is what an MKV HDR
                           source reports at stream level)
      "34000"              x265/mkvmerge integer units of 1/scale
      "0.68"               already real
    `real_limit` separates the last two: a chromaticity is always <= 1, a real
    max luminance never reaches 10000 * ... , while the integer-unit spelling
    of either is orders of magnitude larger.
    """
    if "/" in token:
        num, den = token.split("/", 1)
        den_f = float(den)
        if den_f == 0:
            raise ValueError(f"zero denominator in mastering display: {token}")
        return float(num) / den_f
    value = float(token)
    return value / scale if value > real_limit else value


def _md_fmt(value: float) -> str:
    """Format a mastering-display number the way mkvpropedit will accept it.

    mkvpropedit only parses plain decimal notation, while Python's str() flips
    to scientific below 1e-4 - a min-luminance of 0.00005 becomes "5e-05" and
    mkvpropedit then rejects the ENTIRE --set command ("The file has not been
    modified"), so the file silently loses every colour tag, not just the
    mastering display. Six decimals covers real luminance floors (1e-6 nits)
    and rounds float noise out of the chromaticity coordinates.
    """
    text = f"{value:.6f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def _parse_master_display(md: str) -> Optional[dict]:
    """Parse a mastering display string into mkvpropedit coordinate fields.

    Format: G(gx,gy)B(bx,by)R(rx,ry)WP(wx,wy)L(max,min), where each number is
    either an ffprobe rational, integer units of 0.00002 (chromaticity) /
    0.0001 cd/m^2 (luminance), or a plain real. See _md_number.
    """
    m = re.match(
        r"G\(([\d./]+),([\d./]+)\)B\(([\d./]+),([\d./]+)\)R\(([\d./]+),([\d./]+)\)"
        r"WP\(([\d./]+),([\d./]+)\)L\(([\d./]+),([\d./]+)\)",
        md.strip(),
    )
    if not m:
        return None
    gx, gy, bx, by, rx, ry, wx, wy, lmax, lmin = m.groups()
    try:
        coords = [_md_number(t, 50000, 1.0)
                  for t in (gx, gy, bx, by, rx, ry, wx, wy)]
        # a real display peak is 100-10000 nits; the same figure in 1/10000
        # units is >= 1e6. A real display floor is always well under 1 nit.
        max_l = _md_number(lmax, 10000, 10000.0)
        # a real display floor is 0.0001-0.05 nits; the integer-unit spelling of
        # the same figure is >= 1, so anything above half a nit is unit-scaled.
        min_l = _md_number(lmin, 10000, 0.5)
    except (ValueError, ZeroDivisionError):
        return None
    names = ("chromaticity-coordinates-green-x", "chromaticity-coordinates-green-y",
             "chromaticity-coordinates-blue-x", "chromaticity-coordinates-blue-y",
             "chromaticity-coordinates-red-x", "chromaticity-coordinates-red-y",
             "white-coordinates-x", "white-coordinates-y")
    fields: Dict[str, float] = dict(zip(names, coords))
    fields["max-luminance"] = max_l
    fields["min-luminance"] = min_l
    return fields


# ffmpeg's colour names -> the ISO/IEC 23091-2 numbers Matroska's Colour
# element takes (the same numbers an AV1 sequence header carries)
_MKV_PRIMARIES = {"bt709": 1, "bt470m": 4, "bt470bg": 5, "smpte170m": 6,
                  "smpte240m": 7, "film": 8, "bt2020": 9, "smpte428": 10,
                  "smpte431": 11, "smpte432": 12, "ebu3213": 22, "jedec-p22": 22}
_MKV_TRANSFER = {"bt709": 1, "gamma22": 4, "gamma28": 5, "smpte170m": 6,
                 "smpte240m": 7, "linear": 8, "log100": 9, "log316": 10,
                 "iec61966-2-4": 11, "bt1361e": 12, "iec61966-2-1": 13,
                 "bt2020-10": 14, "bt2020-12": 15, "smpte2084": 16,
                 "smpte428": 17, "arib-std-b67": 18}
_MKV_MATRIX = {"gbr": 0, "bt709": 1, "fcc": 4, "bt470bg": 5, "smpte170m": 6,
               "smpte240m": 7, "ycgco": 8, "bt2020nc": 9, "bt2020c": 10,
               "smpte2085": 11, "chroma-derived-nc": 12, "chroma-derived-c": 13,
               "ictcp": 14}
_MKV_RANGE = {"tv": 1, "pc": 2}
# chroma_location -> ChromaSitingHorz, ChromaSitingVert (1 = collocated with
# the left / top luma sample, 2 = half-way): the conversion matroskaenc makes
_MKV_SITING = {"left": (1, 2), "center": (2, 2), "topleft": (1, 1), "top": (2, 1)}
# a pix_fmt's subsampling -> ChromaSubsamplingHorz, ChromaSubsamplingVert
_MKV_SUBSAMPLING = {"420": (1, 1), "422": (1, 0), "444": (0, 0)}


def _first_frame(settings: Settings, output: Path) -> Optional[dict]:
    """The output's first video frame as ffprobe decodes it, or None.

    Decoded rather than read off the stream header, because the stream header
    is the container, and the container is what gets written from this. A
    decoded frame carries the AV1 sequence header's colour description and
    the HDR metadata OBUs SVT-AV1 wrote, and libavcodec prefers those to the
    container's: measured on Stranger Things S01E01, the frame reports MaxCLL
    338/80 where the stream header reports the container's 1000/400. One
    packet is decoded.
    """
    try:
        proc = subprocess.run(
            [settings.tool_path("ffprobe"), "-v", "error", "-select_streams", "v:0",
             "-read_intervals", "%+#1", "-show_frames", "-show_entries",
             "frame=pix_fmt,color_range,color_space,color_primaries,"
             "color_transfer,chroma_location:frame_side_data",
             "-of", "json", str(output)],
            capture_output=True, text=True, timeout=120)
        frames = json.loads(proc.stdout or "{}").get("frames") or []
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError) as e:
        logger.warning("could not read the first frame of {} ({}); its colour "
                       "comes from the plan alone", output.name, e)
        return None
    return frames[0] if frames and isinstance(frames[0], dict) else None


def _colour_edits(frame: dict) -> Dict[str, int]:
    """Matroska Colour fields for what the decoded `frame` says, leaving out
    whatever it leaves unspecified."""
    fields: Dict[str, int] = {}
    for key, table, name in (
            ("color_range", _MKV_RANGE, "colour-range"),
            ("color_primaries", _MKV_PRIMARIES, "colour-primaries"),
            ("color_transfer", _MKV_TRANSFER, "colour-transfer-characteristics"),
            ("color_space", _MKV_MATRIX, "colour-matrix-coefficients")):
        value = table.get(str(frame.get(key) or ""))
        if value is not None:
            fields[name] = value
    m = re.match(r"yuvj?(420|422|444)p(\d+)?", str(frame.get("pix_fmt") or ""))
    if m:
        fields["colour-bits-per-channel"] = int(m.group(2) or 8)
        horz, vert = _MKV_SUBSAMPLING[m.group(1)]
        fields["chroma-subsample-horizontal"] = horz
        fields["chroma-subsample-vertical"] = vert
    siting = _MKV_SITING.get(str(frame.get("chroma_location") or ""))
    if siting:
        fields["chroma-siting-horizontal"], fields["chroma-siting-vertical"] = siting
    return fields


def finish_metadata(settings: Settings, output: Path,
                    info: Optional[MediaInfo] = None,
                    plan: Optional[TranscodePlan] = None) -> bool:
    """Write the output's header in its final form, in one mkvpropedit run:
    the video track in full (see _video_track_edits), and the source's
    release group signatures taken out (see release_ads). True when every
    edit took.

    One run rather than two, because each is an in-place write to a file
    that has already been verified.

    mkvpropedit rewrites the header in place, and is all-or-nothing per
    command: one rejected value aborts every edit in it. So the edits go in
    groups, and when the whole command fails each group is tried on its own -
    a bad mastering display then costs the mastering display, not the flags.
    """
    if output.suffix.lower() != ".mkv":
        return True
    groups = _video_track_edits(settings, output, info, plan)
    if not settings.transcode.metadata.strip_ads:
        return _propedit(settings, output, groups)
    from app.release_ads import ad_edits

    try:
        with tempfile.TemporaryDirectory(prefix="av1meta_") as scratch:
            return _propedit(settings, output,
                             groups + ad_edits(settings, output, Path(scratch)))
    except Exception as e:  # noqa: BLE001 - never fail a verified output over this
        logger.warning("could not take the release ads out of {} ({}); "
                       "writing the video track only", output.name, e)
        return _propedit(settings, output, groups)


def _propedit(settings: Settings, output: Path, groups: List[List[str]]) -> bool:
    """Apply every group of mkvpropedit arguments, each on its own when the
    whole command fails. True when all of them took."""
    def run(args: List[str]) -> Optional[str]:
        """None on success, else what went wrong."""
        try:
            proc = subprocess.run(
                [settings.tool_path("mkvpropedit"), str(output), *args],
                check=False, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            return str(e)
        if proc.returncode == 0:
            return None
        return (f"rc={proc.returncode}: "
                + ((proc.stdout or "") + (proc.stderr or "")).strip()[-300:])

    if not groups:
        return True
    error = run([arg for group in groups for arg in group])
    if error is None:
        return True
    logger.warning("mkvpropedit did not edit {} ({}); retrying each group of "
                   "edits on its own", output.name, error)
    ok = True
    for group in groups:
        error = run(group)
        if error is not None:
            ok = False
            logger.warning("mkvpropedit left {} without {} ({})", output.name,
                           " ".join(a.split("=", 1)[0] for a in group), error)
    return ok


def _video_track_edits(settings: Settings, output: Path,
                       info: Optional[MediaInfo] = None,
                       plan: Optional[TranscodePlan] = None) -> List[List[str]]:
    """mkvpropedit arguments writing the output's video track header in
    full - flags, language, colour - one group per kind of edit.

    The video track is a new one, encoded shots concatenated, so nothing of
    the source's track header survives the mux unless it is written here.
    Measured on Shameless S09E07 against its source: the track went out with
    FlagDefault 0 where the source's was 1, language "und" where the
    source's was eng, and a Colour element holding the range alone.

    The colour description and the HDR static metadata come from the
    output's own bitstream (see _first_frame), so the container says what
    the video carries. The plan only fills in what the bitstream leaves out.
    Before, an HDR plan was written over it, and its MaxCLL was never the
    source's (see analyzer._max_cll): Stranger Things S01E01 carries 338/80
    in its AV1 metadata OBUs and said 1000/400 in its container.

    Bit depth and chroma subsampling are written too. MediaInfo before 26.05
    shows neither for an SVT-AV1 v4 encode, whatever the container says: its
    AV1 sequence header parser skipped initial_display_delay, which SVT-AV1 v4
    always writes, lost its place and dropped the header (fixed in
    MediaInfoLib bd835a3c08, first released in 26.05). Other readers take
    them from here.

    `info` and `plan` are the source and its plan, when there are any; without
    them only the bitstream is written back.
    """
    frame = _first_frame(settings, output) or {}
    hdr = settings.transcode.hdr
    groups: List[List[str]] = [["flag-default=1"]]
    language = info.video_language if info is not None else ""
    if language and language != "und":
        groups.append([f"language={language}"])

    colour = _colour_edits(frame)
    # The plan's HDR tags, for a bitstream that does not describe itself.
    # Keyed on what the plan tags, not on the source: a DV 8.2 source has an
    # SDR base and nothing to write (see decisions.dv_base_signal).
    if (plan is not None and hdr.preserve
            and plan.color_trc in ("smpte2084", "arib-std-b67")):
        colour.setdefault("colour-primaries", 9)                   # BT.2020
        colour.setdefault("colour-transfer-characteristics",
                          18 if plan.color_trc == "arib-std-b67" else 16)
        colour.setdefault("colour-matrix-coefficients", 9)         # BT.2020 NCL
        colour.setdefault("colour-range", 1)                       # limited
    if colour:
        groups.append([f"{k}={v}" for k, v in colour.items()])

    if hdr.preserve:
        md = _mastering_display(frame)
        fields = _parse_master_display(md) if md else None
        if not fields and plan is not None and plan.master_display:
            fields = _parse_master_display(plan.master_display)
            if not fields:
                # Don't ship an HDR10 file with no mastering display at all
                # just because the source spelled it in a form we could not
                # read: the configured default is a far better answer than
                # nothing.
                logger.warning("Could not parse master-display string {!r}; "
                               "falling back to the configured default",
                               plan.master_display)
                fields = (_parse_master_display(hdr.default_master_display)
                          if hdr.default_master_display else None)
        if fields:
            groups.append([f"{k}={_md_fmt(v)}" for k, v in fields.items()])
        cll = _max_cll(frame) or (plan.max_cll if plan is not None else None)
        if cll:
            try:
                max_cll, max_fall = (float(v) for v in str(cll).split(","))
                groups.append([f"max-content-light={int(max_cll)}",
                               f"max-frame-light={int(max_fall)}"])
            except ValueError:
                logger.warning("Could not parse MaxCLL string: {}", cll)

    edit = ["--edit", "track:v1"]
    return [edit + [a for e in group for a in ("--set", e)] for group in groups]
