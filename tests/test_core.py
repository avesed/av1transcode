import os
import shutil
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("AV1TC_DIRS_INPUT", tempfile.mkdtemp(prefix="av1_in"))
os.environ.setdefault("AV1TC_DIRS_OUTPUT", tempfile.mkdtemp(prefix="av1_out"))
os.environ.setdefault("AV1TC_DIRS_RPU", tempfile.mkdtemp(prefix="av1_rpu"))
os.environ.setdefault("AV1TC_DIRS_WORK", tempfile.mkdtemp(prefix="av1_work"))
os.environ.setdefault("AV1TC_DIRS_DB", tempfile.mkdtemp(prefix="av1_db") + "/test.db")
os.environ.setdefault("AV1TC_DIRS_LOGS", tempfile.mkdtemp(prefix="av1_logs"))
os.environ.setdefault("AV1TC_DIRS_PRESETS_FILE", tempfile.mkdtemp(prefix="av1_presets") + "/presets.json")
os.environ.setdefault("AV1TC_DIRS_SETTINGS_FILE", tempfile.mkdtemp(prefix="av1_settings") + "/settings.json")

from app import db  # noqa: E402
from app.analyzer import DolbyVisionInfo, MediaInfo  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.decisions import decide_action  # noqa: E402


@pytest.fixture()
def settings():
    return load_settings()


@pytest.fixture()
def store(settings):
    s = db.JobStore(settings)
    yield s
    s.close()


def test_settings_load(settings):
    assert settings.transcode.video.codec == "svt-av1"
    assert settings.transcode.default_preset in settings.transcode.presets


def test_db_roundtrip(store):
    jid = store.create(source="/tmp/x.mkv", preset="balanced")
    assert store.get(jid)["status"] == db.PENDING
    store.update(jid, status=db.DONE, progress=100)
    assert store.get(jid)["progress"] == 100
    assert store.count_by_status()["done"] >= 1


def test_skip_av1(settings):
    info = MediaInfo(path=Path("/tmp/a.mkv"))
    info.video_codec = "av1"
    info.is_av1 = True
    info.width = info.height = 3840
    plan = decide_action(settings, info)
    assert plan.skip
    assert "AV1" in plan.skip_reason


def test_dv_p5_plan(settings):
    info = MediaInfo(path=Path("/tmp/p5.mkv"))
    info.video_codec = "hevc"
    info.is_hdr = True
    info.color.transfer = "smpte2084"
    info.dovi = DolbyVisionInfo(present=True, profile=5, rpu_present=True)
    plan = decide_action(settings, info)
    assert plan.p5 is True
    assert plan.dv_profile == 5
    assert plan.output_path.name == "p5.av1.mkv"


def test_a_p5_plan_is_hdr10_before_its_rpu_is_read(settings):
    """A P5 stream says nothing about itself outside the RPU: no transfer, no
    SEI (the DSNP WEB-DL of Alien: Earth reports a full colour range and
    nothing else), so is_hdr is False. What it becomes is HDR10 all the same,
    and it carries the configured defaults until the transcode reads the
    RPU's own values."""
    info = MediaInfo(path=Path("/tmp/Alien.Earth.S01E01.2160p.DSNP.WEB-DL.DV.H265-GRP.mp4"))
    info.video_codec = "hevc"
    info.color.range = "pc"
    info.dovi = DolbyVisionInfo(present=True, profile=5, rpu_present=True)
    plan = decide_action(settings, info)
    assert plan.p5 and not info.is_hdr
    assert (plan.color_primaries, plan.color_trc, plan.color_range) == ("bt2020", "smpte2084", "tv")
    assert plan.master_display == settings.transcode.hdr.default_master_display
    assert plan.max_cll == settings.transcode.hdr.default_max_cll
    assert ".HDR10." in plan.output_path.name


# `dovi_tool info --summary` of the first ten minutes of Alien: Earth S01E01 (DSNP, profile 5)
_ALIEN_SUMMARY = """Parsing RPU file...

Summary:
  Frames: 14402
  Profile: 5
  DM version: 2 (CM v4.0)
  Scene/shot count: 194
  RPU mastering display: 0.0001/1000 nits
  RPU content light level (L1): MaxCLL: 1000.60 nits, MaxFALL: 60.08 nits
  L6 metadata: Mastering display: 0.0001/1000 nits. MaxCLL: 0 nits, MaxFALL: 0 nits
  L5 offsets: top=276, bottom=276, left=0, right=0
  L2 trims: 100 nits, 600 nits, 1000 nits
  L8 trims: 100 nits
  L9 MDP: BT.2020
"""


def test_p5_hdr10_metadata_comes_from_the_rpu_summary():
    """L6's display, L9's primaries; L6 left MaxCLL / MaxFALL at 0, so they are
    measured from L1 over the RPU."""
    from app import dovi
    meta = dovi.parse_rpu_summary(_ALIEN_SUMMARY)
    assert meta.master_display == "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1)"
    assert meta.max_cll == "1001,60"
    assert meta.sources == "luminance L6, primaries L9 BT.2020, MaxCLL/MaxFALL L1"


def test_p5_hdr10_metadata_takes_the_authored_l6_and_the_majority_l9():
    from app import dovi
    meta = dovi.parse_rpu_summary("""Summary:
  RPU mastering display: 0.0050/1000 nits, 0.0050/4000 nits
  RPU content light level (L1): MaxCLL: 3500.00 nits, MaxFALL: 400.00 nits
  L6 metadata
    Mastering display: 0.0050/1000 nits. MaxCLL: 900 nits, MaxFALL: 200 nits
    Mastering display: 0.0050/4000 nits. MaxCLL: 3000 nits, MaxFALL: 350 nits
  L5 offsets: top=0, bottom=0, left=0, right=0
  L9 MDP: BT.2020 (10), DCI-P3 D65 (900)
""")
    assert meta.master_display == "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(40000000,50)"
    assert meta.max_cll == "3000,350"


def test_a_cm_v29_rpu_falls_back_to_its_source_range_and_p3():
    """CM v2.9 RPUs have no L6 or L9: the display range every RPU carries, and
    P3 D65. An L1 that measured nothing leaves MaxCLL to the defaults."""
    from app import dovi
    meta = dovi.parse_rpu_summary("""Summary:
  RPU mastering display: 0.0050/4000 nits
  RPU content light level (L1): MaxCLL: 0.00 nits, MaxFALL: 0.00 nits
  L5 offsets: top=0, bottom=0, left=0, right=0
""")
    assert meta.master_display == "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(40000000,50)"
    assert meta.max_cll is None
    assert dovi.parse_rpu_summary("Summary:\n  Frames: 0\n") is None


def test_the_rpus_hdr10_metadata_in_svt_av1s_spelling():
    from app import dovi
    meta = dovi.parse_rpu_summary(_ALIEN_SUMMARY)
    assert dovi.svt_hdr_params(meta.master_display, meta.max_cll) == {
        "mastering-display": "G(0.1700,0.7970)B(0.1310,0.0460)R(0.7080,0.2920)WP(0.3127,0.3290)"
                             "L(1000.0000,0.0001)",
        "content-light": "1001,60"}
    assert dovi.svt_hdr_params(None, None) == {}


def test_saved_rpu_is_not_named_bin(settings):
    """Sonarr/Radarr count .bin as a video extension and imported an
    `S01E01.rpu.bin` as the episode."""
    info = MediaInfo(path=Path("/tmp/Show - S01E01.mkv"))
    info.video_codec = "hevc"
    info.dovi = DolbyVisionInfo(present=True, profile=8, rpu_present=True)
    plan = decide_action(settings, info)
    assert plan.rpu_path.name == "Show - S01E01.rpu"
    assert plan.output_path.name == "Show - S01E01.av1.mkv"   # no codec token to swap


@pytest.mark.parametrize("stem, dr, want", [
    # Sonarr: {Quality.Full}.{MediaInfo.Simple}.{MediaInfo.VideoDynamicRangeType}
    ("Stranger.Things.2016.S01E01.Chapter.One.The.Vanishing.of.Will.Byers.Bluray-2160p.Remux.h265.DTS-HD.MA.DV.HDR10",
     "HDR10", "Stranger.Things.2016.S01E01.Chapter.One.The.Vanishing.of.Will.Byers.Bluray-2160p.Remux.AV1.DTS-HD.MA.HDR10"),
    ("Shameless.US.2011.S04E08.Hope.Springs.Paternal.Bluray-1080p.Remux.AVC.DTS-HD.MA",
     "", "Shameless.US.2011.S04E08.Hope.Springs.Paternal.Bluray-1080p.Remux.AV1.DTS-HD.MA"),
    ("Show.S01E01.Title.WEBDL-2160p.x265.EAC3.HDR10Plus", "HDR10", "Show.S01E01.Title.WEBDL-2160p.AV1.EAC3.HDR10"),
    ("Show.S01E01.Title.WEBDL-2160p.h265.EAC3.DV.HLG", "HLG", "Show.S01E01.Title.WEBDL-2160p.AV1.EAC3.HLG"),
    ("Show.S01E01.Title.WEBDL-2160p.h265.EAC3.DV.SDR", "", "Show.S01E01.Title.WEBDL-2160p.AV1.EAC3"),
    ("Show.S01E01.Title.WEBDL-2160p.h265.EAC3.HDR10", "HDR10", "Show.S01E01.Title.WEBDL-2160p.AV1.EAC3.HDR10"),
    # scene names
    ("Show.S01E01.2160p.WEB-DL.DDP5.1.DV.HDR10+.H.265-GRP", "HDR10", "Show.S01E01.2160p.WEB-DL.DDP5.1.HDR10.AV1-GRP"),
    ("Movie.2020.1080p.BluRay.HEVC.x265.10bit-GRP", "", "Movie.2020.1080p.BluRay.AV1.10bit-GRP"),
    # a Dolby Vision profile goes with its DV; on its own it is left alone
    ("Alien.Earth.S01E01.2160p.DSNP.WEB-DL.DV.P5.DDP5.1.H265-GRP", "HDR10",
     "Alien.Earth.S01E01.2160p.DSNP.WEB-DL.HDR10.DDP5.1.AV1-GRP"),
    ("Show.S01E01.2160p.UHD.BluRay.DoVi.P7.HDR10.x265-GRP", "HDR10", "Show.S01E01.2160p.UHD.BluRay.HDR10.AV1-GRP"),
    ("Show.S01E01.2160p.WEB-DL.DV.P8.1.HDR10.H.265-GRP", "HDR10", "Show.S01E01.2160p.WEB-DL.HDR10.AV1-GRP"),
    ("Show.S01E01.2160p.WEB-DL.P5.H.265-GRP", "HDR10", "Show.S01E01.2160p.WEB-DL.P5.AV1-GRP"),
    # nothing before the resolution is touched: titles keep their words
    ("Show.S01E01.The.DV.Tape.2160p.h265.DV", "HDR10", "Show.S01E01.The.DV.Tape.2160p.AV1.HDR10"),
])
def test_output_named_the_way_sonarr_would(stem, dr, want):
    from app.naming import av1_stem
    assert av1_stem(stem, dr) == (want, True)


def test_no_codec_token_keeps_the_name_and_says_so():
    from app.naming import av1_stem
    assert av1_stem("Smoke.2025.S01E02.2160p.ATVP.WEB-DL.DV.HDR10+[Ben The Men]", "HDR10") == (
        "Smoke.2025.S01E02.2160p.ATVP.WEB-DL.HDR10[Ben The Men]", False)
    assert av1_stem("Show - S01E01 - HDR DV Special", "HDR10") == ("Show - S01E01 - HDR DV Special", False)


@pytest.mark.parametrize("compat, transfer, dr", [
    (1, "smpte2084", "HDR10"), (4, "arib-std-b67", "HLG"), (2, "bt709", None)])
def test_dv_output_and_rpu_share_the_sonarr_name(settings, compat, transfer, dr):
    info = MediaInfo(path=Path("/tv/S1/Agatha.All.Along.2024.S01E01.Seekest.Thou.The.Road.WEBDL-2160p.h265.EAC3.DV.HDR10.mkv"))
    info.video_codec = "hevc"
    info.color.transfer = transfer
    info.is_hdr = transfer == "smpte2084"
    info.is_hlg = transfer == "arib-std-b67"
    info.dovi = DolbyVisionInfo(present=True, profile=8, rpu_present=True, compatible_id=compat)
    plan = decide_action(settings, info)
    stem = "Agatha.All.Along.2024.S01E01.Seekest.Thou.The.Road.WEBDL-2160p.AV1.EAC3" + (f".{dr}" if dr else "")
    assert plan.output_path.name == f"{stem}.mkv"
    assert plan.rpu_path.name == f"{stem}.rpu"


def test_dv_p7_plan(settings):
    info = MediaInfo(path=Path("/tmp/p7.mkv"))
    info.video_codec = "hevc"
    info.is_hdr = True
    info.color.transfer = "smpte2084"
    info.dovi = DolbyVisionInfo(present=True, profile=7, rpu_present=True)
    plan = decide_action(settings, info)
    assert plan.dv_profile == 7
    assert "base layer" in plan.notes[-1]


@pytest.mark.parametrize("profile, compat, transfer, want", [
    # the DV configuration's compatibility id decides
    (8, 1, "smpte2084", ("bt2020", "smpte2084")),     # 8.1: HDR10 base
    (8, 4, "arib-std-b67", ("bt2020", "arib-std-b67")),  # 8.4: HLG base (phones, broadcast)
    (8, 2, "bt709", ("bt709", "bt709")),              # 8.2: SDR base
    (7, 6, "smpte2084", ("bt2020", "smpte2084")),     # 7: Blu-ray HDR10 base
    (8, 4, None, ("bt2020", "arib-std-b67")),         # the id holds without stream tags
    # no id: the stream's own transfer; nothing at all keeps the old PQ answer
    (8, 0, "arib-std-b67", ("bt2020", "arib-std-b67")),
    (8, 0, "bt709", ("bt709", "bt709")),
    (8, 0, None, ("bt2020", "smpte2084")),
    # P5 has no compatible base: libplacebo makes it HDR10 whatever it says
    (5, 0, None, ("bt2020", "smpte2084")),
])
def test_a_dv_output_is_tagged_as_its_base_layer(settings, profile, compat, transfer, want):
    """Outside P5 the encode IS the base layer (the decoder returns it and
    ignores EL/RPU), and the AV1 bitstream carries no colour of its own - the
    mkv tags are all a player has. Every DV output used to be tagged
    BT.2020+PQ, so an 8.4 (HLG) or 8.2 (SDR) source came out read with the
    wrong curve and gamut."""
    info = MediaInfo(path=Path("/tmp/dv.mkv"))
    info.video_codec = "hevc"
    info.color.transfer = transfer
    info.is_hdr = transfer == "smpte2084"
    info.is_hlg = transfer == "arib-std-b67"
    info.dovi = DolbyVisionInfo(present=True, profile=profile, rpu_present=True,
                                compatible_id=compat)
    plan = decide_action(settings, info)
    assert (plan.color_primaries, plan.color_trc) == want
    if want[1] != "smpte2084":
        # HLG and SDR carry no HDR10 mastering metadata, as without DV
        assert plan.master_display is None and plan.max_cll is None
    target = {"smpte2084": "HDR10", "arib-std-b67": "HLG", "bt709": "SDR"}[want[1]]
    assert any(n.startswith(f"Dolby Vision P{profile}: -> {target}") for n in plan.notes)


def test_hdr_passthrough_tags(settings):
    info = MediaInfo(path=Path("/tmp/hdr.mkv"))
    info.video_codec = "hevc"
    info.width, info.height = 3840, 2160
    info.is_hdr = True
    info.color.transfer = "smpte2084"
    info.color.mastering_display = "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)"
    info.color.max_cll = "1000,400"
    plan = decide_action(settings, info)
    assert plan.master_display
    assert plan.max_cll
    assert plan.color_primaries == "bt2020"


def test_optimizer_engine_requires_target_quality(settings):
    info = MediaInfo(path=Path("/tmp/o.mkv"))
    info.video_codec = "hevc"
    info.is_av1 = False
    info.width, info.height = 1920, 1080
    plan = decide_action(settings, info, overrides={"engine": "optimizer"})
    assert plan.skip
    assert "target_quality" in plan.skip_reason


def test_optimizer_engine_plan_note(settings):
    info = MediaInfo(path=Path("/tmp/o2.mkv"))
    info.video_codec = "hevc"
    info.is_av1 = False
    info.width, info.height = 1920, 1080
    plan = decide_action(settings, info, overrides={
        "engine": "optimizer", "target_quality": "75-85", "target_metric": "ssimulacra2",
    })
    assert not plan.skip
    assert plan.params.engine == "optimizer"
    assert any("optimizer" in n for n in plan.notes)


def test_optimizer_user_settings_roundtrip(settings):
    from app import config

    config.save_user_settings(settings, {"optimizer": {
        "probe_crfs": [22, 30],
        "probe_preset": 11,
        "probe_scale": "1280x720",
        "max_shots": 100,
    }})
    reloaded = load_settings()
    assert reloaded.transcode.optimizer.probe_crfs == [22, 30]
    assert reloaded.transcode.optimizer.probe_preset == 11
    assert reloaded.transcode.optimizer.probe_scale == "1280x720"
    assert reloaded.transcode.optimizer.max_shots == 100

# ---- HDR10 mastering display parsing ----
# Every spelling that reaches us in practice must land on the same real values.
MD_CASES = {
    # config default / x265 / mkvmerge: integer units of 1/50000 and 1/10000
    "integer_units": "G(13250,34500)B(7500,3000)R(34000,16000)"
                     "WP(15635,16450)L(10000000,1)",
    # ffprobe side data on an mp4 source: rationals over a fixed denominator
    "ffprobe_mp4": "G(13250/50000,34500/50000)B(7500/50000,3000/50000)"
                   "R(34000/50000,16000/50000)WP(15635/50000,16450/50000)"
                   "L(10000000/10000,1/10000)",
    # ffprobe side data on an MKV source: rationals over arbitrary denominators
    "ffprobe_mkv": "G(2222981/8388608,11576279/16777216)"
                   "B(5033165/33554432,16106127/268435456)"
                   "R(11408507/16777216,5368709/16777216)"
                   "WP(10492471/33554432,689963/2097152)"
                   "L(1000/1,209800/2098000053)",
    # SVT-AV1 / plain real numbers
    "real": "G(0.265,0.690)B(0.150,0.060)R(0.680,0.320)"
            "WP(0.3127,0.3290)L(1000,0.0001)",
}


@pytest.mark.parametrize("name", sorted(MD_CASES))
def test_parse_master_display_all_spellings(name):
    from app.transcoder import _parse_master_display

    f = _parse_master_display(MD_CASES[name])
    assert f is not None, f"{name} failed to parse"
    assert f["chromaticity-coordinates-green-x"] == pytest.approx(0.265, abs=1e-4)
    assert f["chromaticity-coordinates-green-y"] == pytest.approx(0.690, abs=1e-4)
    assert f["chromaticity-coordinates-blue-x"] == pytest.approx(0.150, abs=1e-4)
    assert f["chromaticity-coordinates-red-x"] == pytest.approx(0.680, abs=1e-4)
    assert f["white-coordinates-x"] == pytest.approx(0.3127, abs=1e-4)
    assert f["white-coordinates-y"] == pytest.approx(0.3290, abs=1e-4)
    assert f["max-luminance"] == pytest.approx(1000.0, rel=1e-4)
    assert f["min-luminance"] == pytest.approx(0.0001, abs=1e-6)


def test_parse_master_display_rejects_garbage():
    from app.transcoder import _parse_master_display

    assert _parse_master_display("not a display string") is None
    assert _parse_master_display("") is None
    # a malformed rational must not raise out of the parser
    assert _parse_master_display(
        "G(1/0,1/2)B(1/2,1/2)R(1/2,1/2)WP(1/2,1/2)L(1000,0.1)") is None


def test_md_fmt_never_uses_scientific_notation():
    """mkvpropedit is all-or-nothing: it rejects "5e-05" and then applies NONE
    of the --set values, so the output silently keeps no colour tags at all."""
    from app.transcoder import _md_fmt

    assert _md_fmt(0.0001) == "0.0001"
    assert _md_fmt(0.00005) == "0.00005"
    assert _md_fmt(9.999999747378462e-05) == "0.0001"   # float noise from an mkv
    assert _md_fmt(1000.0) == "1000.0"
    assert _md_fmt(0.26499998569488525) == "0.265"
    assert _md_fmt(0.0) == "0.0"
    for v in (0.0, 1e-7, 1e-5, 0.0001, 0.265, 1000.0, 10000.0):
        assert "e" not in _md_fmt(v).lower(), v


def _fake_tagging(monkeypatch, frame, refuse=lambda edits: False):
    """finish_metadata against a fake ffprobe that decodes `frame`, a file
    with no release ads to find, and a fake mkvpropedit refusing whatever
    `refuse` picks. Returns the --set edits of every mkvpropedit run."""
    import json as _json
    from app import transcoder

    runs = []

    def fake_run(cmd, **kw):
        if cmd[0].endswith("ffprobe"):
            body = _json.dumps({"frames": [frame] if frame else []})
            return type("R", (), {"returncode": 0, "stdout": body, "stderr": ""})()
        if cmd[0].endswith(("mkvmerge", "mkvextract")):
            return type("R", (), {"returncode": 0, "stdout": "{}", "stderr": ""})()
        edits = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--set"]
        runs.append(edits)
        rc = 2 if refuse(edits) else 0
        return type("R", (), {"returncode": rc, "stdout": "", "stderr": "nope"})()

    monkeypatch.setattr(transcoder.subprocess, "run", fake_run)
    monkeypatch.setattr(transcoder.Settings, "tool_path", lambda self, n: f"/usr/bin/{n}")
    return runs


# What ffprobe decodes out of Stranger Things S01E01's first frame: SVT-AV1
# kept the source's HDR10 metadata, MaxCLL 338/80.
_ST_FRAME = {
    "pix_fmt": "yuv420p10le", "color_range": "tv", "color_space": "bt2020nc",
    "color_primaries": "bt2020", "color_transfer": "smpte2084",
    "chroma_location": "topleft",
    "side_data_list": [
        {"side_data_type": "Mastering display metadata",
         "red_x": "44564/65536", "red_y": "20972/65536",
         "green_x": "17367/65536", "green_y": "45220/65536",
         "blue_x": "9830/65536", "blue_y": "3932/65536",
         "white_point_x": "20493/65536", "white_point_y": "21561/65536",
         "min_luminance": "2/16384", "max_luminance": "256000/256"},
        {"side_data_type": "Content light level metadata",
         "max_content": 338, "max_average": 80}]}


def test_finish_metadata_writes_what_the_bitstream_carries(settings, monkeypatch, tmp_path):
    """The container repeats the bitstream: its MaxCLL of 338/80, not the
    plan's 1000,400 that went out before."""
    from app import transcoder
    from app.decisions import TranscodePlan

    runs = _fake_tagging(monkeypatch, _ST_FRAME)
    out = tmp_path / "o.mkv"
    out.touch()
    info = MediaInfo(path=tmp_path / "src.mkv")
    info.video_language = "eng"
    plan = TranscodePlan()
    plan.color_trc = "smpte2084"
    plan.master_display = settings.transcode.hdr.default_master_display
    plan.max_cll = "1000,400"
    transcoder.finish_metadata(settings, out, info, plan)
    edits, = runs
    assert edits[:2] == ["flag-default=1", "language=eng"]
    assert edits[2:11] == [
        "colour-range=1", "colour-primaries=9", "colour-transfer-characteristics=16",
        "colour-matrix-coefficients=9", "colour-bits-per-channel=10",
        "chroma-subsample-horizontal=1", "chroma-subsample-vertical=1",
        "chroma-siting-horizontal=1", "chroma-siting-vertical=1"]
    values = dict(e.split("=", 1) for e in edits)
    assert float(values["chromaticity-coordinates-red-x"]) == pytest.approx(0.68, abs=1e-4)
    assert float(values["white-coordinates-x"]) == pytest.approx(0.3127, abs=1e-4)
    assert values["max-luminance"] == "1000.0"
    assert edits[-2:] == ["max-content-light=338", "max-frame-light=80"]


def test_finish_metadata_says_nothing_the_bitstream_leaves_unspecified(
        settings, monkeypatch, tmp_path):
    """An SDR source with no colour description (Shameless S09E07's AVC has
    none) keeps none: BT.709 would be a guess."""
    from app import transcoder
    from app.decisions import TranscodePlan

    runs = _fake_tagging(monkeypatch, {
        "pix_fmt": "yuv420p10le", "color_range": "tv", "color_space": "unknown",
        "color_primaries": "unknown", "color_transfer": "unknown",
        "chroma_location": "left"})
    out = tmp_path / "o.mkv"
    out.touch()
    info = MediaInfo(path=tmp_path / "src.mkv")
    info.video_language = "und"
    transcoder.finish_metadata(settings, out, info, TranscodePlan())
    assert runs == [["flag-default=1", "colour-range=1", "colour-bits-per-channel=10",
                     "chroma-subsample-horizontal=1", "chroma-subsample-vertical=1",
                     "chroma-siting-horizontal=1", "chroma-siting-vertical=2"]]


def test_finish_metadata_falls_back_to_the_plan_for_a_silent_bitstream(
        settings, monkeypatch, tmp_path):
    """An unreadable source string must not cost the file its mastering
    display: the configured default is better than nothing."""
    from app import transcoder
    from app.decisions import TranscodePlan

    runs = _fake_tagging(monkeypatch, None)
    out = tmp_path / "o.mkv"
    out.touch()
    plan = TranscodePlan()
    plan.color_trc = "smpte2084"
    plan.master_display = "totally unparseable"
    plan.max_cll = "1000,400"
    transcoder.finish_metadata(settings, out, None, plan)
    edits, = runs
    assert edits[:5] == ["flag-default=1", "colour-primaries=9",
                         "colour-transfer-characteristics=16",
                         "colour-matrix-coefficients=9", "colour-range=1"]
    assert "chromaticity-coordinates-green-x=0.265" in edits
    assert "max-luminance=1000.0" in edits
    assert edits[-2:] == ["max-content-light=1000", "max-frame-light=400"]


def test_finish_metadata_retries_each_group_when_one_is_refused(
        settings, monkeypatch, tmp_path):
    """mkvpropedit is all-or-nothing: one refused value aborts every edit in
    the command. Tried again group by group, the refusal costs its group."""
    from app import transcoder

    runs = _fake_tagging(monkeypatch, _ST_FRAME,
                         refuse=lambda edits: "language=xx-bogus" in edits)
    out = tmp_path / "o.mkv"
    out.touch()
    info = MediaInfo(path=tmp_path / "src.mkv")
    info.video_language = "xx-bogus"
    transcoder.finish_metadata(settings, out, info, None)
    whole, *groups = runs
    assert [e for g in groups for e in g] == whole
    assert groups[0] == ["flag-default=1"] and groups[1] == ["language=xx-bogus"]
    assert len(groups) == 5         # flags, language, colour, mastering, light level
    assert transcoder.finish_metadata(settings, out, info, None) is False


def test_finish_metadata_leaves_hdr_metadata_alone_when_told_to(
        settings, monkeypatch, tmp_path):
    from app import transcoder

    settings.transcode.hdr.preserve = False
    runs = _fake_tagging(monkeypatch, _ST_FRAME)
    out = tmp_path / "o.mkv"
    out.touch()
    transcoder.finish_metadata(settings, out)
    edits, = runs
    assert not any(e.startswith(("max-", "chromaticity", "white-")) for e in edits)
    assert "colour-transfer-characteristics=16" in edits
    runs.clear()
    assert transcoder.finish_metadata(settings, tmp_path / "o.mp4") is True
    assert runs == []


def test_analyze_reads_the_content_light_level_and_the_video_language(
        settings, monkeypatch, tmp_path):
    """ffprobe calls it "Content light level metadata"; matched against
    "Content light level", no source's MaxCLL was ever read."""
    from app import analyzer

    f = tmp_path / "hdr.mkv"
    f.write_bytes(b"x")
    monkeypatch.setattr(analyzer, "_ffprobe", lambda s, p: {
        "format": {"format_name": "matroska", "duration": "60.0"},
        "streams": [{
            "codec_type": "video", "codec_name": "hevc", "r_frame_rate": "24/1",
            "color_transfer": "smpte2084", "tags": {"language": "eng"},
            "side_data_list": [{"side_data_type": "Content light level metadata",
                                "max_content": 338, "max_average": 80}]}]})
    info = analyzer.analyze(settings, str(f))
    assert info.color.max_cll == "338,80"
    assert info.video_language == "eng"


@pytest.mark.skipif(any(shutil.which(t) is None for t in
                        ("ffmpeg", "ffprobe", "mkvmerge", "mkvpropedit")),
                    reason="needs a real ffmpeg, ffprobe, mkvmerge and mkvpropedit")
def test_finish_metadata_against_the_real_tools(settings, tmp_path):
    """An SVT-AV1 encode carrying HDR10 metadata, muxed by mkvmerge the way the
    final mux does - so the container starts out saying nothing but what
    mkvmerge knows - and tagged against a plan with the configured default
    MaxCLL, as every HDR plan had."""
    import json as _json
    import subprocess as sp
    from app import transcoder
    from app.decisions import TranscodePlan

    ivf = tmp_path / "hdr.ivf"
    try:
        sp.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                "-i", "testsrc2=size=320x180:rate=24:duration=0.5",
                "-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020",
                "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
                "-color_range", "tv", "-c:v", "libsvtav1", "-preset", "12",
                "-svtav1-params",
                "mastering-display=G(0.265,0.690)B(0.150,0.060)R(0.680,0.320)"
                "WP(0.3127,0.3290)L(1000,0.0001):content-light=338,80",
                str(ivf)], check=True, capture_output=True)
    except sp.CalledProcessError:
        pytest.skip("needs an ffmpeg with libsvtav1")
    out = tmp_path / "out.mkv"
    sp.run(["mkvmerge", "-q", "-o", str(out), str(ivf)], check=True)
    info = MediaInfo(path=tmp_path / "src.mkv")
    info.video_language = "eng"
    plan = TranscodePlan()
    plan.color_trc = "smpte2084"
    plan.master_display = settings.transcode.hdr.default_master_display
    plan.max_cll = "1000,400"
    transcoder.finish_metadata(settings, out, info, plan)

    ident = _json.loads(sp.run(["mkvmerge", "-J", str(out)], check=True,
                               capture_output=True, text=True).stdout)
    props = ident["tracks"][0]["properties"]
    assert props["default_track"] is True and props["language"] == "eng"
    stream = _json.loads(sp.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)],
        check=True, capture_output=True, text=True).stdout)["streams"][0]
    assert (stream["color_primaries"], stream["color_transfer"],
            stream["color_space"], stream["color_range"]) == (
        "bt2020", "smpte2084", "bt2020nc", "tv")
    side = {sd["side_data_type"]: sd for sd in stream.get("side_data_list", [])}
    cll = side["Content light level metadata"]
    assert (cll["max_content"], cll["max_average"]) == (338, 80)
    assert "Mastering display metadata" in side
    if shutil.which("mkvinfo"):
        header = sp.run(["mkvinfo", str(out)], check=True, capture_output=True,
                        text=True).stdout
        assert "Bits per channel: 10" in header


def test_optimizer_settings_put_merges_partial_body(settings, monkeypatch):
    """The settings page posts a subset of the optimizer fields. Validating
    that body on its own fills every absent field with its DEFAULT, so each
    save silently reset whatever the form did not carry."""
    from app.config import OptimizerSettings

    current = OptimizerSettings(ssimulacra2_frame_step=8, vmaf_4k_min_width=3000,
                                probe_preset=6)
    body = {"probe_preset": 9}                     # what a partial form sends
    merged = OptimizerSettings.model_validate({**current.model_dump(), **body})

    assert merged.probe_preset == 9                # the posted field is applied
    assert merged.ssimulacra2_frame_step == 8      # and the rest survives
    assert merged.vmaf_4k_min_width == 3000


# The settings page renders every form from one field table in fields.js and
# posts exactly the keys in it. These read that table as text: there is no JS
# runtime in the test image, and F("<key>" is the one shape every entry has.
_STATIC = Path(__file__).resolve().parent.parent / "app" / "static"

# install paths, not tuning - they point at .so files baked into the image
_UI_EXEMPT = {"bestsource_plugin", "vszip_plugin"}


def _js_array(src, name):
    """The body of a top-level `const NAME = [ ... ];` in fields.js. Top-level
    arrays close with `];` at column 0, which no nested entry does."""
    import re

    m = re.search(r"^const " + name + r" = \[(.*?)^\];", src, re.S | re.M)
    assert m, f"{name} is not a top-level array in fields.js"
    return m.group(1)


def _keys(block):
    import re

    return re.findall(r'F\("(\w+)"', block)


def _optimizer_fields():
    from app.config import OptimizerSettings

    return set(OptimizerSettings.model_fields)


def test_settings_page_covers_every_editable_optimizer_field():
    """Every optimizer knob is either on the settings page or explicitly
    exempt. A whitelist of names to check would pass for any field nobody
    remembered to add, which is how vmaf_sycl_device ended up settable exactly
    once: saving from the UI writes a JSON that overrides config.yaml, so a
    knob missing from the form is a knob the user cannot change afterwards.

    Only the optimizer and GPU tables count. The preset editor has its own
    min_scene_len, so grepping the whole file would let a preset field stand
    in for an optimizer field of the same name that had gone missing.
    """
    src = (_STATIC / "fields.js").read_text()
    html = (_STATIC / "settings.html").read_text()

    # a table the page never loads renders nothing, however complete it is
    assert "/static/fields.js" in html, "settings.html does not load fields.js"
    # and a field hand-written back into the page is one this test cannot see
    assert 'F("' not in html, "a field table has leaked back into settings.html"

    shown = set(_keys(_js_array(src, "OPT_GROUPS"))) | set(_keys(_js_array(src, "GPU_FIELDS")))
    missing = _optimizer_fields() - shown - _UI_EXEMPT
    assert not missing, f"not on the settings form and not exempt: {sorted(missing)}"


def test_every_optimizer_group_is_reachable():
    """The left rail used to be hand-written HTML beside groups rendered from
    OPT_GROUPS, so a new group appeared in the page and not in the rail unless
    someone remembered both - grp-subs was unreachable from the phone index
    for months that way. The rail is generated from OPT_GROUPS now; this makes
    sure nobody hand-writes it back, and that the data it is generated from
    can actually produce a working entry: an empty or repeated id is a link
    that goes nowhere or to the wrong group, a group without a name is a
    blank rail entry, and a group without fields is a heading over nothing.
    """
    import re

    html = (_STATIC / "settings.html").read_text()
    assert 'href="#grp-' not in html, "the optimizer rail is hand-written again"

    body = _js_array((_STATIC / "fields.js").read_text(), "OPT_GROUPS")
    starts = [m.start() for m in re.finditer(r'\{ id: "', body)] + [len(body)]
    groups = [body[a:b] for a, b in zip(starts, starts[1:])]
    assert groups, "OPT_GROUPS is empty"

    ids = []
    for g in groups:
        gid = re.match(r'\{ id: "([^"]*)"', g).group(1)
        assert gid, "a group has an empty id"
        ids.append(gid)
        assert re.search(r'\bname: "[^"]+"', g), f"{gid} has no name"
        assert re.search(r'\bnote: "[^"]+"', g[:g.find("fields:")]), f"{gid} has no note"
        assert _keys(g), f"{gid} has no fields"
    assert len(ids) == len(set(ids)), f"repeated group ids: {ids}"


def test_the_subtitle_switches_are_all_in_the_subtitle_group():
    """The test above says every group is reachable; this says a field is in
    the group a user would look in. A subtitle switch filed under "verify
    and debug" is one nobody finds, and all three of these are on by default -
    so the one a user goes looking for is the one that just changed a track
    they wanted left alone.
    """
    import re

    body = _js_array((_STATIC / "fields.js").read_text(), "OPT_GROUPS")
    # from grp-subs to the next group or the end of the array, whatever the
    # indentation: the old boundary was two spaces and a "]}," and failed
    # the moment the table was reformatted
    block = re.search(r'\{ id: "grp-subs".*?(?=\{ id: "|\Z)', body, re.S)
    assert block, "grp-subs is not in OPT_GROUPS"
    assert set(_keys(block.group(0))) == {
        "drop_empty_subtitles", "ass_srt_companion", "pgs_ocr_srt"}


def test_every_rendered_field_is_posted_by_some_form():
    """probe_dataset and max_crf were rendered in the GPU card for months
    while neither form posted them: PUT /api/settings/gpu keeps _GPU_KEYS only
    and the optimizer form posted only its own groups, so every edit to either
    reported success and was silently discarded. The coverage test above
    passed the whole time - the fields were on the page, just on the wrong
    form. A GPU field has to be one the GPU endpoint writes, an optimizer
    field one the model has, and between them they cover the model.
    """
    import re

    src = (_STATIC / "fields.js").read_text()
    opt_ui = set(_keys(_js_array(src, "OPT_GROUPS")))
    gpu_ui = set(_keys(_js_array(src, "GPU_FIELDS")))

    api = (_STATIC.parent / "api.py").read_text()
    m = re.search(r"_GPU_KEYS = \((.*?)\)", api, re.S)
    assert m, "_GPU_KEYS is gone from app/api.py"
    gpu_keys = set(re.findall(r'"(\w+)"', m.group(1)))
    assert gpu_keys

    # vulkan_device lives in transcode.dovi; the GPU endpoint takes it apart
    stray = gpu_ui - gpu_keys - {"vulkan_device"}
    assert not stray, f"on the GPU card but not saved by it: {sorted(stray)}"
    fields = _optimizer_fields()
    stray = opt_ui - fields
    assert not stray, f"on the optimizer form but not in OptimizerSettings: {sorted(stray)}"
    missing = fields - _UI_EXEMPT - opt_ui - gpu_ui
    assert not missing, f"posted by no form: {sorted(missing)}"
    both = opt_ui & gpu_ui
    assert not both, f"on both forms, saved by whichever posts last: {sorted(both)}"


def test_long_help_is_split_not_truncated():
    """Splitting a long help into a one-line conclusion and a folded note is
    the one edit in the frontend refactor that can lose a measurement, and a
    lost number reads exactly like a tidy page. These are the measured
    sentences that were in settings.html's help text before the split, copied
    from it; the note is meant to keep the original text whole, so each one
    must still be in the table verbatim.
    """
    src = (_STATIC / "fields.js").read_text()
    for needle in (
        # pgs_ocr_srt: the PGS OCR sample
        "忽略大小写的字符错误率 0.1276%，689/711 条完全一致",
        "成品库实测 5005 条图形轨里 1034 条是英文",
        # drop_empty_subtitles: the Plex burn-in incident
        "转码进程 660% CPU，而那条轨里什么都没有；成品库里 42/45 个输出的字幕轨全是空的",
        # probe_encoder: the qsv+svt measurement
        "三段 4K 杜比视界片段共 912 个镜头）：探测阶段比 svt 快 23%、23%、33%，合计 27%",
        "每镜头 SVT 探测 3.8–3.9 次降到 2.3–2.6 次",
        "实测一次 300 帧 4K 探测 16.4 CPU 秒对 88.3 秒",
        # vmaf_zero_copy: the B580 timings
        "常规每次打分 5.4s / 23 CPU 秒，零拷贝 1.18s / 1.36 CPU 秒，247 次打分逐帧分数完全一致",
        "代价是每次打分约 1.55GB 显存",
        # reference_hwaccel: slower on 40 cores, faster on 20
        "40 核实测它反而更慢（探测 401s→448s）",
        "（20 核上 826s→592s）",
        # luminance_qp_bias
        "实测 50：体积 +9~10%，交付中位 +0.06~0.37 分，够不到目标的镜头 6/23 → 2/23",
    ):
        assert needle in src, f"lost from the field table: {needle}"


def _docs_ids():
    import re

    return re.findall(r'\bid="([^"]+)"', (_STATIC / "docs.html").read_text())


def test_docs_page_has_an_anchor_for_every_knob():
    """The docs page drifted by omission: 25 optimizer fields, codec and
    luminance_qp_bias had no entry at all, and nothing noticed. This checks
    coverage, not wording - wording can only be checked by reading it.

    It also checks the exact anchor each settings field's 说明 › link goes to.
    settings.js sends a key that a preset also has (min_scene_len,
    vmaf_threads, probing_rate) to p-opt-<key>, because the docs page has an
    entry for each owner and p-<key> is the preset's.
    """
    from app.config import VideoParams

    ids = set(_docs_ids())
    src = (_STATIC / "fields.js").read_text()
    preset = set(_keys(_js_array(src, "PRESET_FIELDS")))

    missing = [k for k in sorted(_optimizer_fields() - _UI_EXEMPT)
               if f"p-{k}" not in ids and f"p-opt-{k}" not in ids]
    assert not missing, f"optimizer fields with no docs entry: {missing}"
    missing = [k for k in VideoParams.model_fields if f"p-{k}" not in ids]
    assert not missing, f"preset parameters with no docs entry: {missing}"

    assert '"p-opt-"' in (_STATIC / "settings.js").read_text(), "settings.js no longer picks p-opt- anchors"
    linked = _keys(_js_array(src, "OPT_GROUPS")) + _keys(_js_array(src, "GPU_FIELDS"))
    dead = [k for k in linked if ("p-opt-" if k in preset else "p-") + k not in ids]
    assert not dead, f"说明 › links that land nowhere: {dead}"


def test_docs_page_links_resolve():
    """A docs page nobody can navigate is as good as a missing one. Every jump
    inside the page, and every 去设置页 › link out of it, has to land on
    something: settings fields are rendered as f-<key> from OPT_GROUPS and
    GPU_FIELDS, and its sections come from SECTIONS. The page also has to
    stay script-free - it is the one read when the API is refusing writes."""
    import collections
    import re

    html = (_STATIC / "docs.html").read_text()
    assert "<script" not in html.lower(), "docs.html has a script element"

    ids = _docs_ids()
    twice = sorted(k for k, n in collections.Counter(ids).items() if n > 1)
    assert not twice, f"repeated ids: {twice}"
    broken = sorted({h for h in re.findall(r'href="#([^"]+)"', html) if h not in ids})
    assert not broken, f"in-page links to nothing: {broken}"

    src = (_STATIC / "fields.js").read_text()
    fields = set(_keys(_js_array(src, "OPT_GROUPS"))) | set(_keys(_js_array(src, "GPU_FIELDS")))
    sections = set(re.findall(r'\bid: "(sec-[\w-]+)"', _js_array(src, "SECTIONS")))
    assert sections, "SECTIONS has no ids"
    for target in re.findall(r'href="/static/settings\.html#([^"]+)"', html):
        if target.startswith("f-"):
            assert target[2:] in fields, f"去设置页 › to a field the settings page does not render: {target}"
        else:
            assert target in sections, f"去设置页 › to a settings section that does not exist: {target}"


def test_config_yaml_documents_every_optimizer_field():
    """config.yaml is the only documentation most of these knobs have. A field
    that exists in the model but not in the shipped config is one a user can
    only find by reading the source."""
    import yaml
    from pathlib import Path

    from app.config import Settings

    fields = set(
        Settings.model_fields["transcode"].annotation
        .model_fields["optimizer"].annotation.model_fields
    )
    shipped = set(yaml.safe_load(
        Path("config.yaml").read_text())["transcode"]["optimizer"])
    missing = fields - shipped
    assert not missing, f"undocumented in config.yaml: {sorted(missing)}"

def _out_info(path, duration=60.0, audio=2, subs=3, codec="av1"):
    from app.analyzer import MediaInfo

    i = MediaInfo(path=Path(path))
    i.duration = duration
    i.audio_count = audio
    i.subtitle_count = subs
    i.video_codec = codec
    return i


def _src_info(tmp_path):
    return _out_info(tmp_path / "src.mkv", duration=60.0, audio=2, subs=3, codec="hevc")


def _verify(settings, monkeypatch, tmp_path, out_info):
    from app import transcoder

    out = tmp_path / "out.av1.mkv"
    out.write_bytes(b"x" * 1024)
    monkeypatch.setattr(transcoder, "analyze", lambda _s, _p: out_info)
    transcoder._verify_output(settings, _src_info(tmp_path), out)


def test_verify_output_accepts_a_matching_encode(settings, monkeypatch, tmp_path):
    # container timestamp rounding: measured ~1ms of drift on a 46-min encode
    _verify(settings, monkeypatch, tmp_path, _out_info(tmp_path, duration=60.001))


def test_verify_output_rejects_a_truncated_encode(settings, monkeypatch, tmp_path):
    from app.transcoder import TranscodeError

    with pytest.raises(TranscodeError, match="duration"):
        _verify(settings, monkeypatch, tmp_path, _out_info(tmp_path, duration=42.0))


def test_verify_output_rejects_lost_audio(settings, monkeypatch, tmp_path):
    """A Dolby Vision job feeds the encoder a video-only intermediate; without
    a re-mux the output has no audio at all and used to ship as a success."""
    from app.transcoder import TranscodeError

    with pytest.raises(TranscodeError, match="audio"):
        _verify(settings, monkeypatch, tmp_path, _out_info(tmp_path, audio=0))


def test_verify_output_rejects_lost_subtitles(settings, monkeypatch, tmp_path):
    from app.transcoder import TranscodeError

    with pytest.raises(TranscodeError, match="subtitle"):
        _verify(settings, monkeypatch, tmp_path, _out_info(tmp_path, subs=1))


def test_verify_output_counts_what_the_mux_reported(settings, monkeypatch,
                                                    tmp_path):
    """The optimizer engine leaves the source's EMPTY subtitle tracks out and
    can add an srt companion beside an ASS one, so the output deliberately
    does not match the source. The numbers come from what that mux reported
    doing - this check also runs for the av1an engine, which does neither, and
    has to stay right when the settings are off or when detection degraded to
    keeping a track it could not read."""
    from app import transcoder
    from app.transcoder import TranscodeError

    out = tmp_path / "out.av1.mkv"
    out.write_bytes(b"x" * 1024)
    src = _src_info(tmp_path)                     # three subtitle streams

    def verify(subs, dropped=0, added=0):
        monkeypatch.setattr(transcoder, "analyze",
                            lambda _s, _p: _out_info(out, subs=subs))
        transcoder._verify_output(settings, src, out, dropped, added)

    verify(1, dropped=2)                          # two empty tracks left out
    verify(4, added=1)                            # one srt companion added
    verify(2, dropped=2, added=1)                 # both at once
    verify(3)                                     # av1an: nothing changed
    # the same output from an engine that dropped nothing is still a fault,
    # and so is a track lost on top of the ones the mux accounted for
    with pytest.raises(TranscodeError, match="subtitle"):
        verify(1)
    with pytest.raises(TranscodeError, match="subtitle"):
        verify(0, dropped=2)


def test_verify_output_rejects_an_unprobeable_file(settings, monkeypatch, tmp_path):
    from app import transcoder
    from app.transcoder import TranscodeError

    out = tmp_path / "out.av1.mkv"
    out.write_bytes(b"x" * 1024)
    monkeypatch.setattr(transcoder, "analyze", lambda _s, _p: None)
    with pytest.raises(TranscodeError, match="could not probe"):
        transcoder._verify_output(settings, _src_info(tmp_path), out)


def test_verify_output_rejects_an_empty_file(settings, tmp_path):
    from app import transcoder
    from app.transcoder import TranscodeError

    out = tmp_path / "out.av1.mkv"
    out.touch()
    with pytest.raises(TranscodeError, match="no output file"):
        transcoder._verify_output(settings, _src_info(tmp_path), out)


# ---- temp cleanup has to cope with files, not just directories ----
def test_cleanup_temp_removes_files_and_dirs(tmp_path):
    """tmp_files mixes the av1an/optimizer temp trees with plain intermediates
    (a stripped DV base layer). shutil.rmtree raises NotADirectoryError on a
    file, which ignore_errors=True swallowed, so those used to be left behind."""
    from app.transcoder import _cleanup_temp

    d = tmp_path / "tree"
    (d / "nested").mkdir(parents=True)
    (d / "nested" / "chunk.ivf").write_bytes(b"x")
    f = tmp_path / "movie.dv_bl.mkv"
    f.write_bytes(b"x")

    _cleanup_temp([d, f], keep=False)
    assert not d.exists() and not f.exists()


def test_cleanup_temp_honours_keep_temp(tmp_path):
    from app.transcoder import _cleanup_temp

    f = tmp_path / "movie.dv_bl.mkv"
    f.write_bytes(b"x")
    _cleanup_temp([f], keep=True)
    assert f.exists()


def test_cleanup_temp_tolerates_already_gone(tmp_path):
    from app.transcoder import _cleanup_temp

    _cleanup_temp([tmp_path / "vanished.mkv", tmp_path / "vanished_dir"], keep=False)


# ---- run_full_transcode: temp must go on the failure path too ----
def _full_transcode_fixture(settings, tmp_path):
    from app.analyzer import MediaInfo
    from app.decisions import TranscodePlan

    settings.dirs.work = tmp_path / "work"
    settings.dirs.work.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "src.mkv"
    src.write_bytes(b"source")
    info = MediaInfo(path=src)
    info.duration, info.video_codec = 60.0, "hevc"
    info.audio_count, info.subtitle_count = 2, 3
    plan = TranscodePlan()
    plan.params = settings.transcode.video.model_copy(deep=True)
    plan.params.engine = "optimizer"
    plan.params.target_quality = "75"
    return info, plan, src, tmp_path / "out.av1.mkv"


def test_run_full_transcode_cleans_temp_on_failure(settings, monkeypatch, tmp_path):
    """A job that raises is exactly the job that gets retried twice more, so
    leaking the temp tree meant three source-sized copies per broken file."""
    from app import optimizer, transcoder
    from app.transcoder import TranscodeError

    info, plan, src, out = _full_transcode_fixture(settings, tmp_path)

    def boom(_s, _i, _p, _src, _out, tempdir, **_kw):
        (tempdir / "enc_00000.ivf").write_bytes(b"partial")
        raise TranscodeError("encoder died")

    monkeypatch.setattr(optimizer, "run_shot_transcode", boom)
    with pytest.raises(TranscodeError):
        transcoder.run_full_transcode(settings, info, plan, src, out)
    assert list(settings.dirs.work.iterdir()) == []


def test_run_full_transcode_drops_an_output_that_fails_verification(
        settings, monkeypatch, tmp_path):
    """An unverified file next to the source is what later gets mistaken for a
    finished archive - and with delete_source the source is already gone."""
    from app import optimizer, transcoder
    from app.transcoder import TranscodeError

    info, plan, src, out = _full_transcode_fixture(settings, tmp_path)

    def encode(_s, _i, _p, _src, output, _tempdir, **_kw):
        Path(output).write_bytes(b"truncated")

    monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
    monkeypatch.setattr(transcoder, "analyze",
                        lambda _s, _p: _out_info(out, duration=12.0))
    with pytest.raises(TranscodeError, match="duration"):
        transcoder.run_full_transcode(settings, info, plan, src, out)
    assert not out.exists()
    assert list(settings.dirs.work.iterdir()) == []


def test_a_p5_job_reads_its_hdr10_metadata_from_the_rpu(settings, monkeypatch, tmp_path):
    """Read even when the RPU is not being kept: it is the only place a P5
    source has its HDR10 metadata. The engine and the container both get it
    from the plan; the RPU read for it goes with the job's other work files."""
    from app import dovi, optimizer, transcoder

    info, plan, src, out = _full_transcode_fixture(settings, tmp_path)
    info.dovi = DolbyVisionInfo(present=True, profile=5, rpu_present=True)
    plan.dovi_present, plan.p5, plan.rpu_path = True, True, None
    seen = {}

    def extract(_s, _source, dest, _profile):
        dest.write_bytes(b"rpu")
        seen["rpu"] = dest
        return True

    def encode(_s, _i, p, _src, output, _tempdir, **_kw):
        seen["plan"] = (p.master_display, p.max_cll)
        Path(output).write_bytes(b"good output")

    monkeypatch.setattr(dovi, "extract_rpu", extract)
    monkeypatch.setattr(dovi, "rpu_hdr10_metadata",
                        lambda _s, rpu: dovi.parse_rpu_summary(_ALIEN_SUMMARY) if rpu.exists() else None)
    monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
    monkeypatch.setattr(transcoder, "analyze", lambda _s, _p: _out_info(out))
    transcoder.run_full_transcode(settings, info, plan, src, out)
    assert seen["rpu"].parent == settings.dirs.work
    assert seen["plan"] == ("G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1)",
                            "1001,60")
    assert list(settings.dirs.work.iterdir()) == []


def test_a_p5_rpu_that_cannot_be_read_leaves_the_defaults(settings, monkeypatch, tmp_path):
    from app import dovi, optimizer, transcoder

    info, plan, src, out = _full_transcode_fixture(settings, tmp_path)
    info.dovi = DolbyVisionInfo(present=True, profile=5, rpu_present=True)
    plan.dovi_present, plan.p5 = True, True
    plan.master_display = settings.transcode.hdr.default_master_display
    plan.max_cll = settings.transcode.hdr.default_max_cll
    seen = {}
    monkeypatch.setattr(dovi, "extract_rpu", lambda *_a: False)

    def encode(_s, _i, p, _src, output, _tempdir, **_kw):
        seen["plan"] = (p.master_display, p.max_cll)
        Path(output).write_bytes(b"good output")

    monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
    monkeypatch.setattr(transcoder, "analyze", lambda _s, _p: _out_info(out))
    transcoder.run_full_transcode(settings, info, plan, src, out)
    assert seen["plan"] == (settings.transcode.hdr.default_master_display,
                            settings.transcode.hdr.default_max_cll)


def test_run_full_transcode_keeps_a_verified_output(settings, monkeypatch, tmp_path):
    from app import optimizer, transcoder

    info, plan, src, out = _full_transcode_fixture(settings, tmp_path)

    def encode(_s, _i, _p, _src, output, _tempdir, **_kw):
        Path(output).write_bytes(b"good output")

    monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
    monkeypatch.setattr(transcoder, "analyze", lambda _s, _p: _out_info(out))
    transcoder.run_full_transcode(settings, info, plan, src, out)
    assert out.exists()
    assert list(settings.dirs.work.iterdir()) == []


def test_run_full_transcode_verifies_against_the_muxs_own_report(
        settings, monkeypatch, tmp_path):
    """The engine's mux says what it did to the subtitle streams and the check
    adds that to the source's count. A source with three of them, two empty
    and one ASS, comes out with two: one kept plus its srt companion."""
    from app import optimizer, transcoder

    info, plan, src, out = _full_transcode_fixture(settings, tmp_path)

    def encode(_s, _i, _p, _src, output, _tempdir, **_kw):
        Path(output).write_bytes(b"good output")
        return optimizer.MuxReport(dropped=2, added=1)

    monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
    monkeypatch.setattr(transcoder, "analyze",
                        lambda _s, _p: _out_info(out, subs=2))
    transcoder.run_full_transcode(settings, info, plan, src, out)
    assert out.exists()


def test_analyze_records_the_video_streams_lead(settings, monkeypatch, tmp_path):
    """ffmpeg seeks relative to the container start, the optimizer counts
    frames from the first video frame; the analyzer has to expose the gap."""
    from app import analyzer

    f = tmp_path / "bcs.mkv"
    f.write_bytes(b"x")
    monkeypatch.setattr(analyzer, "_ffprobe", lambda s, p: {
        "format": {"format_name": "matroska", "duration": "2700.0",
                   "start_time": "0.000000"},
        "streams": [
            {"codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle",
             "start_time": "0.000000"},
            {"codec_type": "video", "codec_name": "hevc", "width": 3840,
             "height": 2160, "start_time": "1.955000", "r_frame_rate": "24000/1001"},
            {"codec_type": "audio", "codec_name": "dts", "start_time": "0.008000"},
        ]})
    info = analyzer.analyze(settings, str(f))
    assert info.video_start == pytest.approx(1.955)
    assert info.format_start == 0.0
    assert info.video_lead == pytest.approx(1.955)
    # "N/A" and a missing field both read as 0, never as an exception
    monkeypatch.setattr(analyzer, "_ffprobe", lambda s, p: {
        "format": {"start_time": "N/A"},
        "streams": [{"codec_type": "video", "codec_name": "hevc",
                     "r_frame_rate": "24/1"}]})
    info = analyzer.analyze(settings, str(f))
    assert info.video_lead == 0.0


def test_ffprobe_json_survives_decoder_noise_on_stderr(settings, monkeypatch, tmp_path):
    """A DTS-HD track makes ffprobe print "[dca @ ...] Residual encoded
    channels are present without core" on stderr even at -v error. Merged
    into stdout that sat in front of the JSON, and every analysis of the
    file failed - a whole Stranger Things episode was 'analysis failed'."""
    from app import analyzer
    import subprocess as sp

    def fake_run(cmd, stdout=None, stderr=None, timeout=None, text=None, errors=None):
        class P:
            returncode = 0
            def __init__(self):
                noise = "[dca @ 0x1] Residual encoded channels are present without core\n"
                body = '{"format": {"format_name": "matroska"}, "streams": [{"codec_type": "video", "codec_name": "hevc", "r_frame_rate": "24000/1001"}]}'
                self.stdout = (noise + body) if stderr == sp.STDOUT else body
        return P()

    monkeypatch.setattr(analyzer.subprocess, "run", fake_run)
    monkeypatch.setattr(type(settings), "tool_path", lambda self, name: f"/usr/bin/{name}")
    f = tmp_path / "x.mkv"; f.write_bytes(b"x")
    info = analyzer.analyze(settings, str(f))
    assert info is not None and info.video_codec == "hevc"


def test_cgroup_memory_in_use_discounts_reclaimable_page_cache(monkeypatch, tmp_path):
    """Reading a 28GB source fills the cgroup with file cache that the kernel
    would drop on demand; counting it as used starved the probe pool (10
    workers down to 5 on a 64GB container, 49.5GB of it inactive cache)."""
    from app import sysres

    current, inactive = 61_944_049_664, 53_150_220_288          # the production reading
    (tmp_path / "memory.current").write_text(str(current))
    (tmp_path / "memory.stat").write_text(f"anon 8912896000\nfile 53350220288\ninactive_file {inactive}\nactive_file 200000000\n")
    monkeypatch.setattr(sysres, "_cgroup_v2_dir", lambda: tmp_path)
    used = sysres.memory_in_use_gb()
    assert used == pytest.approx((current - inactive) / sysres._GB, rel=1e-6)
    assert used < 9                                  # ~8.2GB that cannot be reclaimed, not 58
    # no memory.stat: fall back to the raw figure rather than fail
    (tmp_path / "memory.stat").unlink()
    assert sysres.memory_in_use_gb() == pytest.approx(current / sysres._GB)



def test_rpu_extraction_never_uses_dovi_tools_matroska_reader(settings, tmp_path, monkeypatch):
    """Handing dovi_tool an .mkv silently extracted 5819 bytes of a 46-minute
    remux - about 29 frames - exited 0 and printed nothing, so the old
    `rc == 0 and size > 0` check called it a success for a whole season. The
    same file piped through ffmpeg gives 13.4MB."""
    import shutil
    from app import dovi

    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: f"/usr/bin/{name}")
    src = tmp_path / "ep.mkv"; src.write_bytes(b"x")
    dest = tmp_path / "ep.rpu"
    seen = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen["ffmpeg"] = cmd
            self.stdout = None
        def wait(self, timeout=None): return 0

    def fake_run(cmd, **kw):
        seen["dovi"] = cmd
        dest.write_bytes(b"R" * 500_000)
        class R: returncode, stderr = 0, b""
        return R()

    monkeypatch.setattr(dovi.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(dovi.subprocess, "run", fake_run)
    monkeypatch.setattr(dovi, "_duration_seconds", lambda s, p: 100.0)
    assert dovi.extract_rpu(settings, src, dest, 7) is True
    assert "hevc_mp4toannexb" in seen["ffmpeg"]        # through ffmpeg, not the mkv reader
    assert seen["dovi"][1:] == ["extract-rpu", "-", "-o", str(dest)]


def test_a_truncated_rpu_is_a_failure_however_clean_the_exit(settings, tmp_path, monkeypatch):
    """The failure this guards against produced a valid, parseable, useless
    file: 2 bytes of RPU per second of video where a real one carries ~4800."""
    import shutil
    from app import dovi

    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: f"/usr/bin/{name}")
    src = tmp_path / "ep.mkv"; src.write_bytes(b"x")
    dest = tmp_path / "ep.rpu"

    class FakePopen:
        def __init__(self, cmd, **kw): self.stdout = None
        def wait(self, timeout=None): return 0

    def fake_run(cmd, **kw):
        dest.write_bytes(b"R" * 5819)                  # what the real bug wrote
        class R: returncode, stderr = 0, b""
        return R()

    monkeypatch.setattr(dovi.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(dovi.subprocess, "run", fake_run)
    monkeypatch.setattr(dovi, "_duration_seconds", lambda s, p: 2808.0)
    assert dovi.extract_rpu(settings, src, dest, 7) is False
    assert not dest.exists()
    # and a short source with the same file is fine - the check is a rate
    monkeypatch.setattr(dovi, "_duration_seconds", lambda s, p: 10.0)
    assert dovi.extract_rpu(settings, src, dest, 7) is True


def test_retag_walks_directories_and_touches_only_av1(settings, monkeypatch, tmp_path):
    """A season directory holds the sources as well as av1/: only AV1 files
    are rewritten, and a file whose edits did not all take is reported."""
    from typer.testing import CliRunner
    from app import analyzer, cli, transcoder

    season = tmp_path / "S1"
    (season / "av1").mkdir(parents=True)
    for name in ("av1/E01.mkv", "av1/E02.mkv", "E01.mkv", "E01.rpu", "notes.txt"):
        (season / name).write_bytes(b"x")
    single = tmp_path / "movie.mkv"
    single.write_bytes(b"x")

    def fake_analyze(s, path):
        info = MediaInfo(path=Path(path))
        info.is_av1 = "/av1/" in path or path.endswith("movie.mkv")
        return info

    seen = []
    monkeypatch.setattr(analyzer, "analyze", fake_analyze)
    monkeypatch.setattr(transcoder, "finish_metadata",
                        lambda s, path, *a, **k: seen.append(path) or path.name != "E02.mkv")
    result = CliRunner().invoke(cli.app, ["retag", str(season), str(single),
                                          str(tmp_path / "missing.mkv")])
    assert seen == [season / "av1" / "E01.mkv", season / "av1" / "E02.mkv", single]
    assert "skipped (not AV1)" in result.output and "not found" in result.output
    assert "FAILED" in result.output and result.exit_code == 1
