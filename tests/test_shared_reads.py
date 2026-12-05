"""probe_shared_reads: the probes of one shot chosen before any of them is
scored share one read of the reference (ShotEncoder._score_probes)."""
import json
import re
import shutil
from pathlib import Path

import pytest

from app.analyzer import MediaInfo
from app.config import Settings, VideoParams
from app.decisions import TranscodePlan
from app import optimizer as opt


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, *_a, **_k: f"/usr/bin/fake-{name}")
    s = Settings()
    s.dirs.work = tmp_path / "work"
    s.dirs.logs = tmp_path / "logs"
    s.dirs.work.mkdir(parents=True, exist_ok=True)
    s.dirs.logs.mkdir(parents=True, exist_ok=True)
    s.transcode.optimizer.scenedetect_scale = ""
    assert s.transcode.optimizer.probe_shared_reads is True      # the default
    return s


@pytest.fixture()
def info():
    i = MediaInfo(path=Path("/tmp/movie.mkv"))
    i.fps, i.duration = 30.0, 60.0
    return i


@pytest.fixture()
def plan():
    p = TranscodePlan()
    p.params = VideoParams(engine="optimizer", target_quality="75", target_metric="vmaf")
    return p


def _encoder(settings, info, plan, tmp_path, monkeypatch):
    src = tmp_path / "src.mkv"
    if not src.exists():
        src.touch()             # once: a new mtime is a new source to every prefetch key
    enc = opt.ShotEncoder(settings, info, plan, src, tmp_path / "out.mkv", tmp_path / "temp")
    enc._lead_of = lambda path: 0.0
    monkeypatch.setattr(opt, "_render_nodes", lambda: [])      # no card unless a test adds one
    return enc


def _logs(cmd):
    """The libvmaf log paths a scoring command writes, in input order."""
    lavfi = cmd[cmd.index("-lavfi") + 1]
    return [Path(m) for m in re.findall(r"log_path=([^:\[]+)", lavfi)]


def _inputs(cmd):
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == "-i"]


class FakeFfmpeg:
    """Writes a libvmaf log per log_path with the score its distorted file
    was planted with; records every command; can be told to fail."""

    def __init__(self, enc, scores):
        self.enc, self.scores, self.cmds, self.fail = enc, scores, [], None

    def __call__(self, args, timeout=None, *a, **k):
        args = [str(x) for x in args]
        self.cmds.append(args)
        if "libsvtav1" in args or "av1_vaapi" in args:
            Path(args[-1]).write_bytes(b"\0" * 1000)
            return ""
        if self.fail is not None:
            raise self.fail
        ins = _inputs(args)
        for k, log in enumerate(_logs(args)):
            crf = int(re.search(r"_(\d+)\.ivf$", ins[k]).group(1))
            log.write_text(json.dumps({"pooled_metrics": {"vmaf": {"mean": self.scores[crf]}}}))
        return ""


def test_one_distorted_input_is_the_plain_command(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    one = enc._vmaf_cmd(-1, ["-i", "d.ivf"], ["-i", "src.mkv"], ["fps=12"], Path("s.json"), 4)
    shared = enc._vmaf_cmd_shared(-1, [(["-i", "d.ivf"], Path("s.json"))], ["-i", "src.mkv"],
                                  ["fps=12"], 4)
    assert one == shared
    lavfi = one[one.index("-lavfi") + 1]
    assert "split" not in lavfi and "[dist][ref]libvmaf=" in lavfi
    assert one[-6:] == [*enc._VIDEO_ONLY_OUTPUT, "-f", "null", "-"]


def test_shared_command_splits_one_reference_read(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    cmd = enc._vmaf_cmd_shared(-1, [(["-i", "a.ivf"], Path("a.json")), (["-i", "b.ivf"], Path("b.json"))],
                               ["-ss", "1.0", "-i", "src.mkv"], ["fps=12"], 4)
    assert _inputs(cmd) == ["a.ivf", "b.ivf", "src.mkv"]          # the reference is read once
    assert cmd.count("-ss") == 1
    lavfi = cmd[cmd.index("-lavfi") + 1]
    assert "[2:v]fps=12,setpts=PTS-STARTPTS" in lavfi and "split=2[ref0][ref1]" in lavfi
    assert "[dist0][ref0]libvmaf=" in lavfi and "[dist1][ref1]libvmaf=" in lavfi
    assert _logs(cmd) == [Path("a.json"), Path("b.json")]
    # one null muxer per score: one muxer for both would interleave them
    assert cmd.count("-map") == 2 and cmd.count("null") == 2
    assert cmd[cmd.index("[scored0]") - 1] == "-map" and cmd[cmd.index("[scored1]") - 1] == "-map"


def test_zero_copy_shared_command_decodes_every_input_on_the_card(
        settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(opt, "_render_nodes", lambda: ["/dev/dri/renderD129"])
    cmd = enc._vmaf_cmd_shared(0, [(["-i", "a.ivf"], Path("a.json")), (["-i", "b.ivf"], Path("b.json"))],
                               ["-i", "src.mkv"], [], None, zero_copy=True)
    starts = [i for i, a in enumerate(cmd) if a == "-i"]
    assert [cmd[i + 1] for i in starts] == ["a.ivf", "b.ivf", "src.mkv"]
    for prev, i in zip([0] + starts, starts):      # every input carries its own hwaccel options
        assert "-hwaccel" in cmd[prev:i]
    lavfi = cmd[cmd.index("-lavfi") + 1]
    assert lavfi.count("libvmaf_sycl=") == 2 and "split=2" in lavfi
    assert lavfi.count("sycl_device=0") == 2


def test_seeded_pair_is_encoded_then_scored_in_one_read(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(enc, "_acquire_shard", lambda *a, **k: None)
    monkeypatch.setattr(enc, "_release_shard", lambda *a, **k: None)
    enc.target = 90.0
    fake = FakeFfmpeg(enc, {25: 92.0, 35: 88.0})
    monkeypatch.setattr(enc, "_run", fake)
    scores = enc._probe_shot_seeded(0, 0, 90, [18, 26, 34, 42, 50], 4, 30.0, 5)
    assert scores == {25: 92.0, 35: 88.0}
    scored = [c for c in fake.cmds if "-lavfi" in c]
    assert len(scored) == 1 and len(_inputs(scored[0])) == 3
    # both encodes ran before the score
    assert [i for i, c in enumerate(fake.cmds) if "libsvtav1" in c] == [0, 1]
    # nothing left behind
    assert not list((enc.probe_dir).glob("probe_*.ivf")) and not list(enc.probe_dir.glob("score_*.json"))


def test_plain_path_scores_its_opening_seeds_together(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(enc, "_acquire_shard", lambda *a, **k: None)
    monkeypatch.setattr(enc, "_release_shard", lambda *a, **k: None)
    settings.transcode.optimizer.probe_bracket_width = 0
    fake = FakeFfmpeg(enc, {18: 97.0, 30: 93.0, 38: 88.0, 50: 80.0})
    monkeypatch.setattr(enc, "_run", fake)
    scores = enc._probe_shot(0, 0, 90, [18, 30, 38, 50], 4)
    assert scores == {18: 97.0, 30: 93.0, 38: 88.0, 50: 80.0}
    scored = [c for c in fake.cmds if "-lavfi" in c]
    # runs of _SHARED_MAX: three together, the fourth alone
    assert sorted(len(_inputs(c)) for c in scored) == [2, 4]


def test_a_failed_shared_run_scores_each_probe_alone(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    warnings = []
    monkeypatch.setattr(opt.logger, "warning", lambda msg, *a, **k: warnings.append(msg.format(*a, **k)))
    alone = []
    monkeypatch.setattr(enc, "_score_probe",
                        lambda w0, w1, p, idx, crf, shard=None, threads=None: (alone.append(crf), 90.0 - crf)[1])
    fake = FakeFfmpeg(enc, {})
    fake.fail = opt.TranscodeError("ffmpeg failed (rc=1):\nsplit: something")
    monkeypatch.setattr(enc, "_run", fake)
    for k in range(opt.ShotEncoder._SHARED_MAX_STREAK):
        items = [(tmp_path / f"probe_00000_{c}.ivf", c) for c in (20, 30)]
        assert enc._score_probes(100 * k, 100 * k + 60, items, 0) == {20: 70.0, 30: 60.0}
    assert alone == [20, 30] * opt.ShotEncoder._SHARED_MAX_STREAK
    assert enc._shared_off and enc._shared_fallbacks == 2 * opt.ShotEncoder._SHARED_MAX_STREAK
    assert any("rest of the job scores every probe on its own" in w for w in warnings)
    # off for the job: no more shared runs
    n = len(fake.cmds)
    enc._score_probes(900, 960, [(tmp_path / "probe_00000_20.ivf", 20), (tmp_path / "probe_00000_30.ivf", 30)], 0)
    assert len(fake.cmds) == n


def test_a_shared_run_that_works_resets_the_streak(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(enc, "_score_probe", lambda w0, w1, p, idx, crf, shard=None, threads=None: 1.0)
    fake = FakeFfmpeg(enc, {20: 95.0, 30: 91.0})
    monkeypatch.setattr(enc, "_run", fake)
    items = [(tmp_path / "probe_00000_20.ivf", 20), (tmp_path / "probe_00000_30.ivf", 30)]
    for k in range(5):
        fake.fail = opt.TranscodeError("boom") if k % 2 == 0 else None
        enc._score_probes(100 * k, 100 * k + 60, items, 0)
    assert not enc._shared_off and enc._shared_scored == 4


def test_a_rebuilt_graph_sends_the_window_to_software_without_a_streak(
        settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(enc, "_score_probe", lambda w0, w1, p, idx, crf, shard=None, threads=None: 1.0)
    noted = []
    monkeypatch.setattr(enc, "_note_rebuild", lambda w0, w1, e: noted.append((w0, w1)))

    def rebuilt(*a, **k):
        raise opt.GraphRebuilt("hwaccel changed", (0, 60), "shared zero-copy score")
    monkeypatch.setattr(enc, "_score_shared", rebuilt)
    items = [(tmp_path / "probe_00000_20.ivf", 20), (tmp_path / "probe_00000_30.ivf", 30)]
    assert enc._score_probes(0, 60, items, 0) == {20: 1.0, 30: 1.0}
    assert noted == [(0, 60)] and enc._shared_streak == 0


def test_no_room_on_the_card_scores_each_probe_alone(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(enc, "_sycl_device", lambda: 0)
    monkeypatch.setattr(enc, "_zero_copy", lambda: False)
    monkeypatch.setattr(enc._gpu_vram, "reserve", lambda mb, timeout, ops=1: False)
    alone = []
    monkeypatch.setattr(enc, "_score_probe",
                        lambda w0, w1, p, idx, crf, shard=None, threads=None: (alone.append(crf), 2.0)[1])
    fake = FakeFfmpeg(enc, {})
    monkeypatch.setattr(enc, "_run", fake)
    items = [(tmp_path / "probe_00000_20.ivf", 20), (tmp_path / "probe_00000_30.ivf", 30)]
    assert enc._score_probes(0, 60, items, 0) == {20: 2.0, 30: 2.0}
    assert alone == [20, 30] and not fake.cmds and enc._shared_streak == 0


def test_a_shared_gpu_run_books_one_op_per_score(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(enc, "_sycl_device", lambda: 0)
    monkeypatch.setattr(enc, "_zero_copy", lambda: False)
    booked = []
    real_reserve, real_release = enc._gpu_vram.reserve, enc._gpu_vram.release

    def reserve(mb, timeout, ops=1):
        booked.append(ops)
        return real_reserve(mb, timeout, ops=ops)
    monkeypatch.setattr(enc._gpu_vram, "reserve", reserve)
    fake = FakeFfmpeg(enc, {20: 95.0, 30: 91.0, 40: 85.0})
    monkeypatch.setattr(enc, "_run", fake)
    items = [(tmp_path / f"probe_00000_{c}.ivf", c) for c in (20, 30, 40)]
    assert enc._score_probes(0, 60, items, 0) == {20: 95.0, 30: 91.0, 40: 85.0}
    assert booked == [3] and enc._gpu_vram._ops == 0
    cmd = [c for c in fake.cmds if "-lavfi" in c][0]
    assert cmd[cmd.index("-lavfi") + 1].count("sycl_device=0") == 3


def test_vram_budget_counts_a_shared_run_as_its_scores():
    b = opt.VramBudget(10000, 6, measure=lambda: 0.0)
    assert b.reserve(100, 0, ops=4)
    assert b.reserve(100, 0, ops=2)
    assert not b.reserve(100, 0)                 # six ops in flight
    b.release(b.booked(100), 100, ops=4)
    assert b.reserve(100, 0, ops=3)
    assert b._ops == 5


def test_card_pair_is_scored_in_one_read(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    encoded = []

    def many(w0, w1, items, shard=None):
        encoded.append([q for q, _ in items])
        for q, out in items:
            out.write_bytes(b"\0" * (100 * q))
    monkeypatch.setattr(enc, "_qsv_probe_encode_many", many)
    fake = FakeFfmpeg(enc, {18: 97.0, 50: 80.0})
    monkeypatch.setattr(enc, "_run", fake)
    settings.transcode.optimizer.gpu_probe_qs = [18, 50]
    scores, bpf = enc._probe_shot_qsv(0, 0, 90, enc._qsv_grid())
    assert scores == {18: 97.0, 50: 80.0}
    frames = 90 // enc._probing_rate()
    assert bpf == {18: 1800 / frames, 50: 5000 / frames}
    assert encoded == [[18, 50]]                    # one card read for both encodes
    assert len([c for c in fake.cmds if "-lavfi" in c]) == 1
    assert not list(enc.probe_dir.glob("gpuprobe_*.ivf"))


def test_off_is_the_old_one_probe_at_a_time(settings, info, plan, tmp_path, monkeypatch):
    settings.transcode.optimizer.probe_shared_reads = False
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    monkeypatch.setattr(enc, "_acquire_shard", lambda *a, **k: None)
    monkeypatch.setattr(enc, "_release_shard", lambda *a, **k: None)
    enc.target = 90.0
    fake = FakeFfmpeg(enc, {25: 92.0, 35: 88.0})
    monkeypatch.setattr(enc, "_run", fake)
    assert enc._probe_shot_seeded(0, 0, 90, [18, 26, 34, 42, 50], 4, 30.0, 5) == {25: 92.0, 35: 88.0}
    kinds = ["score" if "-lavfi" in c else "encode" for c in fake.cmds]
    assert kinds == ["encode", "score", "encode", "score"]
    assert all(len(_inputs(c)) == 2 for c in fake.cmds if "-lavfi" in c)


def test_metrics_other_than_vmaf_are_never_shared(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    enc.metric = "xpsnr"
    assert not enc._shared_reads(2)
    enc.metric = "vmaf"
    assert enc._shared_reads(2) and not enc._shared_reads(1)


def _card(enc, monkeypatch):
    monkeypatch.setattr(opt, "_render_nodes", lambda: ["/dev/dri/renderD129"])
    monkeypatch.setattr(opt.gpuwatch, "gpu_usable", lambda: (True, ""))


def test_card_pair_is_encoded_from_one_read(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    _card(enc, monkeypatch)
    settings.transcode.optimizer.probing_rate = 2
    cmds = []

    def run(args, timeout=None, *a, **k):
        args = [str(x) for x in args]
        cmds.append(args)
        for i, x in enumerate(args):
            if x == "ivf":
                Path(args[i + 1]).write_bytes(b"\0" * 10)
        return ""
    monkeypatch.setattr(enc, "_run", run)
    a, b = tmp_path / "a.ivf", tmp_path / "b.ivf"
    enc._qsv_probe_encode_many(0, 90, [(18, a), (50, b)])
    (cmd,) = cmds
    assert _inputs(cmd) == [str(enc.source)] and cmd.count("-ss") == 1
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.startswith("[0:v:0]fps=") and graph.endswith("split=2[enc0][enc1]")
    # each encoder gets the single encode's output options and its own q
    for k, (q, out) in enumerate(((18, a), (50, b))):
        i = cmd.index(f"[enc{k}]")
        tail = cmd[i + 1: cmd.index(str(out)) + 1]
        assert tail[tail.index("-global_quality") + 1] == str(q)
        assert "-frames:v" in tail and "av1_vaapi" in tail
    assert enc._gpu_vram._ops == 0


def test_merged_card_encode_of_a_shard_uploads_once(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    _card(enc, monkeypatch)
    cmds = []
    monkeypatch.setattr(enc, "_run", lambda args, timeout=None, *a, **k: (cmds.append([str(x) for x in args]), "")[1])
    shard = tmp_path / "s.mkv"
    enc._qsv_probe_encode_many(0, 90, [(18, tmp_path / "a.ivf"), (50, tmp_path / "b.ivf")], shard)
    (cmd,) = cmds
    assert _inputs(cmd) == [str(shard)] and "-ss" not in cmd
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.count("hwupload") == 1 and "split=2" in graph


def test_a_failed_merged_card_encode_encodes_one_by_one(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    _card(enc, monkeypatch)
    monkeypatch.setattr(opt.logger, "warning", lambda *a, **k: None)
    alone = []
    monkeypatch.setattr(enc, "_qsv_probe_encode",
                        lambda w0, w1, q, out, shard=None: (alone.append(q), out.write_bytes(b"\0" * q))[0])

    def many(*a, **k):
        raise opt.TranscodeError("ffmpeg failed (rc=1):\nFailed to allocate surface")
    monkeypatch.setattr(enc, "_qsv_probe_encode_many", many)
    fake = FakeFfmpeg(enc, {18: 97.0, 50: 80.0})
    monkeypatch.setattr(enc, "_run", fake)
    settings.transcode.optimizer.gpu_probe_qs = [18, 50]
    for k in range(opt.ShotEncoder._SHARED_MAX_STREAK):
        scores, bpf = enc._probe_shot_qsv(k, 100 * k, 100 * k + 90, enc._qsv_grid())
        assert scores == {18: 97.0, 50: 80.0} and set(bpf) == {18, 50}
    assert alone == [18, 50] * opt.ShotEncoder._SHARED_MAX_STREAK and enc._card_merge_off
    # shared SCORING is a separate switch and kept working
    assert not enc._shared_off and enc._shared_scored == 2 * opt.ShotEncoder._SHARED_MAX_STREAK


# ---- card probes ahead (workers.prefetch_cards) ----

def _scdet_ahead_planted(enc, settings):
    """What scdet_ahead leaves in the prefetch cache: cuts at 600 and 1200 of 1800 frames."""
    from app import prefetch
    n = enc.total_frames
    scores = [0.0] * n
    mafd = [0.5] * n
    for c in (600, 1200):
        scores[c], mafd[c] = 60.0, 80.0
    prefetch.put_json(settings, "scdet", enc._scdet_key(enc._scdet_cmds()),
                      {"label": "planted", "scores": scores, "pts": [i / enc.fps for i in range(n)], "mafd": mafd})


def _cards_encoder(settings, info, plan, tmp_path, monkeypatch):
    settings.transcode.optimizer.probe_encoder = "qsv+svt"
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    _card(enc, monkeypatch)
    return enc


def test_cards_ahead_leaves_the_jobs_card_probes_and_its_shots(settings, info, plan, tmp_path, monkeypatch):
    from app import prefetch
    ahead = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    _scdet_ahead_planted(ahead, settings)
    probed = []

    def card(idx, s0, s1, qg):
        probed.append(idx)
        return {min(qg): 97.0 - idx, max(qg): 80.0 - idx}, {min(qg): 1000.0, max(qg): 100.0 + idx}
    monkeypatch.setattr(ahead, "_probe_shot_qsv", card)
    assert ahead.cards_ahead(lambda: True) == (3, 3)
    assert sorted(probed) == [0, 1, 2]

    job = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    shots = job.detect_shots()                    # the scene detection ahead is still there for the job
    assert shots == [(0, 600), (600, 1200), (1200, 1800)]
    got = job._cards_from_prefetch(shots)
    qg = job._qsv_grid()
    assert got[2] == ({min(qg): 95.0, max(qg): 78.0}, {min(qg): 1000.0, max(qg): 102.0})
    assert job._cards_from_prefetch(shots) == {}  # taken once


def test_the_job_probes_on_the_card_only_what_was_not_done_ahead(settings, info, plan, tmp_path, monkeypatch):
    job = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    shots = [(0, 600), (600, 1200), (1200, 1800)]
    qg = job._qsv_grid()
    monkeypatch.setattr(job, "_cards_from_prefetch",
                        lambda sh: {0: ({min(qg): 99.0, max(qg): 60.0}, {min(qg): 9.0, max(qg): 1.0})})
    card = []
    monkeypatch.setattr(job, "_probe_shot_qsv",
                        lambda idx, s0, s1, g: (card.append(idx), ({min(g): 99.0, max(g): 60.0},
                                                                     {min(g): 9.0, max(g): 1.0}))[1])
    monkeypatch.setattr(job, "_probe_shot", lambda idx, s0, s1, grid, lp: {min(grid): 99.0, max(grid): 60.0})
    monkeypatch.setattr(job, "_mem_budget_gb", lambda: 200.0)
    monkeypatch.setattr(job, "_hold_shard", lambda *a, **k: __import__("contextlib").nullcontext())
    logs = []
    monkeypatch.setattr(job, "_mem_log", lambda m: logs.append(m))
    job.probe_all_verified(shots, list(settings.transcode.optimizer.probe_crfs))
    assert sorted(card) == [1, 2]
    assert any("plus 4 on the card and 2 on the card ahead" in m for m in logs)


def test_cards_ahead_stops_when_the_running_job_leaves_its_encode_phase(
        settings, info, plan, tmp_path, monkeypatch):
    from app import prefetch
    ahead = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    _scdet_ahead_planted(ahead, settings)
    open_ = {"v": True}

    def card(idx, s0, s1, qg):
        open_["v"] = False                         # the running job moves on while shot 0 is probed
        return {min(qg): 97.0, max(qg): 80.0}, {min(qg): 1.0, max(qg): 1.0}
    monkeypatch.setattr(ahead, "_probe_shot_qsv", card)
    monkeypatch.setattr(ahead, "_CARDS_AHEAD_WORKERS", 1)
    done, n = ahead.cards_ahead(lambda: open_["v"])
    assert (done, n) == (1, 3)                     # what it finished is kept
    job = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    assert set(job._cards_from_prefetch(job.detect_shots())) == {0}


def test_card_probes_ahead_are_not_taken_for_other_probe_windows(settings, info, plan, tmp_path, monkeypatch):
    ahead = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    _scdet_ahead_planted(ahead, settings)
    monkeypatch.setattr(ahead, "_probe_shot_qsv", lambda idx, s0, s1, qg: ({min(qg): 1.0}, {min(qg): 1.0}))
    ahead.cards_ahead(lambda: True)
    settings.transcode.optimizer.probing_rate = 3     # changed before the job started
    job = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    assert job._cards_from_prefetch(job.detect_shots()) == {}


def test_cards_ahead_needs_qsv_svt_and_the_scene_detection_ahead(settings, info, plan, tmp_path, monkeypatch):
    enc = _encoder(settings, info, plan, tmp_path, monkeypatch)
    assert enc.cards_ahead(lambda: True) is None      # probe_encoder svt
    enc = _cards_encoder(settings, info, plan, tmp_path, monkeypatch)
    ran = []
    monkeypatch.setattr(enc, "_run_scdet", lambda args: ran.append(args) or [])
    assert enc.cards_ahead(lambda: True) is None      # nothing to probe from, and no scene detection of its own
    assert not ran
