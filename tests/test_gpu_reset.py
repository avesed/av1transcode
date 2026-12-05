"""GT resets (owner 2026-12-05): the watcher publishes when the card reset, the app kills the probe-phase commands on
the card that started before it and runs them again at once, and the engine resets its own kills cause are not
counted as new faults."""
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

from app import gpuwatch as gw
from app import optimizer as opt
from app.analyzer import MediaInfo
from app.config import Settings, VideoParams
from app.decisions import TranscodePlan

PDEV = "0000:c6:00.0"
_H = "homeserver kernel: xe 0000:c6:00.0: [drm] "
# 2026-12-05, from the box's kern.log: a bind job that never started, the GT reset it led to, the scorers caught in
# it, the trailing "exec queue reset detected", and the engine resets of the app killing three hung scorers
NOT_STARTED = f"2026-12-05T13:33:22.700533-05:00 {_H}Tile0: GT0: Check job timeout: seqno=4294967280, " \
              "lrc_seqno=4294967280, guc_id=21, not started"
TIMEDOUT_NONE = f"2026-12-05T13:33:22.700554-05:00 {_H}Tile0: GT0: Timedout job: seqno=4294967280, " \
                "lrc_seqno=4294967280, guc_id=21, flags=0x4 in no process [-1]"
QUEUED = f"2026-12-05T13:33:22.753526-05:00 {_H}Tile0: GT0: reset queued"
STARTED = f"2026-12-05T13:33:22.753527-05:00 {_H}Tile0: GT0: reset started"
DONE = f"2026-12-05T13:33:22.767160-05:00 {_H}Tile0: GT0: reset done"
TIMEDOUT_FF = f"2026-12-05T13:33:22.767169-05:00 {_H}Tile0: GT0: Timedout job: seqno=4294967201, " \
              "lrc_seqno=4294967201, guc_id=6, flags=0x20 in ffmpeg-real [226819]"
EXEC_Q = f"2026-12-05T13:33:50.072525-05:00 {_H}exec queue reset detected"
EMPTY = f"2026-12-05T13:37:00.242563-05:00 {_H}Tile0: GT0: "
ENOENT = f"2026-12-05T13:37:00.242605-05:00 {_H}Tile0: GT0: Fault response: Unsuccessful -ENOENT"
ENGINE = f"2026-12-05T13:37:00.242607-05:00 {_H}Tile0: GT0: Engine reset: engine_class=bcs, logical_mask: 0x1, " \
         "guc_id=20, state=0x289"


def _t(line):
    return datetime.fromisoformat(line.split(" ", 1)[0]).timestamp()


LATER = _t(ENOENT) + 3600          # "now" for lines read well after they were logged


# --- the watcher --------------------------------------------------------------------------------------------------


def test_a_line_is_dated_by_its_own_timestamp_never_later_than_now():
    assert gw.line_time(STARTED, LATER) == pytest.approx(_t(STARTED))
    assert gw.line_time(STARTED, _t(STARTED) - 5) == _t(STARTED) - 5          # a clock behind the log: now
    assert gw.line_time("Dec  5 13:33:22 homeserver kernel: xe ...", 123.0) == 123.0
    assert gw.line_time("2026-12-05T18:33:22.5Z x", LATER) == pytest.approx(_t(STARTED) - 0.253527)
    assert gw.line_time("2026-12-05T13:33:22.5-0500 x", LATER) == pytest.approx(_t(STARTED) - 0.253527)


def test_a_reset_is_dated_from_its_first_line_and_its_trailing_lines_do_not_move_it():
    r = gw.Resets()
    got = [r.line(line, PDEV, _t(line)) for line in
           (NOT_STARTED, TIMEDOUT_NONE, QUEUED, STARTED, DONE, TIMEDOUT_FF, EXEC_Q, EMPTY, ENOENT, ENGINE)]
    # "not started" opens it; "reset started" is a reset every time; the rest trail it or are not resets at all
    assert got == [True, False, False, True, False, False, False, False, False, False]
    assert r.times == [pytest.approx(_t(NOT_STARTED)), pytest.approx(_t(STARTED))]
    # another card's lines are not this card's resets
    assert not r.line(STARTED.replace(PDEV, "0000:03:00.0"), PDEV, _t(STARTED) + 500)
    # "exec queue reset detected" trails a reset by up to ~2.5 min (137 s seen); later, on its own, it is a new one
    trailing = EXEC_Q.replace("13:33:50", "13:35:16")
    assert not r.line(trailing, PDEV, _t(trailing))
    lone = EXEC_Q.replace("13:33:50", "13:40:00")
    assert r.line(lone, PDEV, _t(lone)) and r.times[-1] == pytest.approx(_t(lone))
    # any other sign after BURST_S is a new one
    again = NOT_STARTED.replace("13:33:22", "13:41:05")
    assert r.line(again, PDEV, _t(again)) and r.times[-1] == pytest.approx(_t(again))


def test_the_engine_reset_of_our_own_kill_is_not_a_fault():
    h, r = gw.Health(0.0), gw.Resets()
    t_kill = _t(ENOENT) - 0.8
    kills = [[t_kill, t_kill + 0.5]]
    for line in (EMPTY, ENOENT, ENGINE):
        assert gw.kernel_line(h, r, line, PDEV, LATER, kills) in (None, "own-kill")
    assert h.last_error_at is None and h.state(LATER)[0] != "degraded"
    assert r.times == []
    # a kill still under way (no end yet) covers what is logged until it ends
    assert gw.kernel_line(h, r, ENOENT, PDEV, _t(ENOENT) + 0.1, [[t_kill, None]]) == "own-kill"
    # the same line with no kill of ours near it is a fault, as before
    assert gw.kernel_line(h, r, ENOENT, PDEV, LATER, [[t_kill - 60, t_kill - 55]]) == "error"
    assert h.last_error_at == LATER and h.state(LATER)[0] == "degraded"


def test_a_kill_window_runs_from_its_start_to_its_end_plus_the_margin():
    assert gw.own_kill(10.0, [[10.0, 12.0]], 100.0)
    assert gw.own_kill(12.0 + gw.KILL_MARGIN_S, [[10.0, 12.0]], 100.0)
    assert not gw.own_kill(12.1 + gw.KILL_MARGIN_S, [[10.0, 12.0]], 100.0)
    assert not gw.own_kill(9.0, [[10.0, 12.0]], 100.0)
    # an end that never came: open until now, but never past KILL_OPEN_S
    assert gw.own_kill(20.0, [[10.0, None]], 21.0)
    assert not gw.own_kill(10.0 + gw.KILL_OPEN_S + gw.KILL_MARGIN_S + 1, [[10.0, None]], 1000.0)
    assert not gw.own_kill(10.0, [["junk"], [None, None]], 100.0)


def test_a_reset_is_never_an_own_kill_and_still_counts():
    h, r = gw.Health(0.0), gw.Resets()
    kills = [[_t(STARTED) - 1, _t(STARTED) + 1]]
    assert gw.kernel_line(h, r, TIMEDOUT_NONE, PDEV, LATER, kills) == "reset"
    assert h.last_error_at == LATER


def test_kills_noted_by_the_app_reach_the_watcher(tmp_path, monkeypatch):
    out = tmp_path / "status.json"
    monkeypatch.setattr(gw, "_WATCH", gw.GpuWatch([], out=str(out)))
    monkeypatch.setattr(gw, "_kills", [])
    rec = gw.note_kill_start()
    on_disk = gw.read_kills(gw.kills_path(str(out)))
    assert on_disk == [[rec[0], None]]                       # written before the signal goes out
    gw.note_kill_done(rec)
    (start, end), = gw.read_kills(gw.kills_path(str(out)))
    assert start == rec[0] and end >= start
    assert gw.own_kill(end + 1.0, gw.read_kills(gw.kills_path(str(out))), end + 1.0)
    # without a watcher there is nothing to tell
    monkeypatch.setattr(gw, "_WATCH", None)
    assert gw.note_kill_start() is None
    gw.note_kill_done(None)
    assert gw.read_kills(str(tmp_path / "missing")) == []


def test_the_app_asks_for_the_first_reset_after_a_time(tmp_path):
    out = tmp_path / "status.json"
    w = gw.GpuWatch([], out=str(out))
    now = time.time()
    out.write_text(json.dumps({"t": now, "state": "degraded", "resets": [now - 100, now - 10]}))
    assert w.reset_since(now - 200) == now - 100
    w._cached = (-1e9, None)
    assert w.reset_since(now - 50) == now - 10
    w._cached = (-1e9, None)
    assert w.reset_since(now - 5) is None
    # a watcher that stopped reporting tells nothing
    out.write_text(json.dumps({"t": now - 60, "resets": [now - 10]}))
    w._cached = (-1e9, None)
    assert w.reset_since(now - 50) is None


# --- the app ------------------------------------------------------------------------------------------------------


@pytest.fixture()
def enc(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, *_a, **_k: f"/usr/bin/fake-{name}")
    s = Settings()
    s.dirs.work = tmp_path / "work"
    s.dirs.logs = tmp_path / "logs"
    s.dirs.work.mkdir(parents=True, exist_ok=True)
    s.dirs.logs.mkdir(parents=True, exist_ok=True)
    s.transcode.optimizer.scenedetect_scale = ""
    i = MediaInfo(path=Path("/tmp/movie.mkv"))
    i.fps, i.duration = 30.0, 60.0
    p = TranscodePlan()
    p.params = VideoParams(engine="optimizer", target_quality="75", target_metric="vmaf")
    src = tmp_path / "src.mkv"
    src.touch()
    e = opt.ShotEncoder(s, i, p, src, tmp_path / "out.mkv", tmp_path / "temp")
    e._lead_of = lambda path: 0.0
    monkeypatch.setattr(opt, "_render_nodes", lambda: [])
    return e


@pytest.fixture()
def kills(monkeypatch):
    got = []
    monkeypatch.setattr(gw, "note_kill_start", lambda: got.append(["start"]) or got[-1])
    monkeypatch.setattr(gw, "note_kill_done", lambda rec: rec is not None and rec.append("done"))
    return got


_SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def test_a_card_command_running_through_a_reset_is_killed_at_once(enc, kills, monkeypatch):
    asked = []

    def reset_since(t0):
        asked.append(t0)
        return t0 + 0.5 if len(asked) >= 2 else None

    monkeypatch.setattr(gw, "active", lambda: True)
    monkeypatch.setattr(gw, "reset_since", reset_since)
    monkeypatch.setattr(enc, "_RESET_POLL_S", 0.1)
    t0 = time.monotonic()
    with pytest.raises(opt.GpuReset) as e:
        enc._run([*_SLEEP, "-hwaccel", "vaapi", "-lavfi", "[0:v][1:v]libvmaf=sycl_device=0"], timeout=600)
    assert time.monotonic() - t0 < 5
    assert e.value.at == asked[0] + 0.5
    assert enc._reset_kills == 1 and not enc._procs
    assert kills == [["start", "done"]]                    # the watcher was told before and after
    assert "killed by a GPU reset" in enc._zc_summary()


def test_only_scores_and_probe_encodes_on_the_card_are_watched(enc, kills, monkeypatch):
    assert opt._reset_bound(["ffmpeg", "-init_hw_device", "vaapi=zc:/dev/dri/renderD128", "-lavfi",
                             "[0:v][1:v]libvmaf_sycl=model=x"])                        # zero-copy score
    assert opt._reset_bound(["ffmpeg", "-lavfi", "[0:v][1:v]libvmaf=model=x:sycl_device=0"])   # SYCL score
    assert opt._reset_bound(["ffmpeg", "-hwaccel", "vaapi", "-lavfi", "[0:v][1:v]libvmaf=x"])  # card reference read
    assert opt._reset_bound(["ffmpeg", "-hwaccel", "vaapi", "-c:v", "av1_vaapi", "o.ivf"])     # card probe encode
    assert not opt._reset_bound(["ffmpeg", "-lavfi", "[0:v][1:v]libvmaf=x"])                   # all on the CPU
    assert not opt._reset_bound(["ffmpeg", "-init_hw_device", "vulkan", "-c:v", "libsvtav1", "o.ivf"])  # final
    assert not opt._reset_bound(["ffmpeg", "-hwaccel", "vaapi", "-vf", "scdet", "-f", "null", "-"])

    monkeypatch.setattr(gw, "active", lambda: True)
    monkeypatch.setattr(gw, "reset_since", lambda t0: pytest.fail("asked about a reset"))
    monkeypatch.setattr(enc, "_RESET_POLL_S", 0.05)
    quick = [sys.executable, "-c", "import time; time.sleep(0.3)"]
    enc._run([*quick, "-hwaccel", "vaapi"], timeout=60)                  # on the card, not a score or probe
    enc._run([*quick, "libvmaf"], timeout=60)                            # a score, not on the card
    monkeypatch.setattr(gw, "active", lambda: False)
    enc._run([*quick, "libvmaf_sycl"], timeout=60)                       # no watcher
    assert enc._reset_kills == 0 and kills == []


def test_a_reset_before_the_start_or_none_at_all_lets_it_finish(enc, monkeypatch):
    monkeypatch.setattr(gw, "active", lambda: True)
    monkeypatch.setattr(gw, "reset_since", lambda t0: None)
    monkeypatch.setattr(enc, "_RESET_POLL_S", 0.05)
    out = enc._run([sys.executable, "-c", "import time; time.sleep(0.4); print('scored')", "libvmaf_sycl"],
                   timeout=60)
    assert out.strip() == "scored"
    # and its own timeout still holds while it is watched
    with pytest.raises(opt.CommandTimeout):
        enc._run([*_SLEEP, "libvmaf_sycl"], timeout=1)


def test_killing_a_card_command_is_noted_and_a_cpu_one_is_not(enc, kills):
    import subprocess
    for args in ([*_SLEEP, "-init_hw_device", "vulkan"], _SLEEP):
        p = subprocess.Popen(args, start_new_session=True)
        enc._terminate(p)
        assert p.wait(timeout=5) is not None
    assert kills == [["start", "done"]]


def test_a_reset_is_passed_on_whatever_the_killed_command_logged(enc, monkeypatch):
    def run(args, timeout=None):
        e = opt.GpuReset("killed", 1.0)
        e.output = "[Parsed_fps_0] hwaccel changed"           # what a rebuilt read would have logged
        raise e
    monkeypatch.setattr(enc, "_run", run)
    monkeypatch.setattr(opt, "graph_rebuilt", lambda text: "hwaccel changed")
    with pytest.raises(opt.GpuReset):
        enc._run_read(["ffmpeg", "-hwaccel", "vaapi"], 60, "card probe encode", (0, 10))


def test_a_sycl_score_killed_by_a_reset_is_scored_again_on_the_cpu_with_no_streak(enc, monkeypatch):
    monkeypatch.setattr(enc, "_sycl_device", lambda: 0)
    calls = []

    def score_on(sycl, *a, **k):
        calls.append(sycl)
        if sycl >= 0:
            raise opt.GpuReset("killed", 1.0)
        return 91.5

    monkeypatch.setattr(enc, "_score_vmaf_on", score_on)
    assert enc._score_vmaf(["-i", "d.ivf"], ["-i", "src"], [], 3, 30, frames=60) == 91.5
    assert calls == [0, -1] and enc._sycl_timeouts == 0 and enc._sycl_ok is not False


def test_a_reset_moves_no_zero_copy_card_read_or_sharing_streak(enc, monkeypatch):
    e = opt.GpuReset("killed", 1.0)
    assert enc._zc_fallback(0, 60, e) and (0, 60) not in enc._zc_bad and enc._zc_streak == 0
    assert enc._zc_fallbacks == 0
    assert enc._hwdec_fallback(0, 60, e) and (0, 60) not in enc._hwdec_bad and enc._hwdec_streak == 0

    def shared(*a, **k):
        raise e
    monkeypatch.setattr(enc, "_score_shared", shared)
    assert enc._score_shared_run(0, 60, [(Path("a.ivf"), 20), (Path("b.ivf"), 30)], 1, None) is None
    assert enc._shared_streak == 0 and enc._shared_fallbacks == 0 and not enc._shared_off
    # a cancel is still a cancel
    enc.cancel_flag = lambda: True
    assert not enc._zc_fallback(0, 60, e) and not enc._hwdec_fallback(0, 60, e)


def test_a_merged_card_encode_hit_by_a_reset_leaves_the_shot_to_svt_with_no_streak(enc, monkeypatch):
    def many(*a, **k):
        raise opt.GpuReset("killed", 1.0)
    monkeypatch.setattr(enc, "_qsv_probe_encode_many", many)
    monkeypatch.setattr(enc, "_qsv_probe_encode", lambda *a, **k: pytest.fail("encoded one by one"))
    with pytest.raises(opt.GpuReset):
        enc._qsv_score_together(1, 0, 60, [18, 40], None)
    assert enc._card_merge_streak == 0 and not enc._card_merge_off


def test_the_watcher_loop_publishes_resets_and_leaves_out_our_kills(tmp_path, monkeypatch):
    import os
    out, klog = tmp_path / "status.json", tmp_path / "kern.log"
    klog.write_text("")
    monkeypatch.setattr(gw, "render_pdev", lambda node: PDEV)
    monkeypatch.setattr(gw, "gpu_test", lambda *a: (True, ""))
    monkeypatch.setattr(gw, "drm_vram_used_mb", lambda pdev: 1.0)
    iso = lambda t: datetime.fromtimestamp(t).astimezone().isoformat()     # noqa: E731
    loops, mark = [], {}
    parent = os.getppid()

    def sleep(s):
        loops.append(s)
        if len(loops) == 1:
            now = mark["now"] = time.time()
            gw._write(gw.kills_path(str(out)), {"kills": [[now - 1.0, now - 0.6]]})
            with open(klog, "a") as fh:
                fh.write(f"{iso(now - 0.5)} {_H}Tile0: GT0: Fault response: Unsuccessful -ENOENT\n")
                fh.write(f"{iso(now - 0.2)} {_H}Tile0: GT0: reset started\n")

    monkeypatch.setattr(gw.time, "sleep", sleep)
    monkeypatch.setattr(gw.os, "getppid", lambda: parent if len(loops) < 3 else -1)
    gw.child_main(["--out", str(out), "--node", "/dev/dri/renderD128", "--kernlog", str(klog)])
    st = json.loads(out.read_text())
    assert st["own_kill_lines"] == 1 and "ENOENT" in st["last_own_kill_line"]
    assert st["resets"] == [pytest.approx(mark["now"] - 0.2, abs=1e-3)]
    assert st["state"] == "degraded" and "reset started" in st["last_error"]
    assert gw.read_resets(gw.resets_path(str(out))) == st["resets"]     # what a replaced child starts from


# --- card work whose output is kept: P5 final encodes and shards, the grain service's steps, scdet ----------------


def test_the_reset_history_outlives_the_child_and_a_day_of_it_is_kept(tmp_path):
    now = time.time()
    r = gw.Resets([now - 90000, now - 600, "x" and now - 300], now=now)
    assert r.times == [now - 600, now - 300]                 # older than RESETS_KEEP_S: dropped
    # an "exec queue reset detected" trailing the last kept reset is still trailing after a restart
    trail = gw.Resets([now - 100], now=now)
    assert not trail.line(EXEC_Q, PDEV, now)
    assert gw.read_resets(str(tmp_path / "none")) == []


def test_resets_in_a_span_wait_for_the_watcher_to_have_read_past_its_end(tmp_path):
    out = tmp_path / "status.json"
    w = gw.GpuWatch([], out=str(out))
    now = time.time()
    out.write_text(json.dumps({"t": now + 1, "resets": [now - 50, now - 5, now + 0.5]}))
    assert w.resets_between(now - 10, now) == [now - 5]
    # a watcher that has not read the log past the span's end yet is waited for, up to `settle`
    out.write_text(json.dumps({"t": now - 3, "resets": [now - 5]}))
    t0 = time.monotonic()
    assert w.resets_between(now - 10, now, settle=0.4) == [now - 5]
    assert 0.35 <= time.monotonic() - t0 < 2
    # no status at all: the history file
    out.unlink()
    Path(gw.resets_path(str(out))).write_text(json.dumps({"resets": [now - 7]}))
    assert w.resets_between(now - 10, now, settle=0) == [now - 7]


class _Watch:
    """gpuwatch as _card_redo sees it: resets planted per call, waits recorded."""

    def __init__(self, monkeypatch):
        self.since, self.between, self.waits = [], [], []
        monkeypatch.setattr(gw, "active", lambda: True)
        monkeypatch.setattr(gw, "reset_since", lambda t0: self.since.pop(0) if self.since else None)
        monkeypatch.setattr(gw, "resets_between",
                            lambda t0, t1=None, settle=3.0: self.between.pop(0) if self.between else [])
        monkeypatch.setattr(gw, "wait_usable", lambda cancel, what, poll=5.0, who="": self.waits.append(what))


def test_kept_card_work_hit_by_a_reset_is_done_again(enc, monkeypatch):
    w = _Watch(monkeypatch)
    runs = []

    def work(outcomes):
        def fn():
            runs.append(1)
            o = outcomes.pop(0)
            if isinstance(o, Exception):
                raise o
            return o
        return fn

    # killed for a reset, then fine
    assert enc._card_redo("shot 3's final encode", work([opt.GpuReset("killed", 5.0), "ok"])) == "ok"
    assert w.waits == ["shot 3's final encode"] and enc._reset_redos == 1
    # failed with a reset during it, then fine
    w.between = [[7.0]]
    assert enc._card_redo("x", work([opt.TranscodeError("vulkan: device lost"), "ok"])) == "ok"
    assert enc._reset_redos == 2
    # finished, but a reset was already reported during it
    w.since = [9.0]
    assert enc._card_redo("x", work(["first", "second"])) == "second"
    assert enc._reset_redos == 3
    # a failure with no reset is a failure
    with pytest.raises(opt.TranscodeError, match="no such file"):
        enc._card_redo("x", work([opt.TranscodeError("no such file")]))
    # a reset every time: fails after _CARD_REDO_MAX tries
    runs.clear()
    with pytest.raises(opt.TranscodeError, match="hit by a GPU reset 3 times"):
        enc._card_redo("x", work([opt.GpuReset("k", 1.0)] * 3))
    assert len(runs) == 3
    assert "done again after a GPU reset" in enc._zc_summary()


def test_without_a_watcher_kept_card_work_runs_once(enc, monkeypatch):
    monkeypatch.setattr(gw, "active", lambda: False)
    with pytest.raises(opt.GpuReset):
        enc._card_redo("x", lambda: (_ for _ in ()).throw(opt.GpuReset("k", 1.0)))


def test_p5_shots_a_late_reported_reset_hit_are_encoded_again(enc, monkeypatch):
    w = _Watch(monkeypatch)
    enc._p5 = True
    shots = [(0, 50), (50, 100), (100, 150)]
    enc.total_frames = 150
    clock = {"t": 1000.0}
    encoded = []

    def fake_encode(idx, s0, s1, crf, lp, slot=-1, threads=0):
        encoded.append(idx)
        a = clock["t"]
        clock["t"] += 10
        enc._card_runs[idx] = (a + 10 * idx, a + 10 * idx + 5)
        dst = enc.probe_dir / f"enc_{idx:05d}.ivf"
        dst.write_bytes(b"ivf")
        return dst

    enc._encode_shot = fake_encode
    first = {}

    def between(t0, t1=None, settle=3.0):
        if not first:
            first["runs"] = dict(enc._card_runs)
            r = enc._card_runs[1]
            return [r[1] - 1.0]            # inside shot 1's run, reported after it finished
        return []

    monkeypatch.setattr(gw, "resets_between", between)
    paths = enc.encode_all(shots, {i: 30.0 for i in range(3)})
    assert sorted(encoded) == [0, 1, 1, 2] and len(paths) == 3
    assert enc._reset_redos == 1


def test_the_grain_service_runs_a_step_a_reset_went_through_again(tmp_path, monkeypatch):
    from app import grain
    svc = grain.GrainService("http://grain", 3600, log_path=tmp_path / "job.log")
    monkeypatch.setattr(gw, "wait_usable", lambda *a, **k: None)
    outcomes, hits = [], []
    monkeypatch.setattr(svc, "_run_once", lambda *a, **k: (lambda o: (_ for _ in ()).throw(o)
                                                           if isinstance(o, Exception) else o)(outcomes.pop(0)))
    monkeypatch.setattr(gw, "resets_between", lambda t0, t1=None, settle=3.0: hits.pop(0) if hits else [])

    # a denoise that finished through a reset is not trusted: once more
    outcomes[:] = [{"try": 1}, {"try": 2}]
    hits[:] = [[time.time()], []]
    assert svc.run("denoise", {}) == {"try": 2}
    # one that failed through a reset runs again instead of the job going on without it
    outcomes[:] = [grain.GrainError("denoise failed: UR_RESULT_ERROR_DEVICE_LOST"), {"try": 2}]
    hits[:] = [[time.time()]]
    assert svc.run("denoise", {}) == {"try": 2}
    # a failure with no reset fails as before
    outcomes[:] = [grain.GrainError("denoise failed: bad input")]
    with pytest.raises(grain.GrainError, match="bad input"):
        svc.run("denoise", {})
    # resets on every try: the last finished one is kept, with a warning in the job log
    outcomes[:] = [{"try": 1}, {"try": 2}, {"try": 3}]
    hits[:] = [[time.time()]] * 3
    assert svc.run("grain", {}) == {"try": 3}
    log = (tmp_path / "job.log").read_text()
    assert "its output is not trusted, it runs again" in log and "on every one of its 3 tries; kept" in log
    # a cancel is not run again
    outcomes[:] = [grain.GrainError("denoise: cancelled")]
    hits[:] = [[time.time()]]
    with pytest.raises(grain.GrainError, match="cancelled"):
        svc.run("denoise", {}, cancel_flag=lambda: True)


def test_a_scdet_read_on_the_card_a_reset_went_through_is_kept_and_said_so(enc, tmp_path, monkeypatch):
    script = tmp_path / "ff"
    script.write_text("#!/bin/sh\nprintf 'frame:0 pts:0 pts_time:0\\nlavfi.scd.mafd=0.5\\nlavfi.scd.score=0.1\\n'\n")
    script.chmod(0o755)
    monkeypatch.setattr(gw, "resets_between", lambda t0, t1=None, settle=3.0: [t0 + 1])
    warned = []
    monkeypatch.setattr(opt.logger, "warning", lambda *a, **k: warned.append(a[0]))
    assert enc._run_scdet([str(script), "-hwaccel", "vaapi"]) == [0.1]
    assert any("ran through GPU reset" in w for w in warned)
    warned.clear()
    assert enc._run_scdet([str(script)]) == [0.1]           # a software read: nothing to say
    assert warned == []
