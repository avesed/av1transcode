"""The next job's first steps done ahead while the running one encodes (app/prefetch.py), and the places that take
what it left: the RPU in run_full_transcode, the grain analysis in grain.prepare, the scdet pass in the engine."""
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import optimizer as opt
from app import prefetch
from app.analyzer import MediaInfo
from app.config import Settings, VideoParams
from app.decisions import TranscodePlan


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, *_a, **_k: f"/usr/bin/fake-{name}")
    s = Settings()
    s.dirs.work = tmp_path / "work"
    s.dirs.logs = tmp_path / "logs"
    s.dirs.db = tmp_path / "jobs.db"
    s.dirs.work.mkdir()
    s.dirs.logs.mkdir()
    s.transcode.optimizer.scenedetect_scale = ""
    return s


@pytest.fixture()
def src(tmp_path):
    p = tmp_path / "S01E04.mkv"
    p.write_bytes(b"x" * 100)
    return p


# ---- the cache -------------------------------------------------------------------------------------------------

def test_a_result_is_keyed_by_the_file_and_what_it_depends_on(settings, src):
    k = prefetch.key(src, "scdet", ["a"])
    assert k == prefetch.key(src, "scdet", ["a"]) and k != prefetch.key(src, "scdet", ["b"])
    prefetch.put_json(settings, "scdet", k, {"x": 1})
    src.write_bytes(b"y" * 101)                                   # the file changed: a miss, never a wrong answer
    assert prefetch.take_json(settings, "scdet", prefetch.key(src, "scdet", ["a"])) is None
    assert prefetch.take_json(settings, "scdet", k) == {"x": 1}
    assert prefetch.take_json(settings, "scdet", k) is None        # taken once
    assert prefetch.key(src.with_name("gone.mkv"), "scdet") is None


def test_a_stale_result_is_dropped_not_used(settings, src):
    k = prefetch.key(src, "grain_analyse", {})
    prefetch.put_json(settings, "grain_analyse", k, {"on": True})
    p = next(prefetch.cache_dir(settings).glob("grain_analyse-*.json"))
    old = time.time() - prefetch.MAX_AGE_S - 1
    os.utime(p, (old, old))
    assert prefetch.take_json(settings, "grain_analyse", k) is None
    assert not p.exists()


def test_the_rpu_extracted_ahead_is_copied_where_the_job_wants_it(settings, src, tmp_path):
    k = prefetch.rpu_key(src, 5)
    part = prefetch.part_path(settings, "rpu", k, "rpu")
    part.write_bytes(b"RPU")
    prefetch.put_file(settings, "rpu", k, part, "rpu")
    dest = tmp_path / "out" / "rpu" / "S01E04.rpu"
    assert not prefetch.take_rpu(settings, src, 8, dest)           # another profile: not this one
    assert prefetch.take_rpu(settings, src, 5, dest) and dest.read_bytes() == b"RPU"
    assert not prefetch.take_rpu(settings, src, 5, tmp_path / "again.rpu")      # handed over once
    assert not list(prefetch.cache_dir(settings).glob("rpu-*"))


def test_the_cache_is_emptied_at_start(settings, src):
    prefetch.put_json(settings, "scdet", prefetch.key(src, "scdet"), [1])
    prefetch.clear(settings)
    assert not prefetch.cache_dir(settings).exists()


def test_a_job_waits_for_its_own_prefetch_and_only_that(src, tmp_path):
    other = tmp_path / "other.mkv"
    other.write_bytes(b"o")
    assert prefetch.wait(other) is False
    ev = threading.Event()
    with prefetch._busy_lock:
        prefetch._busy[os.path.realpath(src)] = ev
    try:
        threading.Timer(0.3, ev.set).start()
        t0 = time.monotonic()
        assert prefetch.wait(src) is True and time.monotonic() - t0 >= 0.25
    finally:
        with prefetch._busy_lock:
            prefetch._busy.pop(os.path.realpath(src), None)


# ---- what is done ahead ------------------------------------------------------------------------------------------

def _steps(settings, monkeypatch, *, dv=None, p5=False, grain_auto=True, force=False, decision=None, skip=False):
    """prepare() with every step faked: the list records which ran."""
    from app import analyzer, decisions, dovi, grain

    calls = []
    settings.transcode.dovi.enabled = True
    settings.transcode.hdr.preserve = True
    info = SimpleNamespace(dovi=SimpleNamespace(present=dv is not None, profile=dv))
    plan = SimpleNamespace(skip=skip, p5=p5, rpu_path=None,
                           params=VideoParams(engine="optimizer", grain_auto=grain_auto, grain_force=force,
                                              target_quality="96"))
    monkeypatch.setattr(analyzer, "analyze", lambda s, p: info)
    monkeypatch.setattr(decisions, "decide_action", lambda *a, **k: plan)

    def extract(_s, _src, dest, profile):
        calls.append("rpu")
        Path(dest).write_bytes(b"R")
        return True

    def analyse(_s, _p5, _src, _log, _cancel):
        calls.append("grain")
        return decision

    def scdet(_s, _info, _plan, _src, _cancel):
        calls.append("scdet")
        return True
    monkeypatch.setattr(dovi, "extract_rpu", extract)
    monkeypatch.setattr(grain, "analyse_ahead", analyse)
    monkeypatch.setattr(opt, "scdet_ahead", scdet)
    return calls


@pytest.mark.parametrize("case, want, results", [
    (dict(dv=5, p5=True, decision={"on": True}), ["rpu", "grain"], 2),     # denoised: shots come from the base
    (dict(decision={"on": False}), ["grain", "scdet"], 2),
    (dict(decision={"on": False}, force=True), ["grain"], 1),              # forced by the preset: denoised too
    (dict(decision=None), ["grain"], 0),                                   # no analysis: the input is not known
    (dict(grain_auto=False), ["scdet"], 1),
    (dict(dv=5, p5=True, grain_auto=False, skip=True), [], 0),
])
def test_what_is_done_ahead(settings, monkeypatch, src, case, want, results):
    calls = _steps(settings, monkeypatch, **case)
    done = prefetch.prepare(settings, src, "4k", None, None, lambda: False)
    assert calls == want
    assert len(done) == results
    if "rpu" in want:
        assert prefetch.take_rpu(settings, src, case["dv"], src.with_suffix(".rpu"))


def test_a_cancelled_job_stops_its_prefetch_between_steps(settings, monkeypatch, src):
    calls = _steps(settings, monkeypatch, dv=5, p5=True, decision={"on": False})
    prefetch.prepare(settings, src, "4k", None, None, lambda: "rpu" in calls)
    assert calls == ["rpu"]


# ---- scene detection --------------------------------------------------------------------------------------------

@pytest.fixture()
def info():
    i = MediaInfo(path=Path("/tmp/S01E04.mkv"))
    i.fps, i.duration = 30.0, 60.0
    return i


@pytest.fixture()
def plan():
    p = TranscodePlan()
    p.params = VideoParams(engine="optimizer", target_quality="96", target_metric="vmaf")
    return p


def _fake_scdet(monkeypatch, scores):
    calls = []

    def fake(self, args):
        calls.append(list(args))
        self._frame_pts = [i / 30 for i in range(len(scores))]
        self._frame_mafd = [s / 2 for s in scores]
        return list(scores)
    monkeypatch.setattr(opt.ShotEncoder, "_run_scdet", fake)
    return calls


def _detect(settings, info, plan, src, tmp_path, name):
    enc = opt.ShotEncoder(settings, info, plan, src, tmp_path / f"{name}.mkv", tmp_path / name)
    return enc, enc._detect_shots_scdet()


def test_scene_detection_done_ahead_is_what_the_job_would_have_detected(settings, info, plan, src, tmp_path,
                                                                         monkeypatch):
    scores = [0.1] * 100
    scores[40] = 9.0
    calls = _fake_scdet(monkeypatch, scores)
    _, expected = _detect(settings, info, plan, src, tmp_path, "direct")
    assert len(calls) == 1
    assert opt.scdet_ahead(settings, info, plan, src)
    assert len(calls) == 2
    assert not list(prefetch.cache_dir(settings).glob("scdet_*"))          # its scratch directory is gone
    enc, shots = _detect(settings, info, plan, src, tmp_path, "job")
    assert len(calls) == 2                                                 # the job decoded nothing
    assert shots == expected
    assert enc._frame_pts == [i / 30 for i in range(100)] and enc._frame_mafd[40] == 4.5
    _detect(settings, info, plan, src, tmp_path, "again")
    assert len(calls) == 3                                                 # used once


def test_scene_detection_ahead_with_other_commands_is_not_used(settings, info, plan, src, tmp_path, monkeypatch):
    """The key is every command line the pass would try: a hardware pass done ahead (VA-API scaler) is no answer
    for a job that will read in software (another scaler, other scores)."""
    monkeypatch.setattr(opt, "_render_nodes", lambda: ["/dev/dri/renderD129"])
    info.width, info.height = 3840, 2160
    settings.transcode.optimizer.scenedetect_scale = "-2:540"
    calls = _fake_scdet(monkeypatch, [0.1] * 100)
    assert opt.scdet_ahead(settings, info, plan, src)
    assert "-hwaccel" in calls[-1]
    settings.transcode.optimizer.scenedetect_hwaccel = "off"
    _detect(settings, info, plan, src, tmp_path, "job")
    assert len(calls) == 2 and "-hwaccel" not in calls[-1]


def test_scene_detection_ahead_falls_back_like_the_job(settings, info, plan, src, tmp_path, monkeypatch):
    monkeypatch.setattr(opt, "_render_nodes", lambda: ["/dev/dri/renderD129"])
    info.width, info.height = 3840, 2160
    settings.transcode.optimizer.scenedetect_scale = "-2:540"
    calls = []

    def fake(self, args):
        calls.append("vaapi" if "-hwaccel" in args else "software")
        if "-hwaccel" in args:
            raise opt.TranscodeError("filter graph rebuilt")
        self._frame_pts, self._frame_mafd = [i / 30 for i in range(60)], [0.0] * 60
        return [0.1] * 60
    monkeypatch.setattr(opt.ShotEncoder, "_run_scdet", fake)
    assert opt.scdet_ahead(settings, info, plan, src)
    _detect(settings, info, plan, src, tmp_path, "job")
    assert calls == ["vaapi", "software"]                 # the job did not try the hardware pass again


# ---- the queue ----------------------------------------------------------------------------------------------------

def test_the_next_pending_job_is_got_ready_once_and_only_with_one_worker(settings, tmp_path, monkeypatch):
    from app import db

    store = db.JobStore(settings)
    try:
        a, b = tmp_path / "E01.mkv", tmp_path / "E02.mkv"
        for p in (a, b):
            p.write_bytes(b"v")
        ja = store.create(source=str(a), preset="4k")
        time.sleep(0.01)
        jb = store.create(source=str(b), preset="4k")
        store.update(ja, status=db.RUNNING)
        got = []
        done = threading.Event()

        def prepare(_s, source, preset, overrides, log_path, cancel):
            got.append((Path(source).name, preset, log_path.name))
            done.set()
            return ["scene detection"]
        monkeypatch.setattr(prefetch, "prepare", prepare)
        pf = prefetch.Prefetcher(settings, store)

        settings.workers.concurrency = 2
        assert not pf.kick(ja)                            # two workers: the next job starts at once anyway
        settings.workers.concurrency, settings.workers.prefetch_next = 1, False
        assert not pf.kick(ja)
        settings.workers.prefetch_next = True
        assert pf.kick(ja)
        assert done.wait(5)
        pf.join(5)
        assert got == [("E02.mkv", "4k", f"job_{jb}.log")]
        assert not pf.kick(ja)                            # once per job
        assert store.get(jb)["status"] == db.PENDING      # looked at, not claimed
    finally:
        store.close()


def test_the_encode_phase_starts_the_prefetch_and_the_next_job_waits_for_it(settings, tmp_path, monkeypatch):
    from app import db
    from app import queue as queue_mod

    store = db.JobStore(settings)
    try:
        src = tmp_path / "E01.mkv"
        src.write_bytes(b"v")
        manager = queue_mod.TranscodeManager(settings, store)
        jid = manager.enqueue_file(str(src))
        info = SimpleNamespace(display="hevc", width=3840, height=2160, fps=24.0, video_codec="hevc", duration=60.0,
                               size=1, audio_count=1, is_hdr=False, is_hlg=False, path=src,
                               dovi=SimpleNamespace(present=False, profile=None))
        monkeypatch.setattr(queue_mod.analyzer_mod, "analyze", lambda *a: info)
        monkeypatch.setattr(queue_mod.decisions, "decide_action", lambda *a, **k: SimpleNamespace(
            skip=False, skip_reason="", rpu_path=None, output_path=tmp_path / "out.mkv"))
        events = []
        monkeypatch.setattr(manager._prefetch, "kick", lambda j: events.append(("kick", j)))
        monkeypatch.setattr(queue_mod.prefetch, "wait", lambda s, c=None: events.append(("wait", Path(s).name)))

        def run(*_a, stage_cb=None, **_k):
            events.append(("run",))
            for stage in ("scenedetect", "probing", "encoding", "verifying"):
                stage_cb(stage)
            (tmp_path / "out.mkv").write_bytes(b"out")
        monkeypatch.setattr(queue_mod, "run_full_transcode", run)
        manager._process(store.next_pending())
        assert events == [("wait", "E01.mkv"), ("run",), ("kick", jid)]
    finally:
        store.close()
