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


def test_a_restart_keeps_what_a_job_may_still_take_and_drops_the_rest(settings, src):
    d = prefetch.cache_dir(settings)
    k = prefetch.key(src, "scdet")
    prefetch.put_json(settings, "scdet", k, [1])
    stale = d / "grain_analyse-0123.json"
    stale.write_text("{}")
    old = time.time() - prefetch.MAX_AGE_S - 1
    os.utime(stale, (old, old))
    part = prefetch.part_path(settings, "rpu", "abc", "rpu")      # a killed run's dovi_tool output
    part.write_bytes(b"R")
    (d / "scdet_1796").mkdir()                                    # a killed scdet ahead's scratch
    (d / "x.json.12.tmp").write_text("{")
    prefetch.tidy(settings)
    assert sorted(p.name for p in d.iterdir()) == ["FORMAT", f"scdet-{k}.json"]
    assert prefetch.take_json(settings, "scdet", k) == [1]


def test_a_cache_from_another_format_is_emptied_at_start(settings, src, monkeypatch):
    k = prefetch.key(src, "scdet")
    prefetch.put_json(settings, "scdet", k, [1])
    prefetch.tidy(settings)                                       # 013221f's cache (no mark) is format 1
    assert prefetch.take_json(settings, "scdet", k) == [1]
    prefetch.put_json(settings, "scdet", k, [1])
    monkeypatch.setattr(prefetch, "FORMAT", 2)
    prefetch.tidy(settings)
    assert prefetch.take_json(settings, "scdet", k) is None
    assert (prefetch.cache_dir(settings) / "FORMAT").read_text().strip() == "2"


def test_the_mark_outlives_the_sweep(settings, src):
    prefetch.tidy(settings)
    mark = prefetch.cache_dir(settings) / "FORMAT"
    old = time.time() - prefetch.MAX_AGE_S - 1
    os.utime(mark, (old, old))
    prefetch.sweep(settings)
    assert mark.exists()


def test_the_startup_sweep_spares_a_base_a_job_may_still_take(settings, src, monkeypatch):
    from app.transcoder import sweep_stale_work

    work = settings.dirs.work
    kept, orphan = work / "E05.grain_base_1.mkv", work / "E04.grain_base_2.mkv"
    for p in (kept, orphan):
        p.write_bytes(b"b")
    prefetch.put_json(settings, "grain_denoise", prefetch.key(src, "grain_denoise", {}), {"base": str(kept)})
    settings.transcode.grain.keep_intermediate = False
    assert sweep_stale_work(settings) == 1
    assert kept.exists() and not orphan.exists()
    monkeypatch.setattr(prefetch, "FORMAT", 2)                    # a record of another format offers nothing
    assert sweep_stale_work(settings) == 1 and not kept.exists()


def test_a_job_waits_for_its_own_prefetch_and_only_that(src, tmp_path):
    other = tmp_path / "other.mkv"
    other.write_bytes(b"o")
    assert prefetch.wait(other) is False
    b = prefetch._Busy()
    b.stage, b.progress = "denoising", 0.42
    with prefetch._busy_lock:
        prefetch._busy[os.path.realpath(src)] = b
    try:
        threading.Timer(2.5, b.done.set).start()
        seen = []
        t0 = time.monotonic()
        assert prefetch.wait(src, on_stage=lambda st: seen.append(st), on_progress=lambda p: seen.append(p)) is True
        assert time.monotonic() - t0 >= 2.4
        assert seen[:2] == ["denoising", 42.0]            # the job shows the step it waits for
    finally:
        with prefetch._busy_lock:
            prefetch._busy.pop(os.path.realpath(src), None)


# ---- what is done ahead ------------------------------------------------------------------------------------------

def _steps(settings, monkeypatch, *, dv=None, p5=False, grain_auto=True, force=False, decision=None, skip=False,
           denoise_ahead=False, denoised=True):
    """prepare() with every step faked: the list records which ran (scdet with what it read)."""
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

    def scdet(_s, _info, _plan, read, _cancel):
        calls.append("scdet" if Path(read).name == "S01E04.mkv" else f"scdet {Path(read).name}")
        return True

    def denoise(_s, _p5, _src, _log, _cancel, progress=None):
        calls.append("denoise")
        if progress:
            progress(0.5)
        return {"base": str(settings.dirs.work / "S01E04.grain_base_1.mkv"), "frames": 100, "seconds": 9} \
            if denoised else None
    settings.workers.prefetch_denoise = denoise_ahead
    monkeypatch.setattr(prefetch, "room", lambda s: True)        # the work volume's free space: see its own test
    monkeypatch.setattr(dovi, "extract_rpu", extract)
    monkeypatch.setattr(grain, "analyse_ahead", analyse)
    monkeypatch.setattr(grain, "denoise_ahead", denoise)
    monkeypatch.setattr(opt, "scdet_ahead", scdet)
    return calls


@pytest.mark.parametrize("case, want, results", [
    (dict(dv=5, p5=True, decision={"on": True}), ["rpu", "grain"], 2),     # denoised: shots come from the base
    (dict(decision={"on": False}), ["grain", "scdet"], 2),
    (dict(decision={"on": False}, force=True), ["grain"], 1),              # forced by the preset: denoised too
    (dict(decision=None), ["grain"], 0),                                   # no analysis: the input is not known
    (dict(grain_auto=False), ["scdet"], 1),
    (dict(dv=5, p5=True, grain_auto=False, skip=True), [], 0),
    # the denoise ahead, and the scene detection on what it made
    (dict(dv=5, p5=True, decision={"on": True}, denoise_ahead=True),
     ["rpu", "grain", "denoise", "scdet S01E04.grain_base_1.mkv"], 4),
    (dict(decision={"on": False}, force=True, denoise_ahead=True), ["grain", "denoise", "scdet S01E04.grain_base_1.mkv"], 3),
    (dict(decision={"on": True}, denoise_ahead=True, denoised=False), ["grain", "denoise"], 1),
    (dict(decision={"on": False}, denoise_ahead=True), ["grain", "scdet"], 2),      # nothing to denoise
])
def test_what_is_done_ahead(settings, monkeypatch, src, case, want, results):
    calls = _steps(settings, monkeypatch, **case)
    done = prefetch.prepare(settings, src, "4k", None, None, lambda: False)
    assert calls == want
    assert len(done) == results
    if "rpu" in want:
        assert prefetch.take_rpu(settings, src, case["dv"], src.with_suffix(".rpu"))


@pytest.mark.parametrize("encoder, gate, want", [
    ("qsv+svt", True, ["grain", "scdet", "cards"]),
    ("qsv+svt", False, ["grain", "scdet"]),          # the running job already left its encode phase
    ("qsv+svt", None, ["grain", "scdet"]),           # no gate: not the Prefetcher, nothing on the card
    ("svt", True, ["grain", "scdet"]),               # no card probes in this probe mode
])
def test_card_probes_ahead_follow_the_scene_detection(settings, monkeypatch, src, encoder, gate, want):
    calls = _steps(settings, monkeypatch, decision={"on": False})
    settings.transcode.optimizer.probe_encoder = encoder

    def cards(_s, _info, _plan, read, _cancel, g, progress=None):
        calls.append("cards")
        return (7, 9)
    monkeypatch.setattr(opt, "cards_ahead", cards)
    done = prefetch.prepare(settings, src, "4k", None, None, lambda: False,
                            gate=None if gate is None else (lambda: gate))
    assert calls == want
    assert ("card probes (7 of 9 shots)" in done) == ("cards" in want)


def test_no_denoise_ahead_without_room_on_the_work_volume(settings, monkeypatch, src):
    calls = _steps(settings, monkeypatch, decision={"on": True}, denoise_ahead=True)
    monkeypatch.setattr(prefetch, "room", lambda s: False)
    prefetch.prepare(settings, src, "4k", None, None, lambda: False)
    assert calls == ["grain"]


def test_the_prefetch_says_which_step_it_is_at(settings, monkeypatch, src):
    _steps(settings, monkeypatch, dv=5, p5=True, decision={"on": True}, denoise_ahead=True)
    seen = []
    prefetch.prepare(settings, src, "4k", None, None, lambda: False, lambda st, p: seen.append((st, p)))
    assert [st for st, _ in seen] == ["analyzing", "rpu", "grain_analyse", "denoising", "denoising", "scenedetect"]
    assert ("denoising", 0.5) in seen


def test_each_step_says_what_it_found(settings, monkeypatch, src):
    _steps(settings, monkeypatch, dv=5, p5=True, decision={"on": True, "level": 17.6}, denoise_ahead=True)
    steps = []
    prefetch.prepare(settings, src, "4k", None, None, lambda: False, None, lambda st, d: steps.append((st, d)))
    assert steps == [("rpu", {}),
                     ("grain_analyse", {"denoise": True, "level": 17.6, "forced": False}),
                     ("denoising", {"frames": 100, "seconds": 9}),
                     ("scenedetect", {"denoised": True})]


@pytest.mark.parametrize("case, room_ok, want", [
    (dict(decision={"on": True}, denoise_ahead=True), False, ("denoising", {"skipped": "room"})),
    (dict(decision={"on": True}, denoise_ahead=True, denoised=False), True, ("denoising", {"skipped": "failed"})),
    (dict(decision=None), True, ("grain_analyse", {"skipped": "failed"})),
    (dict(decision={"on": False}, force=True), True,
     ("grain_analyse", {"denoise": True, "level": None, "forced": True})),
])
def test_a_step_left_to_the_job_says_why(settings, monkeypatch, src, case, room_ok, want):
    _steps(settings, monkeypatch, **case)
    monkeypatch.setattr(prefetch, "room", lambda s: room_ok)
    steps = []
    prefetch.prepare(settings, src, "4k", None, None, lambda: False, None, lambda st, d: steps.append((st, d)))
    assert want in steps


def test_a_base_denoised_ahead_that_nobody_took_is_removed(settings, src):
    base = settings.dirs.work / "S01E04.grain_base_7.mkv"
    base.write_bytes(b"b" * 10)
    prefetch.put_json(settings, "grain_denoise", prefetch.key(src, "grain_denoise", {}), {"base": str(base)})
    prefetch.sweep(settings)
    assert base.exists()                                          # still fresh: a job may take it
    rec = next(prefetch.cache_dir(settings).glob("grain_denoise-*.json"))
    old = time.time() - prefetch.MAX_AGE_S - 1
    os.utime(rec, (old, old))
    prefetch.sweep(settings)
    assert not base.exists() and not rec.exists()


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

        def prepare(_s, source, preset, overrides, log_path, cancel, note=None, on_step=None, gate=None):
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


def test_the_queue_page_sees_the_prefetch_while_it_runs_and_until_its_job_starts(settings, tmp_path, monkeypatch):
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
        inside, release = threading.Event(), threading.Event()

        def prepare(_s, source, preset, overrides, log_path, cancel, note=None, on_step=None, gate=None):
            on_step("rpu", {})
            note("denoising", 0.25)
            inside.set()
            release.wait(5)
            on_step("denoising", {"frames": 100, "seconds": 9})
            return ["RPU", "denoise"]
        monkeypatch.setattr(prefetch, "prepare", prepare)
        pf = prefetch.Prefetcher(settings, store)
        settings.workers.concurrency, settings.workers.prefetch_next = 1, True
        settings.workers.prefetch_denoise = True
        assert pf.status() == {"enabled": True, "denoise": True, "grain_parallel": False, "current": None}

        assert pf.kick(ja)
        assert inside.wait(5)
        cur = pf.status()["current"]
        assert (cur["job_id"], cur["source"], cur["state"], cur["stage"], cur["progress"]) == \
            (jb, "E02.mkv", "running", "denoising", 25.0)
        assert cur["steps"] == [{"stage": "rpu"}] and cur["finished_at"] is None

        release.set()
        pf.join(5)
        cur = pf.status()["current"]
        assert cur["state"] == "ready" and cur["finished_at"] and cur["stage"] == ""
        assert cur["steps"] == [{"stage": "rpu"}, {"stage": "denoising", "frames": 100, "seconds": 9}]

        store.update(jb, status=db.RUNNING)               # the job took it: its own stages say the rest
        assert pf.status()["current"] is None
    finally:
        store.close()


def test_a_prefetch_that_broke_says_so(settings, tmp_path, monkeypatch):
    from app import db

    store = db.JobStore(settings)
    try:
        a, b = tmp_path / "E01.mkv", tmp_path / "E02.mkv"
        for p in (a, b):
            p.write_bytes(b"v")
        ja = store.create(source=str(a), preset="4k")
        time.sleep(0.01)
        store.create(source=str(b), preset="4k")
        store.update(ja, status=db.RUNNING)

        def prepare(*_a, **_k):
            raise RuntimeError("grain service gone")
        monkeypatch.setattr(prefetch, "prepare", prepare)
        pf = prefetch.Prefetcher(settings, store)
        settings.workers.concurrency, settings.workers.prefetch_next = 1, True
        assert pf.kick(ja)
        pf.join(5)
        cur = pf.status()["current"]
        assert cur["state"] == "failed" and cur["error"] == "grain service gone"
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
        monkeypatch.setattr(queue_mod.prefetch, "wait",
                            lambda s, c=None, **_k: events.append(("wait", Path(s).name)))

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
