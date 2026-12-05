"""A job stopped part way - a pause, a restart, a failed attempt - goes on from what it finished (app/resume.py)."""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import optimizer as opt
from app import resume
from app.analyzer import MediaInfo
from app.config import Settings, VideoParams
from app.decisions import TranscodePlan


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, *_a, **_k: f"/usr/bin/fake-{name}")
    s = Settings()
    s.dirs.work = tmp_path / "work"
    s.dirs.logs = tmp_path / "logs"
    s.dirs.settings_file = tmp_path / "data" / "settings.json"
    s.dirs.db = tmp_path / "jobs.db"
    for d in (s.dirs.work, s.dirs.logs):
        d.mkdir(parents=True, exist_ok=True)
    s.transcode.optimizer.scenedetect_scale = ""
    # the tests below fake one probe at a time (_probe_encode_and_score); the
    # shared reads that batch them have tests of their own
    s.transcode.optimizer.probe_shared_reads = False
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


@pytest.fixture()
def src(tmp_path):
    p = tmp_path / "S01E04.mkv"
    p.write_bytes(b"source")
    return p


def _encoder(settings, info, plan, src, res, tmp_path):
    enc = opt.ShotEncoder(settings, info, plan, src, tmp_path / "out.mkv", res.engine_dir(), resume=res)
    enc._mem_budget_gb = lambda: 10.0
    enc._cores = lambda: 32
    enc._est_encode_gb = lambda frames, lp=4: 1.0
    enc._est_probe_gb = lambda frames, lp=4: 1.0
    enc._lead_of = lambda path: 0.0
    return enc


# ---- the store ---------------------------------------------------------------------------------------------------

def test_a_fresh_job_keeps_nothing_and_says_so(settings, src, plan):
    r = resume.Resume.open(settings, "j1", src, plan)
    assert r is not None and not r.resumed and r.dir == settings.dirs.work / "resume" / "j1"
    assert resume.summary(settings, "j1") is None
    r.put("grain_analyse", {"on": True})
    again = resume.Resume.open(settings, "j1", src, plan)
    assert again.resumed and again.get("grain_analyse") == {"on": True}
    assert resume.summary(settings, "j1")["analysed"] is True


@pytest.mark.parametrize("change", ["source", "preset", "optimizer"])
def test_what_was_kept_for_another_source_or_other_settings_goes(settings, src, plan, change):
    r = resume.Resume.open(settings, "j1", src, plan)
    r.put("grain_analyse", {"on": True})
    r.add_probe(0, 0, 100, {30: 95.0})
    if change == "source":
        src.write_bytes(b"another source")
    elif change == "preset":
        plan.params = plan.params.model_copy(update={"target_quality": "96"})
    else:
        settings.transcode.optimizer.max_crf_delta = 3
    settings.transcode.optimizer.encode_workers = 2              # scheduling only: would keep it on its own
    again = resume.Resume.open(settings, "j1", src, plan)
    assert not again.resumed and again.get("grain_analyse") is None and again.probes() == {}


def test_a_scheduling_setting_changed_during_a_pause_keeps_the_progress(settings, src, plan):
    resume.Resume.open(settings, "j1", src, plan).put("shots", 5)
    settings.transcode.optimizer.encode_workers = 3
    settings.transcode.optimizer.probe_workers = 7
    settings.transcode.grain.timeout_hours = 2.0
    assert resume.Resume.open(settings, "j1", src, plan).get("shots") == 5


def test_a_shot_is_taken_again_only_if_it_spans_the_same_frames(settings, src, plan):
    r = resume.Resume.open(settings, "j1", src, plan)
    r.add_probe(0, 0, 100, {30: 95.0, 34: 93.5})
    r.add_probe(1, 100, 180, {30: 96.0})
    with open(r.dir / "probes.jsonl", "a") as fh:
        fh.write('{"idx": 2, "s0": 180, "s1": 2')                  # a line a kill cut short
    kept = r.probes_for([(0, 100), (100, 200), (200, 300)])
    assert list(kept) == [0] and kept[0]["scores"] == {30: 95.0, 34: 93.5}


def test_a_shot_encode_is_taken_again_only_with_the_same_crf_and_the_file_as_written(settings, src, plan):
    r = resume.Resume.open(settings, "j1", src, plan)
    d = r.engine_dir() / "probes"
    d.mkdir()
    files = []
    for i in range(4):
        f = d / f"enc_{i:05d}.ivf"
        f.write_bytes(b"x" * (10 + i))
        r.add_encoded(i, i * 100, i * 100 + 100, 30.0, f)
        files.append(f)
    files[2].write_bytes(b"truncated")                             # not the file that was recorded
    outside = r.dir / "elsewhere.ivf"
    outside.write_bytes(b"y")
    r.add_encoded(3, 300, 400, 30.0, outside)                      # not in the engine's directory
    shots = [(i * 100, i * 100 + 100) for i in range(4)]
    kept = r.encoded_for(shots, {0: 30.0, 1: 31.0, 2: 30.0, 3: 30.0}, 30.0)
    assert list(kept) == [0]                                      # 1: another CRF, 2: changed, 3: outside


def test_the_startup_sweep_keeps_only_the_waiting_jobs(settings, src, plan):
    for jid in ("waiting", "finished", "gone"):
        resume.Resume.open(settings, jid, src, plan).put("shots", 3)
    assert resume.sweep(settings, ["waiting"]) == 2
    assert sorted(p.name for p in (settings.dirs.work / "resume").iterdir()) == ["waiting"]


def _held_base(settings, src, plan, jid):
    r = resume.Resume.open(settings, jid, src, plan)
    base = settings.dirs.work / f"{jid}.grain_base_123.mkv"
    base.write_bytes(b"base")
    r.put("grain_denoise", {"base": str(base), "frames": 1})
    return r, base


def test_a_base_taken_from_the_prefetch_is_held_by_the_kept_progress_and_goes_with_it(settings, src, plan):
    from app.transcoder import sweep_stale_work
    r, base = _held_base(settings, src, plan, "waiting")
    _, gone = _held_base(settings, src, plan, "finished")
    stray = settings.dirs.work / "x.grain_base_9.mkv"
    stray.write_bytes(b"x")
    assert resume.kept_bases(settings) == {base, gone}
    sweep_stale_work(settings)                         # the startup sweep of the work root spares what jobs hold
    assert base.exists() and gone.exists() and not stray.exists()
    resume.sweep(settings, keep=["waiting"])           # then the jobs no longer waiting let go of theirs
    assert base.exists() and not gone.exists()
    assert resume.summary(settings, "waiting")["denoised"]
    resume.Resume.drop_dir(settings, "waiting")
    assert not base.exists() and not r.dir.exists()


def test_a_held_base_goes_when_the_progress_is_made_for_another_source(settings, src, plan):
    r, base = _held_base(settings, src, plan, "j1")
    src.write_bytes(b"other content")
    assert not resume.Resume.open(settings, "j1", src, plan).resumed
    assert not base.exists()


def test_only_a_base_in_the_work_root_counts_as_held(settings, src, plan, tmp_path):
    r = resume.Resume.open(settings, "j1", src, plan)
    elsewhere = tmp_path / "elsewhere.grain_base_1.mkv"
    elsewhere.write_bytes(b"b")
    r.put("grain_denoise", {"base": str(elsewhere)})
    assert resume.kept_bases(settings) == set()
    r.drop()
    assert elsewhere.exists()


# ---- the engine --------------------------------------------------------------------------------------------------

def test_scene_detection_is_kept(settings, info, plan, src, tmp_path, monkeypatch):
    settings.transcode.optimizer.scdet_threshold = 2.0
    settings.transcode.optimizer.min_scene_len = 5
    settings.transcode.optimizer.scdet_settle = 0             # no settle check: these cuts have a flat MAFD
    r = resume.Resume.open(settings, "j1", src, plan)
    enc = _encoder(settings, info, plan, src, r, tmp_path)
    scores = [0.0] * 100
    scores[30] = scores[70] = 9.0

    def scdet(args):
        enc._frame_pts, enc._frame_mafd = [i / 30 for i in range(100)], [0.1] * 100
        return scores
    monkeypatch.setattr(enc, "_run_scdet", scdet)
    assert enc._detect_shots_scdet() == [(0, 30), (30, 70), (70, 100)]
    again = _encoder(settings, info, plan, src, resume.Resume.open(settings, "j1", src, plan), tmp_path)
    again._run_scdet = lambda args: pytest.fail("scdet ran again")
    assert again._detect_shots_scdet() == [(0, 30), (30, 70), (70, 100)]


def test_encoding_goes_on_with_the_shots_not_yet_encoded(settings, info, plan, src, tmp_path):
    shots = [(i * 50, i * 50 + 50) for i in range(8)]
    chosen = {i: 30.0 for i in range(8)}
    r = resume.Resume.open(settings, "j1", src, plan)
    enc = _encoder(settings, info, plan, src, r, tmp_path)
    enc.total_frames = 400
    stop = {"v": False}
    enc.cancel_flag = lambda: stop["v"]
    settings.transcode.optimizer.encode_workers = 1          # one at a time: a clean cut

    def encode(e, done):
        def fake(idx, s0, s1, crf, lp, slot=-1, threads=0):
            done.append(idx)
            if len(done) == 3:
                stop["v"] = True                               # paused while the third finishes
            dst = e.probe_dir / f"enc_{idx:05d}.ivf"
            dst.write_bytes(b"ivf" * (idx + 1))
            return dst
        return fake

    first = []
    enc._encode_shot = encode(enc, first)
    with pytest.raises(opt.TranscodeError, match="cancelled"):
        enc.encode_all(shots, chosen)
    kept = r.encoded_for(shots, chosen, 30.0)
    assert set(kept) <= set(first) and len(kept) >= 2

    stop["v"] = False
    again = _encoder(settings, info, plan, src, resume.Resume.open(settings, "j1", src, plan), tmp_path)
    again.total_frames = 400
    second = []
    again._encode_shot = encode(again, second)
    paths = again.encode_all(shots, chosen)
    assert not set(second) & set(kept)                         # nothing encoded twice
    assert sorted(set(second) | set(kept)) == list(range(8))
    assert [p.name for p in paths] == [f"enc_{i:05d}.ivf" for i in range(8)]

    changed = {**chosen, 1: 33.0}                         # another CRF for shot 1: it is encoded again
    third = []
    last = _encoder(settings, info, plan, src, resume.Resume.open(settings, "j1", src, plan), tmp_path)
    last.total_frames = 400
    last._encode_shot = encode(last, third)
    last.encode_all(shots, changed)
    assert third == [1]


def test_probing_goes_on_with_the_shots_not_yet_probed(settings, info, plan, src, tmp_path, monkeypatch):
    shots = [(i * 100, i * 100 + 100) for i in range(6)]
    grid = [20, 30, 40]
    r = resume.Resume.open(settings, "j1", src, plan)
    enc = _encoder(settings, info, plan, src, r, tmp_path)
    probed = []

    def fake(idx, s0, s1, g, lp):
        probed.append(idx)
        if idx == 4:
            raise opt.TranscodeError("probe of shot 4 broke")
        return {20: 99.0, 30: 95.0 - idx * 0.1, 40: 90.0}
    monkeypatch.setattr(enc, "_probe_shot", fake)
    settings.transcode.optimizer.probe_workers = 1
    with pytest.raises(opt.TranscodeError):
        enc.probe_all(shots, grid)
    kept = set(r.probes_for(shots))
    assert kept and 4 not in kept

    again = _encoder(settings, info, plan, src, resume.Resume.open(settings, "j1", src, plan), tmp_path)
    second = []
    monkeypatch.setattr(again, "_probe_shot", lambda idx, s0, s1, g, lp: (second.append(idx),
                                                                         {20: 99.0, 30: 95.0, 40: 90.0})[1])
    samples = again.probe_all(shots, grid)
    assert sorted(samples) == list(range(6)) and not set(second) & kept
    assert samples[min(kept)][30] == pytest.approx(95.0 - min(kept) * 0.1)    # the kept scores, not new ones


def test_verified_probing_goes_on_with_its_line(settings, info, plan, src, tmp_path, monkeypatch):
    """qsv+svt: the kept shots' (q*, bytes, crf*) pairs come back, so the line fitted on them seeds the rest."""
    settings.transcode.optimizer.probe_encoder = "qsv+svt"
    settings.transcode.optimizer.gpu_probe_anchors = 6
    settings.transcode.optimizer.probe_crfs = grid = list(range(18, 51, 2))
    shots = [(i * 100, (i + 1) * 100) for i in range(40)]
    crf_of = lambda i: 24.0 + (i % 4)
    q_of = lambda i: (crf_of(i) + 14.0) / 2.0

    def curve(idxs, crossing, target):
        return {i: target + (crossing - i) for i in idxs}

    def plant(e, plain, seeded):
        qgrid = e._qsv_grid()
        monkeypatch.setattr(e, "_hold_shard", lambda *a: __import__("contextlib").nullcontext())
        monkeypatch.setattr(e, "_probe_window", lambda s0, s1: (s0, s1))
        monkeypatch.setattr(e, "_probe_shot_qsv", lambda idx, s0, s1, qg: (curve(qgrid, q_of(idx), e.target),
                                                                           {max(qgrid): 100.0 + q_of(idx)}))
        monkeypatch.setattr(e, "_probe_shot", lambda idx, s0, s1, g, lp: (plain.append(idx),
                                                                          curve(grid, crf_of(idx), e.target))[1])
        monkeypatch.setattr(e, "_probe_shot_seeded", lambda idx, s0, s1, g, lp, seed, step: (
            seeded.append(idx), curve(grid, crf_of(idx), e.target))[1])

    r = resume.Resume.open(settings, "j1", src, plan)
    enc = _encoder(settings, info, plan, src, r, tmp_path)
    plant(enc, [], [])
    enc.probe_all_verified(shots, grid)
    # keep the first 30, as if the job had stopped there
    lines = (r.dir / "probes.jsonl").read_text().splitlines()
    keep = [x for x in lines if json.loads(x)["idx"] < 30]
    (r.dir / "probes.jsonl").write_text("\n".join(keep) + "\n")

    again = _encoder(settings, info, plan, src, resume.Resume.open(settings, "j1", src, plan), tmp_path)
    plain, seeded = [], []
    plant(again, plain, seeded)
    samples = again.probe_all_verified(shots, grid)
    assert len(samples) == 40 and sorted(plain + seeded) == list(range(30, 40))
    assert seeded                                       # the line came back with the kept shots
    chosen = again.pick_all_crfs(samples, grid)
    assert all(chosen[i] == pytest.approx(crf_of(i), abs=0.01) for i in range(40))


# ---- the queue ---------------------------------------------------------------------------------------------------

def _manager(settings, tmp_path, monkeypatch):
    from app import db
    from app import queue as queue_mod

    store = db.JobStore(settings)
    src = tmp_path / "E01.mkv"
    src.write_bytes(b"v")
    manager = queue_mod.TranscodeManager(settings, store)
    i = SimpleNamespace(display="hevc", width=3840, height=2160, fps=24.0, video_codec="hevc", duration=60.0,
                        size=1, audio_count=1, is_hdr=False, is_hlg=False, path=src,
                        dovi=SimpleNamespace(present=False, profile=None))
    p = TranscodePlan()
    p.params = VideoParams(engine="optimizer", target_quality="96")
    p.output_path = tmp_path / "out" / "E01.av1.mkv"
    monkeypatch.setattr(queue_mod.analyzer_mod, "analyze", lambda *a: i)
    monkeypatch.setattr(queue_mod.decisions, "decide_action", lambda *a, **k: p)
    monkeypatch.setattr(queue_mod.prefetch, "wait", lambda *a, **k: False)
    return manager, store, src, queue_mod, db


def test_pause_now_stops_the_job_keeps_its_progress_and_it_goes_on_after(settings, tmp_path, monkeypatch):
    manager, store, src, queue_mod, db = _manager(settings, tmp_path, monkeypatch)
    try:
        jid = manager.enqueue_file(str(src))
        runs = []
        started = threading.Event()

        def run(settings_, info_, plan_, source, out, log_path, *, progress_cb=None, cancel_flag=None,
                stage_cb=None, resume=None):
            runs.append(resume.resumed)
            if len(runs) == 1:
                resume.put("shots", 8)
                resume.add_probe(0, 0, 100, {30: 95.0})
                started.set()
                while not cancel_flag():
                    time.sleep(0.05)
                raise RuntimeError("Job cancelled by user")          # what the engine raises on a stop
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"av1")
        monkeypatch.setattr(queue_mod, "run_full_transcode", run)

        t = threading.Thread(target=manager._process, args=(store.next_pending(),))
        t.start()
        assert started.wait(5)
        manager.pause("web", now=True)
        t.join(10)
        row = store.get(jid)
        assert (row["status"], row["stage"]) == ("pending", "paused")
        kept = resume.summary(settings, jid)
        assert kept["shots"] == 8 and kept["probed"] == 1
        assert queue_mod.pause_state(settings) is not None     # and the queue with it: nothing else starts

        manager.resume()
        manager._process(jid)                                   # runs again: from its kept progress
        assert runs == [False, True]
        assert store.get(jid)["status"] == "done"
        assert not resume.dir_of(settings, jid).exists()        # done: the kept progress goes
    finally:
        store.close()


def test_a_cancelled_waiting_job_loses_its_kept_progress(settings, tmp_path, monkeypatch, plan):
    manager, store, src, queue_mod, db = _manager(settings, tmp_path, monkeypatch)
    try:
        jid = manager.enqueue_file(str(src))
        resume.Resume.open(settings, jid, src, plan).put("shots", 3)
        assert manager.cancel(jid) == 1
        assert not resume.dir_of(settings, jid).exists()
    finally:
        store.close()


def test_a_pause_from_the_command_line_reaches_the_running_job(settings, tmp_path, monkeypatch):
    """`cli pause --now` runs in a process of its own: stage=pausing in the DB, which the engine never writes
    over, is how it reaches the job."""
    manager, store, src, queue_mod, db = _manager(settings, tmp_path, monkeypatch)
    try:
        jid = manager.enqueue_file(str(src))
        store.update(jid, status=db.RUNNING)
        assert queue_mod.pause_running_now(store) == [jid]
        assert not store.set_stage(jid, "encoding") and store.get(jid)["stage"] == "pausing"
    finally:
        store.close()
