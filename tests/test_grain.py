"""grain_auto: the grain service client (app/grain.py) and its place in run_full_transcode.

A fake grain service stands in for the GPU one: its "denoise" re-encodes the source's video at a constant frame rate
(what the real one writes, holes and all lost) and its "grain" hands the video back unchanged, so these tests check
what this repo does with the service's files - timestamps, tracks, frame counts, failure handling - on real media.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app import grain
from app.config import load_settings

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("mkvmerge")),
                                reason="needs ffmpeg and mkvmerge")


@pytest.fixture()
def settings(tmp_path):
    s = load_settings()
    s.dirs.work = tmp_path / "work"
    s.dirs.work.mkdir()
    return s


def run(*cmd):
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def timestamps(path: Path) -> list:
    out = Path(tempfile.mkdtemp()) / "ts.txt"            # not beside path: that may be the work dir under test
    tid = next(t["id"] for t in json.loads(subprocess.run(["mkvmerge", "-J", str(path)], capture_output=True,
                                                           text=True).stdout)["tracks"] if t["type"] == "video")
    run("mkvextract", path, "timestamps_v2", f"{tid}:{out}")
    return [float(x) for x in out.read_text().splitlines() if x and not x.startswith("#")]


def rate(path: Path) -> str:
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()


def tracks(path: Path) -> list:
    return [t["type"] for t in json.loads(subprocess.run(["mkvmerge", "-J", str(path)], capture_output=True,
                                                         text=True).stdout)["tracks"]]


@pytest.fixture()
def holey_source(tmp_path):
    """24 fps video with a 3-frame hole after frame 23, plus an audio track: what the timeline-slot engine keeps."""
    raw = tmp_path / "raw.mkv"
    run("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2.2", "-frames:v", "48", "-c:v", "ffv1", "-c:a", "flac", raw)
    ts = tmp_path / "hole.txt"
    stamps = [i * 1000 / 24 for i in range(24)] + [(i + 3) * 1000 / 24 for i in range(24, 48)]
    ts.write_text("# timestamp format v2\n" + "".join(f"{t:.3f}\n" for t in stamps))
    src = tmp_path / "src.mkv"
    run("mkvmerge", "-q", "-o", src, "--timestamps", f"0:{ts}", raw)
    run("mkvpropedit", "-q", src, "--edit", "track:v1", "--set", "default-duration=41666667")   # as a remux has it
    return src


class FakeService:
    """The grain service's HTTP API with scripted results. denoise: CFR re-encode of the source's video
    (drop_frame=True loses one); grain: the video handed back; fail: kinds that fail. Every job has three output
    lines, "<kind>: line <n>", sent for ?since= (lines=False: a server from before it, which sends none)."""
    def __init__(self, on=True, drop_frame=False, fail=(), lines=True, dovi=True):
        self.on, self.drop_frame, self.fail, self.lines, self.calls = on, drop_frame, set(fail), lines, []
        self.dovi = dovi                 # applies a P5 source's RPU when asked to (False: an image from before)
        svc = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                if self.path == "/jobs":
                    svc.calls.append(body)
                    return self._send({"id": f"{len(svc.calls):04x}"})
                self._send({})

            def do_GET(self):
                path, _, query = self.path.partition("?")
                job = svc.calls[int(path.rsplit("/", 1)[1], 16) - 1]
                v = svc.result(job)
                if svc.lines and query.startswith("since="):
                    out = [f"{job['kind']}: line {n}" for n in range(3)]
                    since = int(query[6:])
                    v.update(lines=out[since:], lines_from=since, nlog=len(out))
                self._send(v)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def result(self, job):
        v = self._result(job)
        if self.dovi and job.get("dovi") and v.get("state") == "done":
            v["result"] = dict(v["result"], dovi=True)
        return v

    def _result(self, job):
        kind = job["kind"]
        if kind in self.fail:
            return {"state": "failed", "error": f"{kind} broke", "log": ["boom"]}
        if kind == "analyse":
            return {"state": "done", "progress": 1, "result": {"class": "grain" if self.on else "clean", "on": self.on,
                                                               "why": "scripted", "level": 30, "features": {}}}
        if kind == "denoise" and not Path(job["out"]).exists():
            n = "-frames:v 47" if self.drop_frame else ""
            subprocess.run(f"ffmpeg -v error -i {job['source']} -map 0:v:0 -fps_mode passthrough -f rawvideo "
                           f"-pix_fmt yuv420p - | "
                           f"ffmpeg -v error -y -f rawvideo -pix_fmt yuv420p -s 160x120 -r 24 -i - {n} -c:v ffv1 "
                           f"{job['out']}", shell=True, check=True)
            return {"state": "running", "progress": 0.5}           # one poll in flight before it is done
        if kind == "denoise":
            return {"state": "done", "progress": 1, "result": {"out": job["out"], "model": job.get("model")}}
        if kind == "grain":
            shutil.copy(job["video"], job["out"])
            return {"state": "done", "progress": 1, "result": {"target": {"y": [1.0] * 11},
                                                               "flicker": {"source": {"fine_swing": 0.03},
                                                                           "auto": {"fine_swing": 0.033}}}}
        return {"state": "failed", "error": "unknown kind"}

    def close(self):
        self.httpd.shutdown()


@pytest.fixture()
def service(settings):
    svcs = []

    def make(**kw):
        s = FakeService(**kw)
        settings.transcode.grain.url = s.url
        svcs.append(s)
        return s
    yield make
    for s in svcs:
        s.close()


def _info(src):
    from app.analyzer import MediaInfo
    return MediaInfo(path=src)


def _video(engine="optimizer", force=False):
    from app.config import VideoParams
    return VideoParams(engine=engine, grain_auto=True, grain_force=force)


def test_off_encodes_the_input_as_it_is(settings, service, holey_source):
    service(on=False)
    tmp = []
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, tmp)
    assert out == holey_source and ctx is None
    assert list(settings.dirs.work.iterdir()) == []


def test_forced_denoises_what_the_analysis_calls_off(settings, service, holey_source):
    s = service(on=False)
    tmp = []
    out, ctx = grain.prepare(settings, _info(holey_source), _video(force=True), False, holey_source,
                             settings.dirs.work, tmp)
    assert ctx is not None and out != holey_source and out.exists()
    assert [k["kind"] for k in s.calls] == ["analyse", "denoise"]


def test_an_analysis_done_ahead_is_not_asked_for_again(settings, service, holey_source):
    """The prefetch (app/prefetch.py) analysed the source while the job before it encoded: prepare() takes that
    decision instead of asking the service a second time - once, then it asks again."""
    s = service(on=True)
    assert grain.analyse_ahead(settings, False, holey_source, None)["on"] is True
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [])
    assert ctx is not None and out != holey_source
    assert [k["kind"] for k in s.calls] == ["analyse", "denoise"]
    grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [])
    assert [k["kind"] for k in s.calls] == ["analyse", "denoise", "analyse", "denoise"]


def test_an_analysis_ahead_for_a_p5_source_is_keyed_by_its_rpu_request(settings, service, holey_source):
    """What the service was asked decides what the answer means: an analysis of the raw base layer is no answer for
    a read with the RPU applied."""
    s = service(on=False)
    grain.analyse_ahead(settings, False, holey_source, None)
    grain.prepare(settings, _info(holey_source), _video(), True, holey_source, settings.dirs.work, [])
    assert [k["kind"] for k in s.calls] == ["analyse", "analyse"] and "dovi" in s.calls[1]


def test_a_base_denoised_ahead_is_what_prepare_hands_the_engine(settings, service, holey_source):
    """workers.prefetch_denoise: the base built while the job before encoded is the very file prepare() would build
    (the source's timestamps on the denoised frames), and prepare() hands it over instead of denoising again."""
    s = service(on=True)
    rec = grain.denoise_ahead(settings, False, holey_source, None)
    base = Path(rec["base"])
    assert base.parent == settings.dirs.work and rec["frames"] == 48
    assert timestamps(base) == timestamps(holey_source)
    tmp = []
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, tmp)
    assert out == base and ctx is not None and base in tmp
    assert [k["kind"] for k in s.calls] == ["denoise", "analyse"]


def test_only_the_denoise_ahead_asks_to_run_beside_a_grain_step(settings, service, holey_source):
    """workers.grain_parallel: the next job's denoise may share the card with the running job's grain synthesis;
    a job's own denoise never needs to (nothing of the queue's runs beside it)."""
    s = service(on=True)
    settings.workers.grain_parallel = True
    grain.denoise_ahead(settings, False, holey_source, None)
    settings.transcode.grain.model = "v3s2"                     # not the base made ahead: the job denoises itself
    grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [])
    assert [(c["kind"], c.get("pair")) for c in s.calls] == [("denoise", True), ("analyse", None), ("denoise", None)]
    settings.workers.grain_parallel = False
    grain.denoise_ahead(settings, False, holey_source, None)
    assert "pair" not in s.calls[-1]


def test_a_base_denoised_ahead_with_another_model_is_not_used(settings, service, holey_source):
    s = service(on=True)
    settings.transcode.grain.model = "v3s2"
    grain.denoise_ahead(settings, False, holey_source, None)
    settings.transcode.grain.model = "v3g"
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [])
    assert ctx is not None
    assert [k["kind"] for k in s.calls] == ["denoise", "analyse", "denoise"]
    assert s.calls[2]["model"] == "v3g"


def test_a_stopped_job_takes_its_kept_analysis_and_base(settings, service, holey_source):
    """app/resume.py: a job paused, restarted or retried after its denoise goes on with the base it built (kept in
    its own directory, out of the job's cleanup) and the analysis it got, asking the service for neither again."""
    from app import resume
    s = service(on=True)
    r = resume.Resume.open(settings, "j1", holey_source, None)
    tmp = []
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, tmp,
                             resume=r)
    assert ctx is not None and out.parent == r.dir and out not in tmp
    assert [k["kind"] for k in s.calls] == ["analyse", "denoise"]
    again = resume.Resume.open(settings, "j1", holey_source, None)
    assert again.resumed
    tmp = []
    out2, ctx2 = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work,
                               tmp, resume=again)
    assert out2 == out and ctx2 is not None and tmp == []
    assert [k["kind"] for k in s.calls] == ["analyse", "denoise"]
    assert resume.summary(settings, "j1")["denoised"]
    again.drop()
    assert not out.exists()


def test_a_base_denoised_ahead_stays_put_and_belongs_to_the_jobs_kept_progress(settings, service, holey_source):
    """Not moved into the job's directory: the scene detection done ahead on it is keyed by its path (moving it
    made E06 run scdet again, 12-03). The job's kept progress owns it: the startup sweep spares it, a drop removes
    it."""
    from app import resume
    from app.transcoder import sweep_stale_work
    s = service(on=True)
    rec = grain.denoise_ahead(settings, False, holey_source, None)
    r = resume.Resume.open(settings, "j1", holey_source, None)
    tmp = []
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, tmp,
                             resume=r)
    assert out == Path(rec["base"]) and out.is_file() and out not in tmp
    assert r.get("grain_denoise")["base"] == str(out) and resume.kept_bases(settings) == {out}
    sweep_stale_work(settings)
    assert out.is_file()
    grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [],
                  resume=resume.Resume.open(settings, "j1", holey_source, None))
    assert [k["kind"] for k in s.calls] == ["denoise", "analyse"]
    r.drop()
    assert not out.exists()


def test_an_unreachable_service_degrades_to_the_plain_encode(settings, holey_source):
    settings.transcode.grain.url = "http://127.0.0.1:9"
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [])
    assert out == holey_source and ctx is None


def test_av1an_never_asks_the_service(settings, service, holey_source):
    s = service()
    out, ctx = grain.prepare(settings, _info(holey_source), _video("av1an"), False, holey_source,
                             settings.dirs.work, [])
    assert out == holey_source and ctx is None
    assert s.calls == []


def test_every_step_reads_a_p5_source_with_its_rpu_applied(settings, service, holey_source, av1_output):
    """A P5 base layer is IPTPQc2: analysed, denoised or compared as it is, the service would describe a picture
    nobody sees. Every step is asked to apply the RPU on the engine's own Vulkan device, and the context carries
    that to the grain step after the encode."""
    s = service()
    settings.transcode.dovi.vulkan_device = "0"
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), True, holey_source, settings.dirs.work, [])
    assert ctx is not None and out != holey_source
    grain.finish(settings, ctx, av1_output, [24, 24], settings.dirs.work)
    assert [c["kind"] for c in s.calls] == ["analyse", "denoise", "grain"]
    assert all(c["dovi"] == {"vulkan_device": "0"} for c in s.calls)


def test_other_sources_are_read_as_they_are(settings, service, holey_source):
    s = service()
    grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [])
    assert s.calls and not any("dovi" in c for c in s.calls)


def test_a_service_that_cannot_apply_the_rpu_leaves_p5_without_grain_auto(settings, service, holey_source):
    """A grain image from before P5 support ignores the parameter and works on the raw base layer, and its
    denoised intermediate would reach the engine as HDR10. Without the service's word that it applied the RPU the
    P5 source is encoded as it would be without grain_auto - before anything is denoised."""
    s = service(dovi=False)
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), True, holey_source, settings.dirs.work, [])
    assert out == holey_source and ctx is None
    assert [c["kind"] for c in s.calls] == ["analyse"]


def test_a_p5_grain_job_tells_the_engine_the_rpu_is_applied(settings, monkeypatch, tmp_path, holey_source):
    """The denoised intermediate is the converted picture: the engine must not apply the RPU to it again."""
    from app import optimizer, transcoder
    from app.analyzer import MediaInfo
    from app.decisions import TranscodePlan
    from app.optimizer import MuxReport

    seen = {}
    for p5, denoised in ((True, True), (True, False), (False, True)):
        plan = TranscodePlan()
        plan.params, plan.p5 = _video(), p5
        base = settings.dirs.work / "base.mkv"

        def prepare(*a, _d=denoised, **_kw):
            if not _d:
                return a[4], None
            base.write_bytes(b"denoised")
            return base, grain.GrainContext(None, holey_source, {})

        def encode(_s, _i, p, _src, output, _tempdir, **_kw):
            seen[(p.p5, denoised)] = p.rpu_applied
            Path(output).write_bytes(b"encoded")
            return MuxReport(shots=(48,))
        monkeypatch.setattr(grain, "prepare", prepare)
        monkeypatch.setattr(grain, "finish", lambda *_a, **_k: None)
        monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
        try:
            transcoder.run_full_transcode(settings, MediaInfo(path=holey_source), plan, holey_source,
                                          tmp_path / "o.mkv")
        except Exception:                # the stand-in output is not a real file; only what the engine got matters
            pass
    assert seen == {(True, True): True, (True, False): False, (False, True): False}


def test_the_server_turns_the_dovi_parameter_into_the_steps_environment():
    srv = _server_module()
    job = srv.Job("denoise", {"dovi": {"vulkan_device": "0"}})
    env = srv.dovi_env(job, "/media/input/a.mp4")
    assert env == {"GRAIN_DOVI_SRC": "/media/input/a.mp4", "GRAIN_DOVI_VK": "0"}
    assert srv.with_dovi({"out": "x"}, env) == {"out": "x", "dovi": True}
    assert srv.dovi_env(srv.Job("denoise", {}), "/media/input/a.mp4") == {}
    assert srv.with_dovi({"out": "x"}, {}) == {"out": "x"}


def _dvsrc(monkeypatch, src, vk="0"):
    import importlib.util
    monkeypatch.setenv("GRAIN_DOVI_SRC", str(src))
    monkeypatch.setenv("GRAIN_DOVI_VK", vk)
    spec = importlib.util.spec_from_file_location("dvsrc", Path(__file__).parents[1] / "grain" / "dvsrc.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_only_the_p5_source_is_read_through_the_rpu(monkeypatch, tmp_path):
    """The service also reads what it wrote and what the engine encoded - HDR10 already, read as they are."""
    src, other = tmp_path / "src.mp4", tmp_path / "enc.ivf"
    src.touch()
    other.touch()
    d = _dvsrc(monkeypatch, src)
    from app import dovi
    from app.config import Settings
    st = Settings()
    st.transcode.dovi.vulkan_device = "0"
    pre, chain = dovi.dv_apply_chain(st)
    assert d.pre(src) == pre and d.CHAIN == chain            # the engine's own read, exactly
    assert d.vf(src, "select='not(mod(n,3))'") == ["-vf", f"select='not(mod(n,3))',{chain}"]
    assert d.pre(other) == [] and d.vf(other) == [] and d.vf(other, "x") == ["-vf", "x"]
    assert d.stream_tags(src, {"width": 8, "color_range": "pc"})["color_transfer"] == "smpte2084"
    assert d.stream_tags(other, {"color_range": "pc"}) == {"color_range": "pc"}


def test_on_gives_the_denoised_video_the_sources_timestamps(settings, service, holey_source):
    """The service writes constant-rate frames; the base must carry the source's own timestamps, hole included,
    or the engine's timeline slots and the mux's sync go wrong after it."""
    s = service()
    tmp, stages, prog = [], [], []
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, tmp,
                             stages.append, lambda p, _st=None: prog.append(p))
    assert ctx is not None and out != holey_source and out.exists()
    assert stages == ["grain_analyse", "denoising"]
    assert 50.0 in prog                                      # the service's progress reached the job
    assert [k["kind"] for k in s.calls] == ["analyse", "denoise"]
    assert ctx.strength == 0.5                               # the profile's grain_strength, kept for finish()
    assert timestamps(out) == pytest.approx(timestamps(holey_source), abs=1.0)
    assert rate(holey_source) == "24/1" and rate(out) == "24/1"   # not mkvmerge's 1000/42 from the timestamps file
    assert tracks(out) == ["video"]                          # audio and the rest still come from the source (info.path)
    assert out in tmp                                        # removed with the job's other intermediates
    assert sorted(p.name for p in settings.dirs.work.iterdir()) == [out.name]


def test_a_frame_lost_in_denoising_degrades_and_leaves_nothing(settings, service, holey_source):
    service(drop_frame=True)
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [])
    assert out == holey_source and ctx is None
    assert list(settings.dirs.work.iterdir()) == []


@pytest.fixture()
def av1_output(tmp_path, holey_source):
    """An engine output: AV1 video on the source's timestamps, its audio, and a subtitle track."""
    v = tmp_path / "v.mkv"
    run("ffmpeg", "-v", "error", "-y", "-i", holey_source, "-map", "0:v:0", "-c:v", "libsvtav1", "-preset", "12",
        "-fps_mode", "passthrough", v)
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:01,000\nhello\n")
    vt = tmp_path / "vtags.xml"                       # what the engine's mux puts on its video track
    vt.write_text("<Tags><Tag><Targets/><Simple><Name>ENCODER</Name><String>SVT-AV1 v4.2.0</String></Simple>"
                  "<Simple><Name>ENCODER_SETTINGS</Name><String>preset=4 / crf=24-31</String></Simple></Tag></Tags>")
    out = tmp_path / "out.av1.mkv"
    run("mkvmerge", "-q", "-o", out, "--tags", f"0:{vt}", v, "-D", holey_source, "--language", "0:eng", srt)
    return out


def video_tags(path: Path) -> dict:
    import xml.etree.ElementTree as ET
    uid = next(str(t["properties"]["uid"]) for t in json.loads(subprocess.run(
        ["mkvmerge", "-J", str(path)], capture_output=True, text=True).stdout)["tracks"] if t["type"] == "video")
    x = Path(tempfile.mkdtemp()) / "tags.xml"
    run("mkvextract", path, "tags", x)
    return {s.findtext("Name"): s.findtext("String") for tag in ET.parse(x).getroot().findall("Tag")
            if uid in [u.text for u in tag.iter("TrackUID")] for s in tag.findall("Simple")}


def test_finish_puts_the_grain_stream_back_on_the_outputs_timestamps(settings, service, holey_source, av1_output):
    s = service()
    before, before_rate = timestamps(av1_output), rate(av1_output)
    ctx = grain.GrainContext(grain.GrainService(s.url, 60), holey_source, {})
    res = grain.finish(settings, ctx, av1_output, [24, 24], settings.dirs.work)
    assert res["flicker"]["auto"]["fine_swing"] == 0.033
    job = s.calls[-1]
    assert job["kind"] == "grain" and job["shots"] == [24, 24] and job["source"] == str(holey_source)
    assert job["strength"] == 0.5                                # the profile default: half the measured grain
    assert tracks(av1_output) == ["video", "audio", "subtitles"]
    assert timestamps(av1_output) == pytest.approx(before, abs=1.0)
    assert rate(av1_output) == before_rate == "24/1"
    vt = video_tags(av1_output)                      # the new video track keeps the engine's tags, statistics renewed
    assert vt["ENCODER"] == "SVT-AV1 v4.2.0" and vt["ENCODER_SETTINGS"] == "preset=4 / crf=24-31"
    assert vt.get("NUMBER_OF_FRAMES") == "48"
    assert list(settings.dirs.work.iterdir()) == []


def test_the_steps_output_goes_into_the_job_log(settings, service, holey_source, av1_output, tmp_path):
    """owner 2026-10-18: the denoise and grain synthesis logs were missing from the job's log. Each service line once
    (denoise is polled twice), after what the log already held, with the decisions between them."""
    s = service()
    log = tmp_path / "job_x.log"
    log.write_text("before\n")
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [],
                             log_path=log)
    assert ctx is not None and len(s.calls) == 2
    grain.finish(settings, ctx, av1_output, [24, 24], settings.dirs.work)
    text = log.read_text().splitlines()
    assert text[0] == "before"
    for kind in ("analyse", "denoise", "grain"):
        assert [t for t in text if t.startswith(f"[grain {kind}] {kind}: line")] == \
            [f"[grain {kind}] {kind}: line {n}" for n in range(3)]
        assert sum(t.startswith(f"[grain {kind}] done after ") for t in text) == 1
    assert any(t.startswith("grain_auto: src.mkv -> on (scripted)") for t in text)
    assert any(t.startswith("grain_auto: 48 frames denoised with") for t in text)
    assert any(t.startswith("grain_auto: film grain synthesis written into out.av1.mkv") for t in text)
    order = [next(i for i, t in enumerate(text) if t.startswith(p)) for p in
             ("[grain analyse] analyse: line 0", "grain_auto: src.mkv -> on", "[grain denoise] denoise: line 0",
              "grain_auto: 48 frames denoised", "[grain grain] grain: line 0", "grain_auto: film grain synthesis")]
    assert order == sorted(order)


def test_a_service_without_line_numbers_still_runs(settings, service, holey_source, tmp_path):
    service(lines=False)
    log = tmp_path / "job_x.log"
    out, ctx = grain.prepare(settings, _info(holey_source), _video(), False, holey_source, settings.dirs.work, [],
                             log_path=log)
    assert ctx is not None
    assert not any(": line " in t for t in log.read_text().splitlines())


def _server_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("grain_server", Path(__file__).parents[1] / "grain" / "server.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_server_numbers_a_jobs_lines(monkeypatch):
    srv = _server_module()
    monkeypatch.setattr(srv.Job, "LOG_KEEP", 3)
    job = srv.Job("grain", {})
    for n in range(5):
        job.add_log(f"l{n}")
    assert "lines" not in job.view()
    assert job.view()["log"] == ["l2", "l3", "l4"]
    v = job.view(0)                                  # two went by unread: the caller is told where its lines start
    assert (v["lines"], v["lines_from"], v["nlog"]) == (["l2", "l3", "l4"], 2, 5)
    assert job.view(4)["lines"] == ["l4"] and job.view(5)["lines"] == []
    srv.JOBS[job.id] = job
    httpd = srv.ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        import urllib.request
        base = f"http://127.0.0.1:{httpd.server_address[1]}/jobs/{job.id}"
        assert json.loads(urllib.request.urlopen(base + "?since=3").read())["lines"] == ["l3", "l4"]
        assert "lines" not in json.loads(urllib.request.urlopen(base).read())
    finally:
        httpd.shutdown()


def _scheduler(monkeypatch):
    """The server's scheduler with every kind's step replaced by one that runs until released."""
    srv = _server_module()
    started, release = {}, {}

    def step(job):
        started[job.id].set()
        assert release[job.id].wait(5)
        return {}
    for k in list(srv.KINDS):
        monkeypatch.setitem(srv.KINDS, k, step)
    threading.Thread(target=srv.worker, daemon=True).start()

    def submit(kind, **params):
        job = srv.Job(kind, params)
        started[job.id], release[job.id] = threading.Event(), threading.Event()
        srv.JOBS[job.id] = job
        with srv.LOCK:
            srv.QUEUE.append(job)
            srv.LOCK.notify()
        return job
    return srv, submit, started, release


def test_the_server_runs_a_denoise_and_a_grain_side_by_side_only_when_both_ask(monkeypatch):
    srv, submit, started, release = _scheduler(monkeypatch)
    dn = submit("denoise", pair=True)
    assert started[dn.id].wait(5)
    an = submit("analyse", pair=True)                    # never paired: it waits for the card to itself
    dn2 = submit("denoise", pair=True)                   # never two of a kind
    gr = submit("grain", pair=True)
    assert started[gr.id].wait(5)                        # beside the denoise, past the two that may not
    assert not started[an.id].is_set() and not started[dn2.id].is_set()
    assert "runs beside denoise job" in gr.tail(5)[-1]
    release[dn.id].set()
    assert started[dn2.id].wait(5)                       # the next denoise pairs with the grain step still running
    time.sleep(0.2)
    assert not started[an.id].is_set()                   # the analysis waits for the card to itself
    release[gr.id].set()
    time.sleep(0.2)
    assert not started[an.id].is_set()
    release[dn2.id].set()
    assert started[an.id].wait(5)
    release[an.id].set()


@pytest.mark.parametrize("first, second", [({"pair": True}, {}), ({}, {"pair": True}), ({"pair": "yes"}, {"pair": True})])
def test_the_server_pairs_only_two_jobs_that_both_asked(monkeypatch, first, second):
    srv, submit, started, release = _scheduler(monkeypatch)
    dn = submit("denoise", **first)
    assert started[dn.id].wait(5)
    gr = submit("grain", **second)
    time.sleep(0.3)
    assert not started[gr.id].is_set()
    release[dn.id].set()
    assert started[gr.id].wait(5)
    release[gr.id].set()


def test_a_job_cancelled_while_queued_never_starts(monkeypatch):
    srv, submit, started, release = _scheduler(monkeypatch)
    dn = submit("denoise")
    assert started[dn.id].wait(5)
    gr = submit("grain")
    gr.cancelled, gr.state = True, "cancelled"
    after = submit("analyse")
    release[dn.id].set()
    assert started[after.id].wait(5)
    assert not started[gr.id].is_set() and gr.state == "cancelled"
    release[after.id].set()


class _PairedGrainFails(FakeService):
    """A grain step that fails beside the denoise (the card's memory, say) and works on its own."""
    def _result(self, job):
        if job["kind"] == "grain" and job.get("pair"):
            return {"state": "failed", "error": "XPU out of memory", "log": ["oom"]}
        return super()._result(job)


def test_a_grain_step_that_fails_beside_the_denoise_runs_again_on_its_own(settings, holey_source, av1_output):
    s = _PairedGrainFails()
    try:
        settings.workers.grain_parallel = True
        ctx = grain.GrainContext(grain.GrainService(s.url, 60), holey_source, {})
        grain.finish(settings, ctx, av1_output, [24, 24], settings.dirs.work)
        assert [(c["kind"], c.get("pair")) for c in s.calls] == [("grain", True), ("grain", None)]
        settings.workers.grain_parallel = False                 # off: asked once, alone, and a failure is final
        s.calls.clear()
        s.fail = {"grain"}
        with pytest.raises(grain.GrainError, match="grain failed"):
            grain.finish(settings, ctx, av1_output, [24, 24], settings.dirs.work)
        assert [(c["kind"], c.get("pair")) for c in s.calls] == [("grain", None)]
    finally:
        s.close()


def test_finish_refuses_shots_that_do_not_cover_the_output(settings, service, holey_source, av1_output):
    s = service()
    ctx = grain.GrainContext(grain.GrainService(s.url, 60), holey_source, {})
    with pytest.raises(grain.GrainError, match="frames"):
        grain.finish(settings, ctx, av1_output, [24, 20], settings.dirs.work)
    assert tracks(av1_output) == ["video", "audio", "subtitles"]


def test_a_failed_grain_step_fails_the_job_and_drops_the_output(settings, monkeypatch, tmp_path, holey_source):
    """Denoised and left without its grain, the output is not one to keep."""
    from app import optimizer, transcoder
    from app.analyzer import MediaInfo
    from app.decisions import TranscodePlan
    from app.optimizer import MuxReport
    from app.transcoder import TranscodeError

    plan = TranscodePlan()
    plan.params = _video()
    out = tmp_path / "out.av1.mkv"
    base = settings.dirs.work / "base.mkv"

    def prepare(*a, **_kw):
        base.write_bytes(b"denoised")
        a[6].append(base)
        return base, grain.GrainContext(None, holey_source, {})

    def encode(_s, _i, _p, src, output, _tempdir, **_kw):
        assert Path(src) == base                         # the engine read the denoised intermediate
        Path(output).write_bytes(b"encoded")
        return MuxReport(shots=(48,))

    def finish(*_a, **_kw):
        raise grain.GrainError("grav1synth broke")
    monkeypatch.setattr(grain, "prepare", prepare)
    monkeypatch.setattr(grain, "finish", finish)
    monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
    with pytest.raises(TranscodeError, match="grain synthesis failed"):
        transcoder.run_full_transcode(settings, MediaInfo(path=holey_source), plan, holey_source, out)
    assert not out.exists()
    assert not base.exists()


def test_svt_film_grain_is_taken_out_of_every_place_a_profile_can_set_it():
    from app.config import VideoParams
    v = VideoParams(engine="optimizer", grain_auto=True, film_grain=10, film_grain_denoise=True,
                    additional_video_params="--sharpness 1 --film-grain 8 film-grain-denoise=1 --fgs-table /t/a.tbl "
                                            "enable-overlays=1:film-grain=5:tune=0 --film-grain=4 --enable-qm 1")
    out = grain.without_film_grain(v)
    assert out.film_grain == 0 and not out.film_grain_denoise
    assert out.additional_video_params == "--sharpness 1 enable-overlays=1:tune=0 --enable-qm 1"
    assert out.grain_auto and v.film_grain == 10                 # a copy: the profile itself is untouched
    clean = VideoParams(engine="optimizer", grain_auto=True, additional_video_params="--sharpness 1")
    assert grain.without_film_grain(clean) is clean


def test_grain_auto_jobs_encode_without_svt_film_grain(settings, monkeypatch, tmp_path, holey_source):
    """Both engines read plan.params: with grain_auto on, it reaches them with SVT's film grain off, also when the
    service says off for the source."""
    from app import optimizer, transcoder
    from app.analyzer import MediaInfo
    from app.decisions import TranscodePlan
    from app.optimizer import MuxReport

    plan = TranscodePlan()
    plan.params = _video().model_copy(update={"film_grain": 8, "additional_video_params": "--film-grain 8 --tune 0"})
    seen = {}
    monkeypatch.setattr(grain, "prepare", lambda *a, **_k: (a[4], None))

    def encode(_s, _i, p, _src, output, _tempdir, **_kw):
        seen["params"] = p.params
        Path(output).write_bytes(b"encoded")
        return MuxReport(shots=(48,))
    monkeypatch.setattr(optimizer, "run_shot_transcode", encode)
    try:
        transcoder.run_full_transcode(settings, MediaInfo(path=holey_source), plan, holey_source, tmp_path / "o.mkv")
    except Exception:                    # the stand-in output is not a real file; only what the engine got matters
        pass
    assert seen["params"].film_grain == 0
    assert seen["params"].additional_video_params == "--tune 0"


@pytest.fixture()
def hdr10_source(tmp_path):
    """An HDR10 HEVC source: its mastering display and MaxCLL in SEI, as WEB-DL and remux sources carry them."""
    src = tmp_path / "hdr.mkv"
    run("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24", "-frames:v", "24",
        "-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-x265-params",
        "log-level=error:hdr10=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:max-cll=1000,400:"
        "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)", src)
    return src


def test_the_denoised_base_carries_the_sources_hdr10_metadata(settings, service, hdr10_source):
    """The base is encoded from raw frames, so it has no HDR10 metadata of its own; the engine's encode takes it from
    its input, and without it the output's AV1 stream had none (only its container did)."""
    if not shutil.which("mkvpropedit"):
        pytest.skip("needs mkvpropedit")
    service()
    out, ctx = grain.prepare(settings, _info(hdr10_source), _video(), False, hdr10_source, settings.dirs.work, [])
    assert ctx is not None
    p = next(t for t in json.loads(subprocess.run(["mkvmerge", "-J", str(out)], capture_output=True,
                                                  text=True).stdout)["tracks"] if t["type"] == "video")["properties"]
    assert p["max_content_light"] == 1000 and p["max_frame_light"] == 400
    assert p["max_luminance"] == pytest.approx(1000) and p["min_luminance"] == pytest.approx(0.0001)
    assert p["chromaticity_coordinates"].startswith("0.68")              # red x first, as mkvmerge lists them
    sd = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream_side_data=side_data_type", "-of", "csv=p=0", str(out)], capture_output=True,
                        text=True).stdout
    assert "Mastering display metadata" in sd and "Content light level metadata" in sd


class _Scripted(grain.GrainService):
    """The client's waiting logic against scripted answers: "down" = no answer at all, a dict = the job's state."""
    def __init__(self, script, **kw):
        super().__init__("http://grain.invalid", 3600, **kw)
        self.script, self.calls = list(script), []

    def _call(self, method, path, body=None, timeout=30):
        self.calls.append((method, path))
        if path == "/jobs":
            return {"id": "j1"}
        if method == "POST":
            return {}
        step = self.script.pop(0)
        if step == "down":
            raise grain.GrainUnreachable("timed out")
        return step


def test_a_service_that_stops_answering_for_a_while_is_waited_for(monkeypatch):
    """2026-10-08: a neighbour's build starved the service of CPU and memory; one 30 s poll timeout failed a job
    four hours in. Silence now only ends the wait after unreachable_s, and the job is collected when it answers."""
    monkeypatch.setattr(grain.time, "sleep", lambda s: None)
    svc = _Scripted(["down", "down", {"state": "running", "progress": 0.5}, "down", {"state": "done", "result": {"ok": 1}}])
    seen = []
    assert svc.run("grain", {}, seen.append, poll=0) == {"ok": 1}
    assert seen == [0.5, 0.0] or seen[0] == 0.5
    assert ("POST", "/jobs/j1/cancel") not in svc.calls


def test_a_job_given_up_or_cancelled_is_cancelled_in_the_service_too(monkeypatch):
    """No step may keep running there that nobody will collect: that one held the GPU an hour and queued the
    retry's analysis behind it."""
    monkeypatch.setattr(grain.time, "sleep", lambda s: None)
    gone = _Scripted(["down", "down"], unreachable_s=-1)
    with pytest.raises(grain.GrainError, match="no answer"):
        gone.run("grain", {}, poll=0)
    assert gone.calls[-1] == ("POST", "/jobs/j1/cancel")

    stop = _Scripted([{"state": "running"}] * 3)
    with pytest.raises(grain.GrainError, match="cancelled"):
        stop.run("grain", {}, cancel_flag=lambda: len(stop.calls) > 2, poll=0)
    assert stop.calls[-1] == ("POST", "/jobs/j1/cancel")

    failed = _Scripted([{"state": "failed", "error": "boom", "log": []}])
    with pytest.raises(grain.GrainError, match="boom"):
        failed.run("grain", {}, poll=0)
    assert ("POST", "/jobs/j1/cancel") not in failed.calls             # it ended there: nothing to cancel


def test_the_profiles_grain_strength_reaches_the_grain_step(settings, service, holey_source, av1_output):
    """grain_strength is per profile (default 0.5: 0.7 still read as too much grain on the first production
    episodes); prepare() keeps it and finish() sends it with the grain job."""
    from app.config import VideoParams
    assert VideoParams().grain_strength == 0.5
    assert VideoParams.model_validate({"grain_strength": "0.8"}).grain_strength == 0.8      # the page sends numbers;
    with pytest.raises(Exception):                                                          # out of range is refused
        VideoParams(grain_strength=3)
    s = service()
    _, ctx = grain.prepare(settings, _info(holey_source), _video().model_copy(update={"grain_strength": 0.8}), False,
                           holey_source, settings.dirs.work, [])
    assert ctx.strength == 0.8
    grain.finish(settings, ctx._replace(service=grain.GrainService(s.url, 60)), av1_output, [24, 24],
                 settings.dirs.work)
    assert s.calls[-1]["kind"] == "grain" and s.calls[-1]["strength"] == 0.8


class _Watch:
    def __init__(self, answers):
        self.answers = list(answers)

    def usable(self):
        ok = self.answers.pop(0) if self.answers else True
        return (ok, "" if ok else "kernel: reset started")

    def reset_since(self, t0):
        return None

    def resets_between(self, t0, t1, settle=3.0):
        return []                     # down, but no GT reset: the step is not run again for one


def test_a_step_waits_for_the_gpu_and_runs_again_when_it_goes_down(settings, service, holey_source, monkeypatch,
                                                                     tmp_path):
    from app import gpuwatch
    svc = service(on=True)
    sleeps = []
    monkeypatch.setattr(gpuwatch.time, "sleep", lambda s: sleeps.append(s))
    # before the step: down, down, up; then down while it runs; then up for good
    monkeypatch.setattr(gpuwatch, "_WATCH", _Watch([False, False, True, False]))
    monkeypatch.setattr(grain.GrainService, "GPU_DOWN_S", -1.0)
    out = tmp_path / "dn.mkv"
    r = grain.GrainService(svc.url, 60).run("denoise", {"source": str(holey_source), "out": str(out)}, poll=0.01)
    assert r["out"] == str(out)
    assert [c["kind"] for c in svc.calls] == ["denoise", "denoise"]   # the first cancelled when the GPU went down
    assert len(sleeps) == 2                                          # the two waits before it started
