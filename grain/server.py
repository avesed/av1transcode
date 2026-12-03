"""Grain-auto service for av1transcode: analysis, denoise and AV1 grain synthesis on the GPU, as jobs over HTTP.

av1transcode (profile switch grain_auto) asks it, in order, for:
  analyse  {"source"}                         -> {"class": grain|texture|clean, "on": bool, "why", "level", ...}
  denoise  {"source", "out", "model"?}        -> out: the denoised video alone (B580 AV1 at QP 0, constant frame rate;
                                                 the caller puts the source's timestamps back)
  grain    {"source", "video", "shots", "fps", "out", "work", "strength"?}
                                              -> out: VIDEO (an AV1 ivf) with a measured film grain table written in
Any of the three takes "dovi": {"vulkan_device": ...} for a Dolby Vision profile 5 source: every read of the source
then applies its RPU (dvsrc.py), and the result says "dovi": true - the caller's proof that it did.
A denoise or grain job may also say "pair": true (av1transcode's workers.grain_parallel): it then starts beside a
running job of the other of those two kinds that said so too - the next episode's denoise ahead beside the running
episode's grain synthesis, which otherwise waited ~25 min for it while the CPU sat idle. Never more than two at once,
never two of a kind; every other job runs alone, in the order sent (one that could pair may pass one that cannot).
API (JSON):
  GET  /health                       {"ok": true, "device", "busy": job id or null, "running": [job ids], "models": [...]}
  POST /jobs {"kind": ..., ...}      {"id"}
  GET  /jobs/<id>                    {"id", "kind", "state": queued|running|done|failed|cancelled, "progress": 0..1,
                                      "result", "error", "log": last lines}
  GET  /jobs/<id>?since=N            the same plus "lines": the job's output lines after its first N, "nlog": lines so
                                      far (the caller's next N) and "lines_from": the first one's number (above N
                                      when more than LOG_KEEP went by between two calls)
  POST /jobs/<id>/cancel
One job runs at a time (one GPU), but for the pair above; each runs its work in a subprocess, which a cancel
terminates. Paths must lie under
GRAIN_ROOTS (default /media) and are the caller's own: this container mounts the same volumes under the same names.
  python3 server.py   (grain service image; GRAIN_PORT 8790, GRAIN_WEIGHTS /weights, RENDER_NODE /dev/dri/renderD128)
GRAIN_FAST (default 1): a model with a mixed-precision middle in the weights (MIXED) denoises with it and with flows
480 px wide - B580 4K 11.0 -> 17.2 fps; the network scores as the fp16 one on the validation windows, and the owner saw
no difference in the blind test-12 (2026-10-15). 0: the fp16 network and flows 960 wide, as before.
"""
import collections, itertools, json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("GRAIN_PORT", "8790"))
WEIGHTS = os.environ.get("GRAIN_WEIGHTS", "/weights")
ROOTS = [os.path.realpath(r) for r in os.environ.get("GRAIN_ROOTS", "/media").split(":") if r]
MODELS = {"v3g": "v3g.pt", "v3s2": "v3s2.pt"}         # v3g: the blind-tested one (test-08/09); v3s2: half width, ~1.6x faster
MIXED = {"v3g": "v3g_mid_u8.pt2"}                     # int8 middles (quantize_int8.py ... mid) for dn_v3 INT8_MID
FAST = os.environ.get("GRAIN_FAST", "1") != "0"
DEFAULT_MODEL = os.environ.get("GRAIN_MODEL", "v3g")
DEV = os.environ.get("DEV", "xpu")
JOBS = {}
QUEUE = collections.deque()
RUNNING = []                                          # the jobs running now: one, or a denoise and a grain as a pair
LOCK = threading.Condition()
PAIRS = ("denoise", "grain")


def allowed(path, must_exist=False):
    real = os.path.realpath(path)
    if not os.path.isabs(path) or not any(real == r or real.startswith(r + os.sep) for r in ROOTS):
        raise ValueError(f"{path} is not under {ROOTS}")
    if must_exist and not os.path.exists(real):
        raise ValueError(f"{path} does not exist")
    return real


class Job:
    LOG_KEEP = 5000          # lines kept for ?since= (a 4K episode's denoise writes ~300, its grain step ~200)

    def __init__(self, kind, params):
        self.id, self.kind, self.params = uuid.uuid4().hex[:12], kind, params
        self.state, self.progress, self.result, self.error = "queued", 0.0, None, None
        self.log = collections.deque(maxlen=self.LOG_KEEP)
        self.nlog, self.log_lock = 0, threading.Lock()   # nlog: lines ever logged, the numbering ?since= counts in
        self.proc, self.cancelled, self.t0 = None, False, time.time()
        self.pair = kind in PAIRS and params.get("pair") is True

    def add_log(self, line):
        with self.log_lock:
            self.log.append(line[-300:])
            self.nlog += 1

    def tail(self, n):
        with self.log_lock:
            return list(itertools.islice(self.log, max(0, len(self.log) - n), None))

    def view(self, since=None):
        v = {"id": self.id, "kind": self.kind, "state": self.state, "progress": round(self.progress, 4),
             "result": self.result, "error": self.error, "log": self.tail(40), "seconds": round(time.time() - self.t0, 1)}
        if since is not None:
            # the job's caller (av1transcode) copies these into the job's own log
            with self.log_lock:
                first = self.nlog - len(self.log)
                start = max(since, first)
                v.update(lines=list(itertools.islice(self.log, start - first, None)), lines_from=start, nlog=self.nlog)
        return v


def run_proc(job, cmd, env=None, on_line=None):
    """run one step of a job; every output line goes to the job log (and on_line); a cancel terminates it."""
    if job.cancelled:                                     # cancelled between being taken and its step starting
        raise RuntimeError("cancelled")
    job.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                start_new_session=True)
    for line in job.proc.stdout:
        line = line.rstrip()
        if not line or re.search(r"Warning|warn\(|USDT|non-writable|from_numpy|nbits|stepping|^[EW]\d{4} ", line):
            continue
        if not line.startswith(("PROGRESS ", "RESULT ")):    # RESULT: the step's whole result, returned as such
            job.add_log(line)
        if on_line:
            on_line(line)
    rc = job.proc.wait()
    job.proc = None
    if job.cancelled:
        raise RuntimeError("cancelled")
    if rc:
        raise RuntimeError(f"{os.path.basename(cmd[1])} exited {rc}: " + " | ".join(job.tail(4)))


def py_env(**extra):
    env = dict(os.environ, GRAIN_WEIGHTS=WEIGHTS, DEV=DEV,
               PYTHONPATH=":".join(x for x in (HERE, os.environ.get("PYTHONPATH", "")) if x), **extra)
    return env


def dovi_env(job, src):
    """the step's environment for a Dolby Vision P5 source (dvsrc.py), {} for any other"""
    dv = job.params.get("dovi")
    if not isinstance(dv, dict):
        return {}
    return {"GRAIN_DOVI_SRC": src, "GRAIN_DOVI_VK": str(dv.get("vulkan_device") or "")}


def with_dovi(result, env):
    if env:
        result["dovi"] = True
    return result


def probe_frames(path):
    """frame count for progress: the stream's own count when the container has one, else duration x rate."""
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=nb_frames,r_frame_rate,width:format=duration", "-of", "json", path],
                                  capture_output=True, text=True).stdout)
    v = s["streams"][0]
    if str(v.get("nb_frames", "")).isdigit():
        return int(v["nb_frames"]), v["width"]
    num, _, den = v["r_frame_rate"].partition("/")
    return int(float(s["format"]["duration"]) * float(num) / float(den or 1)), v["width"]


def do_analyse(job):
    src = allowed(job.params["source"], True)
    dv = dovi_env(job, src)
    with tempfile.NamedTemporaryFile(suffix=".json") as tf:
        run_proc(job, [sys.executable, f"{HERE}/analyse.py", src, "--json", tf.name], py_env(**dv))
        return with_dovi(json.load(open(tf.name)), dv)


def fast_net(model):
    """-> the model's mixed-precision middle (.pt2 path) when GRAIN_FAST is on and the weights have one, else None"""
    p = f"{WEIGHTS}/{MIXED[model]}" if FAST and model in MIXED else None
    return p if p and os.path.exists(p) else None


def do_denoise(job):
    src = allowed(job.params["source"], True)
    out = allowed(job.params["out"])
    model = job.params.get("model") or DEFAULT_MODEL
    if model not in MODELS:
        raise ValueError(f"model {model}: not one of {list(MODELS)}")
    total, width = probe_frames(src)
    tmp = tempfile.mkdtemp(prefix=".grain_dn_", dir=os.path.dirname(out))
    mixed = fast_net(model)
    dv = dovi_env(job, src)
    env = py_env(COMPILE="1", COMPILE_SP="1", FUSED="1", FLOWMW="480" if mixed else "960", FASTASM="1",
                 TILES="2" if width > 1920 else "1", **({"INT8_MID": mixed} if mixed else {}),
                 LIMIT="1.3", LIMWIN="25", LOSSLESS="av1hw", PROGRESS_EVERY="50",
                 SPYNET=f"{WEIGHTS}/spynet.pt", RENDER_NODE=os.environ.get("RENDER_NODE", "/dev/dri/renderD128"), **dv)

    def on_line(line):
        if line.startswith("PROGRESS "):
            job.progress = min(0.999, int(line.split()[1]) / max(total, 1))
    try:
        run_proc(job, [sys.executable, f"{HERE}/dn_v3.py", src, tmp, f"{WEIGHTS}/{MODELS[model]}", "1"], env, on_line)
        os.replace(f"{tmp}/v3_1.mkv", out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return with_dovi({"out": out, "model": model, "frames": total}, dv)


def do_grain(job):
    p = job.params
    src, video = allowed(p["source"], True), allowed(p["video"], True)
    out, work = allowed(p["out"]), allowed(p["work"])
    os.makedirs(work, exist_ok=True)
    shots = [int(n) for n in p["shots"]]
    sj = f"{work}/shots.json"
    json.dump({"shots": [{"frames": n} for n in shots]}, open(sj, "w"))
    marks = {"target:": 0.05, "applied:": 0.55, "done": 1.0}
    total = max(1, sum(shots))
    result = {}

    def on_line(line):
        for k, v in marks.items():
            if k in line:
                job.progress = max(job.progress, v)
        # the passes' "target: N frames, F fps" / "applied: N frames, ..." lines move it along within each pass (the
        # owner took a pass that sat at 55% for 25 minutes for a stuck job, 2026-10-18)
        m = re.search(r"\b(target|applied): (\d+) frames,", line)
        if m:
            lo, span = (0.05, 0.5) if m.group(1) == "target" else (0.55, 0.44)
            job.progress = max(job.progress, min(lo + span * int(m.group(2)) / total, lo + span))
        if line.startswith("RESULT "):
            result.update(json.loads(line[7:]))
    dv = dovi_env(job, src)
    run_proc(job, [sys.executable, f"{HERE}/grain_apply.py", src, video, sj, p["fps"], out, work, str(p.get("chroma", 1.0)),
                   str(float(p.get("strength", 1.0)))],
             py_env(RENDER_NODE=os.environ.get("RENDER_NODE", "/dev/dri/renderD128"), **dv), on_line)
    return with_dovi(result, dv)


KINDS = {"analyse": do_analyse, "denoise": do_denoise, "grain": do_grain}


def startable(job, running):
    """Whether job may start beside the jobs running now: alone always; beside one other only as a pair."""
    if not running:
        return True
    if len(running) > 1 or not job.pair:
        return False
    return running[0].pair and running[0].kind != job.kind


def take_next():
    """Under LOCK: the first queued job that may start now (dropping cancelled ones), moved to RUNNING; or None."""
    for job in list(QUEUE):
        if job.cancelled:
            QUEUE.remove(job)
        elif startable(job, RUNNING):
            QUEUE.remove(job)
            if RUNNING:
                other = RUNNING[0]
                job.add_log(f"runs beside {other.kind} job {other.id} (pair)")
                print(f"{job.kind} job {job.id} starts beside {other.kind} job {other.id}", flush=True)
            RUNNING.append(job)
            job.state = "running"
            return job
    return None


def run_job(job):
    try:
        job.result = KINDS[job.kind](job)
        job.progress, job.state = 1.0, "done"
    except Exception as e:                               # noqa: BLE001 - reported to the caller
        job.state = "cancelled" if job.cancelled else "failed"
        job.error = f"{type(e).__name__}: {e}"
    finally:
        with LOCK:
            RUNNING.remove(job)
            LOCK.notify_all()


def worker():
    """Starts each job when it may (take_next), on a thread of its own."""
    while True:
        with LOCK:
            job = take_next()
            while job is None:
                LOCK.wait()
                job = take_next()
        threading.Thread(target=run_job, args=(job,), daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, fmt, *args):                    # quiet: the caller logs what matters
        pass

    def do_GET(self):
        if self.path == "/health":
            with LOCK:
                running = [j.id for j in RUNNING]
            return self._send(200, {"ok": True, "device": DEV, "busy": running[0] if running else None,
                                    "running": running, "models": list(MODELS),
                                    "default_model": DEFAULT_MODEL, "fast": [m for m in MODELS if fast_net(m)],
                                    "dovi": True})
        url = urlsplit(self.path)
        m = re.fullmatch(r"/jobs/([0-9a-f]+)", url.path)
        if m and m.group(1) in JOBS:
            since = parse_qs(url.query).get("since", [""])[0]
            return self._send(200, JOBS[m.group(1)].view(int(since) if since.isdigit() else None))
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"error": "bad JSON"})
        if self.path == "/jobs":
            kind = body.get("kind")
            if kind not in KINDS:
                return self._send(400, {"error": f"kind must be one of {list(KINDS)}"})
            try:                                          # paths checked now, so a bad request fails at once
                for k in ("source", "video"):
                    if k in body:
                        allowed(body[k], True)
                for k in ("out", "work"):
                    if k in body:
                        allowed(body[k])
                dv = body.get("dovi")
                if dv is not None and not (isinstance(dv, dict) and re.fullmatch(
                        r"[A-Za-z0-9:._-]*", str(dv.get("vulkan_device") or ""))):
                    raise ValueError("dovi must be {\"vulkan_device\": <ffmpeg vulkan device>}")
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            job = Job(kind, body)
            JOBS[job.id] = job
            with LOCK:
                QUEUE.append(job)
                LOCK.notify()
            for old in [j for j in JOBS.values() if j.state in ("done", "failed", "cancelled") and time.time() - j.t0 > 86400]:
                JOBS.pop(old.id, None)
            return self._send(200, {"id": job.id})
        m = re.fullmatch(r"/jobs/([0-9a-f]+)/cancel", self.path)
        if m and m.group(1) in JOBS:
            job = JOBS[m.group(1)]
            job.cancelled = True
            if job.proc is not None:
                try:
                    os.killpg(job.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            if job.state == "queued":
                job.state = "cancelled"
            with LOCK:
                LOCK.notify_all()                         # a cancelled queued job may have held others back
            return self._send(200, job.view())
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    print(f"grain service on :{PORT}, device {DEV}, roots {ROOTS}, default model {DEFAULT_MODEL}", flush=True)
    ThreadingHTTPServer(("", PORT), Handler).serve_forever()
