"""A separate process that watches the GPU, so that what the GPU's driver does to a caller never stops a job.

2026-10-16, Dark S02E08: the B580's GT0 reset at 03:30 during S02E07's probes. At 05:07 the optimizer's VRAM budget
read /proc/*/fdinfo, as it did before every GPU operation. In the kernel that read went xe_drm_client_fdinfo ->
show_meminfo -> ttm_bo_release -> dma_resv_copy_fences and spun there. That was an RCU stall, which hung 21 zero-copy
ffmpegs behind it. At 05:13 the kernel killed the thread ("exited with irqs disabled"). Python never learnt of it: the
probe scheduler waited for that shot's result, and the job sat at "probing 99.9%" for ten hours with no process
running.

So everything that touches the driver's state from this app goes through a child process:
  - the VRAM reading (fdinfo), once a second;
  - the kernel log (the host's, mounted read-only), for this card's errors;
  - a small real test every few minutes: a 3-frame av1_vaapi encode and one SYCL score of the preflight pair, each
    with a hard timeout.
The child writes a status file each second. The app only reads that file, and a regular file read cannot hang in
the GPU driver. A child that stops writing - stuck in the kernel, as the fdinfo reader was - means the GPU is not
usable; so do recent kernel errors on this card and a failed or hung test. Then every GPU entry point takes its CPU
path (gpu_usable()). grain_auto jobs wait in GrainService.run until the GPU is usable again: owner 2026-10-16, "等
GPU 恢复".

Usable again needs a test that STARTED after the last error and passed. After a wedge that means after the rebind.
A child stuck in the kernel is abandoned, and a new one is started at most once every RESTART_EVERY_S.

GT resets (owner 2026-12-05). A reset on this card leaves the work that was on it hanging: SYCL scorers that started
before it never finish, and each one used to wait out its SYCL timeout (90-360 s) before the shot was scored again.
So the child also publishes when each reset happened (`resets`, wall times taken from the kernel line itself), and
the app kills the probe-phase commands on the card that started before one and runs them again at once (see
reset_since and ShotEncoder._run). Killing a process that hangs on the card makes the driver reset its engine:
"Engine reset ... Fault response: Unsuccessful -ENOENT", a second or so later. That is our kill, not a new fault, so
the app notes every kill of a card process in a file beside the status file (note_kill_start/note_kill_done) and the
child does not count those lines while a kill is under way or just over (own_kill).
  python3 -m app.gpuwatch --out FILE --node /dev/dri/renderD129 [--kernlog F] [--ffmpeg F --model CFG --sycl N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from loguru import logger

STATUS_FILE = os.path.join(tempfile.gettempdir(), "av1t-gpuwatch.json")
# the status file is written every LOOP_S; older than STALE_S and the child is taken to be stuck
LOOP_S = 1.0
STALE_S = 15.0
# a test that has not finished after this long is a failed test - the 10-16 hang was a read that never returned
TEST_HUNG_S = 180.0
# kernel errors on this card keep the GPU out of use for a cool-off, and until a test that started after the last of
# them passes. The cool-off backs off (owner 2026-12-02: "失败后1s再试然后10s这样指数退避到10分钟"): an incident on a
# card that has been quiet for QUIET_S waits BACKOFF_S[0]; every further incident inside QUIET_S of the last trouble,
# and every failed test, moves one step up, to 10 minutes at most. It used to be a flat 10 minutes: on 12-02 the GT
# resets that cost four probe phases 10-14 minutes of the card each were over in 12 ms ("reset done").
# Error lines closer together than BURST_S are one incident - one reset logs a burst over ~30 s ("Timedout job" lines,
# then "exec queue reset detected") - and only move the cool-off's start, not its length.
BACKOFF_S = (1.0, 10.0, 100.0, 600.0)
COOLOFF_S = BACKOFF_S[-1]
BURST_S = 60.0
QUIET_S = 1800.0
RESTART_EVERY_S = 600.0
# how long usable() waits for a fresh watcher's first verdict
SETTLE_S = 90.0

# kernel log lines that say this card is in trouble. "xe 0000:c6:00.0: [drm] ..." lines carry the PCI address; an
# RCU stall report does not, and on this box the only ones (10-16) came from the xe driver - a stall anywhere is
# reason enough to keep off the GPU for a while. Hung-task reports are left out: an NFS stall on the NAS makes them
# too, and would take the GPU away for nothing.
_WEDGED = re.compile(r"wedged", re.I)
_CARD_ERRORS = re.compile(r"Timedout job|job timed out|reset started|exec queue reset detected|CAT error|"
                          r"Fault response|G2H|-ETIME|\bBUG\b|Oops", re.I)
_BOX_ERRORS = re.compile(r"rcu_preempt detected (expedited )?stalls")
# lines that say the card is going through a GT reset (owner 2026-12-05). The bind job of 12-05 13:33:22 logged, in
# 12 ms: "Check job timeout: ..., not started", "Timedout job: ... in no process", "reset queued", "reset started",
# "reset done", then "Timedout job ... in ffmpeg-real [pid]" for the processes caught in it, and later "exec queue
# reset detected" as those touched their dead queues. "reset started" is a reset each time; the others start one
# only when no reset was seen shortly before them, so the lines that trail a reset do not move it later and take down
# work that started after it: BURST_S, and for "exec queue reset detected" TRAIL_S - in kern.log 11-25..12-05 all 64
# of those came 0.4-137 s (median 96 s) after a "reset started", none on its own.
_RESET_START = re.compile(r"reset started", re.I)
_RESET_SIGNS = re.compile(r"reset started|Timedout job|exec queue reset detected|\bnot started\b", re.I)
_RESET_TRAIL = re.compile(r"exec queue reset detected", re.I)
TRAIL_S = 300.0
# what killing a process that hangs on the card makes the driver log, within ~25 ms of each other: "Engine reset:
# engine_class=bcs, logical_mask: 0x1, guc_id=N, state=0x289", an empty "GT0:" line and "Fault response:
# Unsuccessful -ENOENT" (12-05 13:37:00, 13:38:33, 13:39:14 - each right after the app killed a hung scorer)
_OWN_KILL_ECHO = re.compile(r"Fault response: Unsuccessful -ENOENT|Engine reset: engine_class", re.I)
# rsyslog's high-precision timestamp, which kern.log on the production host carries
_LINE_TIME = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)(Z|[+-]\d\d:?\d\d)?")
# one of our kills: from when it starts until it is over plus this, the echo lines above are ours. An end that never
# came (the app died mid-kill) is taken as KILL_OPEN_S after the start.
KILL_MARGIN_S = 3.0
KILL_OPEN_S = 30.0
KILLS_KEEP_S = 120.0
# resets are kept this long, in the status file and in a file of their own beside it that a new child starts from: a
# denoise runs ~105 min, and the grain service asks afterwards whether one fell inside it (resets_between)
RESETS_KEEP_S = 86400.0


def render_pdev(node: str) -> Optional[str]:
    """The PCI address behind a render node, e.g. "0000:c6:00.0".

    fdinfo tags every DRM client with the device it belongs to, and this box has four render nodes (two 3090s, the
    B580, and the iGPU); without the address a memory reading would sum clients of cards this job never touches.
    """
    name = os.path.basename(node)
    try:
        return os.path.basename(os.path.realpath(f"/sys/class/drm/{name}/device"))
    except OSError:
        return None


def drm_vram_used_mb(pdev: Optional[str], root: str = "/proc") -> Optional[float]:
    """VRAM this process tree holds on `pdev`, in MB, or None if unreadable.

    The interface nvtop reads: every open DRM file exposes drm-total-vram0 in /proc/<pid>/fdinfo/<fd>, and a client
    that dup()s or forks its fd shows the same allocation under several fds, so the sum has to be deduplicated by
    drm-client-id or it counts the same bytes many times over.

    It sees only what this PID namespace can see. Inside the container that is our own ffmpegs - Plex's share of
    the card is invisible here, which is why the budget has to leave room for it rather than measure it.

    Run it in the watcher process only: reading a DRM fdinfo goes into the driver (see the module docstring).
    """
    total, seen = 0.0, set()
    try:
        pids = [d for d in os.listdir(root) if d.isdigit()]
    except OSError:
        return None
    found = False
    for pid in pids:
        d = f"{root}/{pid}/fdinfo"
        try:
            fds = os.listdir(d)
        except OSError:
            continue                      # the process exited, or is not ours
        for fd in fds:
            try:
                with open(f"{d}/{fd}") as fh:
                    text = fh.read(4096)
            except OSError:
                continue
            if "drm-client-id" not in text:
                continue
            found = True
            cid = dev = None
            vram = 0.0
            for line in text.splitlines():
                k, _, v = line.partition(":")
                v = v.strip()
                if k == "drm-client-id":
                    cid = v
                elif k == "drm-pdev":
                    dev = v
                elif k.startswith("drm-total-vram"):
                    vram += kib_to_mb(v)
            if cid is None or cid in seen:
                continue
            if pdev and dev and dev != pdev:
                continue
            seen.add(cid)
            total += vram
    return total if found or total == 0.0 else None


def kib_to_mb(v: str) -> float:
    """One fdinfo size field ("1234 KiB", "12 MiB", bare bytes) in MB."""
    parts = v.split()
    if not parts:
        return 0.0
    try:
        n = float(parts[0])
    except ValueError:
        return 0.0
    unit = (parts[1] if len(parts) > 1 else "KiB").lower()
    scale = {"b": 1 / 1048576.0, "kib": 1 / 1024.0, "mib": 1.0, "gib": 1024.0}.get(unit, 1 / 1024.0)
    return n * scale


def classify(line: str, pdev: Optional[str]) -> Optional[str]:
    """A kernel log line -> "wedged", "error" or None (nothing to do with this card)."""
    if pdev and pdev in line and "xe" in line:
        if _WEDGED.search(line):
            return "wedged"
        if _CARD_ERRORS.search(line):
            return "error"
        return None
    if _BOX_ERRORS.search(line):
        return "error"
    return None


def line_time(line: str, now: float) -> float:
    """When the kernel logged `line`: its own timestamp when it has one (never later than now), else now - the
    child reads the log once a second, and a reset's time decides which commands it hit."""
    m = _LINE_TIME.match(line)
    if not m:
        return now
    stamp, zone = m.group(1), m.group(2) or ""
    if zone == "Z":
        zone = "+00:00"
    elif zone and ":" not in zone:
        zone = f"{zone[:3]}:{zone[3:]}"
    try:
        t = datetime.fromisoformat(stamp + zone).timestamp()
    except ValueError:
        return now
    return min(t, now)


def own_kill(t: float, kills: List[List[Optional[float]]], now: float) -> bool:
    """Whether a line logged at t falls in one of the app's kills of a card process: [start, end + KILL_MARGIN_S],
    an open kill running to now (at most KILL_OPEN_S past its start)."""
    for k in kills:
        try:
            start = float(k[0])
            end = float(k[1]) if len(k) > 1 and k[1] is not None else min(now, start + KILL_OPEN_S)
        except (TypeError, ValueError, IndexError):
            continue
        if start - 0.5 <= t <= end + KILL_MARGIN_S:
            return True
    return False


class Resets:
    """When the card went through a GT reset, from the kernel lines (pure, for the tests)."""

    def __init__(self, times: Optional[List[float]] = None, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        self.times: List[float] = sorted(float(t) for t in (times or []) if now - float(t) <= RESETS_KEEP_S)

    def line(self, line: str, pdev: Optional[str], t: float) -> bool:
        """Note a reset if `line` says one started at t; True when it did."""
        if not (pdev and pdev in line and "xe" in line and _RESET_SIGNS.search(line)):
            return False
        if not _RESET_START.search(line) and self.times:
            trail = TRAIL_S if _RESET_TRAIL.search(line) else BURST_S
            if t - self.times[-1] <= trail:
                return False              # a line trailing a reset already noted
        self.times.append(t)
        self.times = [x for x in self.times if t - x <= RESETS_KEEP_S]
        return True


def read_resets(path: str) -> List[float]:
    try:
        with open(path) as fh:
            got = json.load(fh).get("resets", [])
        return [float(t) for t in got]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def read_kills(path: str) -> List[List[Optional[float]]]:
    try:
        with open(path) as fh:
            kills = json.load(fh).get("kills", [])
    except (OSError, ValueError, AttributeError):
        return []
    return kills if isinstance(kills, list) else []


def kernel_line(h: "Health", resets: Resets, line: str, pdev: Optional[str], now: float,
                kills: List[List[Optional[float]]]) -> Optional[str]:
    """One kernel log line through the watcher: "reset", "own-kill", the kind Health got, or None."""
    t = line_time(line, now)
    reset = resets.line(line, pdev, t)
    kind = classify(line, pdev)
    if kind == "error" and _OWN_KILL_ECHO.search(line) and own_kill(t, kills, now):
        return "own-kill"
    if kind:
        h.kernel(kind, line, now)
        return "reset" if reset else kind
    return "reset" if reset else None


class KernelLog:
    """Follows the host's kern.log from where it was when the watcher started: rotation (a new file under the same
    name, or the file shrinking) is followed by reopening; a missing file is retried quietly."""

    def __init__(self, path: Optional[str]):
        self.path, self._fh, self._ino, self._buf = path, None, None, ""
        self._open(at_end=True)

    def _open(self, at_end: bool) -> None:
        if not self.path:
            return
        try:
            fh = open(self.path, "r", errors="replace")
            st = os.fstat(fh.fileno())
        except OSError:
            self._fh = None
            return
        if at_end:
            fh.seek(0, os.SEEK_END)
        self._fh, self._ino, self._buf = fh, st.st_ino, ""

    def lines(self) -> List[str]:
        if not self.path:
            return []
        if self._fh is None:
            self._open(at_end=False)
            if self._fh is None:
                return []
        out: List[str] = []
        try:
            chunk = self._fh.read(1 << 20)
            if chunk:
                self._buf += chunk
                *done, self._buf = self._buf.split("\n")
                out.extend(done)
            st = os.stat(self.path)
            if st.st_ino != self._ino or st.st_size < self._fh.tell():
                self._fh.close()
                self._open(at_end=False)      # rotated: the new file from its start
        except OSError:
            self._fh = None
        return out


class Health:
    """The state machine: ok / degraded / down, from kernel lines and test results (pure, for the tests)."""

    def __init__(self, now: float):
        self.started = now
        self.last_error_at: Optional[float] = None
        self.last_error = ""
        self.wedged_at: Optional[float] = None
        self.test_pass_started: Optional[float] = None    # start time of the latest passing test
        self.test_fail: Optional[Tuple[float, str]] = None
        self.test_running_since: Optional[float] = None
        self.level = 0                                    # index into BACKOFF_S
        self.trouble_at: Optional[float] = None           # the last error line or failed test

    def cooloff(self) -> float:
        return BACKOFF_S[self.level]

    def _trouble(self, now: float, step: bool) -> None:
        """Note trouble at now. step: it starts something new (an incident, a failed test) - one step up the backoff
        while the card has had trouble within QUIET_S, else back to the first step."""
        if step:
            calm = self.trouble_at is None or now - self.trouble_at >= QUIET_S
            self.level = 0 if calm else min(self.level + 1, len(BACKOFF_S) - 1)
        self.trouble_at = now

    def kernel(self, kind: str, line: str, now: float) -> None:
        new = self.last_error_at is None or now - self.last_error_at > BURST_S
        self._trouble(now, new)
        self.last_error_at, self.last_error = now, line.strip()[-200:]
        if kind == "wedged":
            self.wedged_at = now

    def test_started(self, now: float) -> None:
        self.test_running_since = now

    def test_done(self, started: float, ok: bool, why: str, now: float) -> None:
        self.test_running_since = None
        if ok:
            self.test_pass_started, self.test_fail = started, None
        else:
            self.test_fail = (now, why)
            self._trouble(now, True)

    def state(self, now: float) -> Tuple[str, str]:
        if self.test_running_since is not None and now - self.test_running_since > TEST_HUNG_S:
            return "down", f"the GPU test has not returned for {now - self.test_running_since:.0f}s"
        passed_after = (lambda t: t is not None and self.test_pass_started is not None
                        and self.test_pass_started > t)
        if self.wedged_at is not None and not passed_after(self.wedged_at):
            return "down", "kernel: the device is wedged (needs a rebind)"
        if self.test_fail is not None:
            return "down", f"GPU test failed: {self.test_fail[1]}"
        if self.last_error_at is not None:
            if now - self.last_error_at < self.cooloff() or not passed_after(self.last_error_at):
                return "degraded", f"kernel: {self.last_error}"
        if self.test_pass_started is None:
            return "starting", "no GPU test has passed yet"
        return "ok", ""

    def test_due(self, now: float, every: float) -> bool:
        if self.test_running_since is not None:
            return False
        if self.test_pass_started is None and self.test_fail is None:
            return True                                   # the first one, straight away
        last = max(self.test_pass_started or 0.0, self.test_fail[0] if self.test_fail else 0.0)
        if self.last_error_at is not None and (self.test_pass_started is None
                                               or self.test_pass_started <= self.last_error_at):
            # after an error: the first test once the cool-off is over, then one per (backed-off) cool-off while
            # they fail
            return now - max(last, self.last_error_at) >= self.cooloff()
        if self.test_fail is not None:
            return now - last >= self.cooloff()
        return now - last >= every


def _run(args: List[str], timeout: float) -> Tuple[bool, str]:
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"{os.path.basename(args[0])} timed out after {timeout:.0f}s"
    except OSError as e:
        return False, str(e)
    if p.returncode != 0:
        tail = (p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1]
        return False, tail[:200]
    return True, ""


def gpu_test(ffmpeg: str, node: str, model: Optional[str], sycl: int) -> Tuple[bool, str]:
    """A 3-frame av1_vaapi encode on the render node, then (scoring on the GPU) the SYCL preflight pair. Seconds."""
    ok, why = _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-init_hw_device", f"vaapi=va:{node}", "-filter_hw_device", "va",
                    "-f", "lavfi", "-i", "testsrc2=s=256x256:d=0.1:r=30",
                    "-vf", "format=nv12,hwupload", "-c:v", "av1_vaapi", "-f", "null", "-"], 60)
    if not ok:
        return False, f"VA-API encode: {why}"
    if model and sycl >= 0:
        from app.gpu import _score_cmd
        with tempfile.TemporaryDirectory() as d:
            log = f"{d}/s.json"
            ok, why = _run(_score_cmd(ffmpeg, model, sycl, log), 120)
            if not ok:
                return False, f"SYCL score: {why}"
            try:
                json.load(open(log))["pooled_metrics"]["vmaf"]["mean"]
            except (OSError, ValueError, KeyError):
                return False, "SYCL score: no result"
    return True, ""


def resets_path(out: str) -> str:
    """The reset history beside the status file `out` (see RESETS_KEEP_S)."""
    return f"{out}.resets"


def kills_path(out: str) -> str:
    """The file the app notes its kills of card processes in, beside the status file `out`."""
    return f"{out}.kills"


def _write(path: str, status: Dict[str, Any]) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(status, fh)
    os.replace(tmp, path)


def child_main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="app.gpuwatch")
    ap.add_argument("--out", default=STATUS_FILE)
    ap.add_argument("--node", required=True)
    ap.add_argument("--kernlog", default="")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--model", default="")
    ap.add_argument("--sycl", type=int, default=-1)
    ap.add_argument("--test-every", type=float, default=600.0)
    a = ap.parse_args(argv)
    pdev = render_pdev(a.node)
    parent = os.getppid()
    klog = KernelLog(a.kernlog or None)
    h = Health(time.time())
    resets_file = resets_path(a.out)
    resets = Resets(read_resets(resets_file))           # a replaced child goes on from the last one's
    kills_file = kills_path(a.out)
    own = {"lines": 0, "last": ""}
    lock = threading.Lock()
    seq = 0

    def test() -> None:
        started = time.time()
        ok, why = gpu_test(a.ffmpeg, a.node, a.model or None, a.sycl)
        with lock:
            h.test_done(started, ok, why, time.time())

    while True:
        if os.getppid() != parent:
            return                                        # the app is gone; so is the reason to watch
        now = time.time()
        lines = klog.lines()
        kills = read_kills(kills_file) if lines else []
        for line in lines:
            with lock:
                got = kernel_line(h, resets, line, pdev, now, kills)
            if got == "own-kill":
                own["lines"] += 1
                own["last"] = line.strip()[-200:]
            elif got == "reset":
                try:
                    _write(resets_file, {"resets": resets.times})
                except OSError:
                    pass
        with lock:
            if h.test_due(now, a.test_every):
                h.test_started(now)
                threading.Thread(target=test, daemon=True).start()
            state, why = h.state(now)
            snap = {"last_error_at": h.last_error_at, "last_error": h.last_error, "wedged_at": h.wedged_at,
                    "test_pass_started": h.test_pass_started, "test_fail": h.test_fail,
                    "test_running_since": h.test_running_since, "cooloff_s": h.cooloff(),
                    "resets": list(resets.times), "own_kill_lines": own["lines"],
                    "last_own_kill_line": own["last"]}
        vram = drm_vram_used_mb(pdev)                     # the read that hung on 10-16: here, it stops the heartbeat
        seq += 1
        _write(a.out, {"pid": os.getpid(), "t": time.time(), "seq": seq, "state": state, "why": why,
                       "vram_mb": vram, "pdev": pdev, "node": a.node, "kernlog": bool(klog.path), **snap})
        time.sleep(LOOP_S)


# --- in the app ------------------------------------------------------------------------------------------------


class GpuWatch:
    """Runs and supervises the watcher process; answers usable() from its status file. Never waits on the child."""

    def __init__(self, args: List[str], out: str = STATUS_FILE):
        self.args, self.out = args, out
        self._proc: Optional[subprocess.Popen] = None
        self._started_at = 0.0
        self._lock = threading.Lock()
        self._last: Tuple[Optional[bool], str] = (None, "")
        self.kills_path = kills_path(out)
        self._cached: Tuple[float, Optional[Dict[str, Any]]] = (-1e9, None)

    def start(self) -> None:
        self._spawn()
        threading.Thread(target=self._supervise, daemon=True, name="gpuwatch-supervisor").start()

    def _spawn(self) -> None:
        try:
            os.unlink(self.out)                           # an old child's file must not pass for this one
        except OSError:
            pass
        self._proc = subprocess.Popen([sys.executable, "-m", "app.gpuwatch", "--out", self.out, *self.args],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      start_new_session=True)
        self._started_at = time.monotonic()
        logger.info("gpuwatch: watcher process {} started", self._proc.pid)

    def _supervise(self) -> None:
        while True:
            time.sleep(5.0)
            with self._lock:
                dead = self._proc is not None and self._proc.poll() is not None
                st = self._read()
                stale = st is None or time.time() - float(st.get("t", 0)) > STALE_S
                up_for = time.monotonic() - self._started_at
                if dead or (stale and up_for > 60.0 and up_for > RESTART_EVERY_S):
                    why = f"exited ({self._proc.returncode})" if dead else "stopped writing (stuck)"
                    logger.warning("gpuwatch: watcher process {} {}; starting another", self._proc.pid, why)
                    if not dead:
                        try:                              # one stuck in the kernel may not die; it is left behind
                            self._proc.kill()
                        except OSError:
                            pass
                    self._spawn()

    def _read(self) -> Optional[Dict[str, Any]]:
        try:
            with open(self.out) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def status(self) -> Dict[str, Any]:
        st = self._read()
        if st is None:
            return {"state": "starting", "why": "the watcher has not reported yet", "usable": False}
        age = time.time() - float(st.get("t", 0))
        if age > STALE_S:
            st = dict(st, state="down", why=f"the GPU watcher has not reported for {age:.0f}s (stuck in the driver?)")
        st["usable"] = st.get("state") == "ok"
        st["age_s"] = round(age, 1)
        return st

    def usable(self) -> Tuple[bool, str]:
        st = self.status()
        # right after the start (the app's, or a replaced child's) the first test takes a few seconds; a job that
        # asked then would run all of it on the CPU, so the answer waits for it, up to SETTLE_S
        while st.get("state") == "starting" and time.monotonic() - self._started_at < SETTLE_S:
            time.sleep(0.5)
            st = self.status()
        ok = bool(st["usable"])
        why = "" if ok else str(st.get("why") or st.get("state"))
        with self._lock:
            if ok != self._last[0]:
                if ok:
                    logger.info("gpuwatch: the GPU is usable{}", "" if self._last[0] is None else " again")
                elif st.get("state") != "starting":
                    logger.warning("gpuwatch: GPU not usable ({}); GPU work goes to the CPU, grain_auto waits", why)
                self._last = (ok, why)
        return ok, why

    def reset_since(self, t0: float) -> Optional[float]:
        """The first GT reset after wall time t0, or None. Every command on the card asks about once a second; the
        status file is read at most twice a second for all of them. A watcher that has stopped reporting says
        nothing: no reset is assumed."""
        now = time.monotonic()
        with self._lock:
            at, st = self._cached
            if now - at > 0.5:
                st = self._read()
                self._cached = (now, st)
        if st is None or time.time() - float(st.get("t", 0)) > STALE_S:
            return None
        for t in st.get("resets") or []:
            try:
                if float(t) > t0:
                    return float(t)
            except (TypeError, ValueError):
                continue
        return None

    def resets_between(self, t0: float, t1: float, settle: float = 3.0) -> List[float]:
        """The GT resets in [t0, t1]. With settle, first waits (up to that many seconds) for the child to have read
        the kernel log past t1, so a reset that ended a step a moment ago is not missed."""
        deadline = time.monotonic() + settle
        while True:
            st = self._read()
            if st is None or float(st.get("t", 0)) > t1 + 0.2 or time.monotonic() >= deadline:
                break
            time.sleep(0.2)
        times = (st or {}).get("resets")
        if times is None:
            times = read_resets(resets_path(self.out))
        out: List[float] = []
        for t in times:
            try:
                if t0 <= float(t) <= t1:
                    out.append(float(t))
            except (TypeError, ValueError):
                continue
        return out

    def vram_mb(self) -> Optional[float]:
        st = self._read()
        if st is None or time.time() - float(st.get("t", 0)) > 5.0:
            return None
        v = st.get("vram_mb")
        return float(v) if v is not None else None


_WATCH: Optional[GpuWatch] = None


def start(settings) -> Optional[GpuWatch]:
    """From the app's start-up: the watcher for the first render node, when there is one and it is switched on."""
    global _WATCH
    opt = settings.transcode.optimizer
    nodes = sorted(f"/dev/dri/{n}" for n in (os.listdir("/dev/dri") if os.path.isdir("/dev/dri") else [])
                   if n.startswith("renderD"))
    if not opt.gpu_watch or not nodes:
        logger.info("gpuwatch: off ({})", "gpu_watch: false" if not opt.gpu_watch else "no render node")
        return None
    try:
        ffmpeg = settings.tool_path("ffmpeg")
    except FileNotFoundError:
        ffmpeg = "ffmpeg"
    args = ["--node", nodes[0], "--kernlog", opt.gpu_watch_kernel_log or "", "--ffmpeg", ffmpeg,
            "--test-every", str(float(opt.gpu_watch_test_s))]
    if int(opt.vmaf_sycl_device) >= 0:
        args += ["--model", f"path={opt.vmaf_model}", "--sycl", str(int(opt.vmaf_sycl_device))]
    _WATCH = GpuWatch(args)
    _WATCH.start()
    return _WATCH


def gpu_usable() -> Tuple[bool, str]:
    """(usable, why) for every GPU entry point. Without a watcher (switched off, no render node, tests) the GPU is
    taken as usable, which is how the app behaved before."""
    return (True, "") if _WATCH is None else _WATCH.usable()


def vram_mb() -> Optional[float]:
    return None if _WATCH is None else _WATCH.vram_mb()


def reset_since(t0: float) -> Optional[float]:
    """The wall time of the first GT reset of this card after t0, or None (no watcher: never)."""
    return None if _WATCH is None else _WATCH.reset_since(t0)


def resets_between(t0: float, t1: Optional[float] = None, settle: float = 3.0) -> List[float]:
    """The GT resets of this card in [t0, t1 (now)] (no watcher: none). For the steps whose output is kept - the
    grain service's, a P5 shot's final encode - to tell afterwards whether one ran through a reset."""
    if _WATCH is None:
        return []
    return _WATCH.resets_between(t0, time.time() if t1 is None else t1, settle)


def when(t: float) -> str:
    """A wall time as the job logs show it."""
    return time.strftime("%H:%M:%S", time.localtime(t))


_kill_lock = threading.Lock()
_kills: List[List[Optional[float]]] = []


def _write_kills() -> None:
    if _WATCH is None:
        return
    try:
        _write(_WATCH.kills_path, {"kills": _kills})
    except OSError:
        pass


def note_kill_start() -> Optional[List[Optional[float]]]:
    """The app is about to kill a process on the card: noted BEFORE the signal, so the child cannot read the engine
    reset it causes before it knows the kill is ours. Hand the result to note_kill_done once the process is gone."""
    if _WATCH is None:
        return None
    rec: List[Optional[float]] = [time.time(), None]
    with _kill_lock:
        now = rec[0]
        _kills[:] = [k for k in _kills if (k[1] if k[1] is not None else k[0] + KILL_OPEN_S) > now - KILLS_KEEP_S]
        _kills.append(rec)
        _write_kills()
    return rec


def note_kill_done(rec: Optional[List[Optional[float]]]) -> None:
    if rec is None:
        return
    with _kill_lock:
        rec[1] = time.time()
        _write_kills()


def active() -> bool:
    return _WATCH is not None


def wait_usable(cancel_flag: Optional[Callable[[], bool]], what: str, poll: float = 5.0,
                who: str = "grain_auto") -> None:
    """Block until the GPU is usable (grain_auto's steps, owner 2026-10-16: "等 GPU 恢复"; the card work whose
    output is kept, after a GT reset hit it); a cancel ends the wait."""
    ok, why = gpu_usable()
    if ok:
        return
    logger.warning("{}: waiting for the GPU before {} ({})", who, what, why)
    t0 = last_log = time.monotonic()
    while True:
        if cancel_flag is not None and cancel_flag():
            raise InterruptedError(f"cancelled while waiting for the GPU before {what}")
        time.sleep(poll)
        ok, why = gpu_usable()
        if ok:
            logger.info("{}: the GPU is usable again after {:.0f} min; {} goes on",
                        who, (time.monotonic() - t0) / 60, what)
            return
        if time.monotonic() - last_log > 1800:
            logger.warning("{}: still waiting for the GPU before {} ({:.0f} min; {})",
                           who, what, (time.monotonic() - t0) / 60, why)
            last_log = time.monotonic()


if __name__ == "__main__":
    child_main()
