"""The next job's first steps, done while the running job encodes.

Measured 2026-12-02 on production (For All Mankind, 4K, profile 4k自动降噪): before its probing starts a job spends
10-16 minutes on steps that hardly touch the CPU - dovi_tool reading the whole file for the RPU (1.5-2 min),
grain_auto's analysis on the card (2-8 min), the scdet pass that decodes the whole episode on VA-API (5-7 min) - while
the encode phase of the job before it holds every core and leaves the card idle. So when a job's encode phase starts,
the Prefetcher runs those steps for the next pending job and leaves what they produced in <work>/prefetch/. The job
takes it from there when it starts (take_json / take_file), and does any step itself whose result is not there.

A result is keyed by the source (real path, size, mtime) and by everything else the step's output depends on: the DV
profile for the RPU, the request for the grain analysis, the model for the denoise, the whole list of scdet command
lines for scene detection. A key that does not match is a miss, never a wrong answer. A result outlives a restart
(tidy(): a deploy at a job boundary used to throw away the next job's finished denoise, ~1.5 h of the card), unless
the cache was written in another FORMAT; one left unused expires after MAX_AGE_S.

Scene detection is done on what the engine will read: the source, or - when grain_auto denoises it and the denoise is
done ahead too (workers.prefetch_denoise, off by default) - the denoised base. Without the denoise ahead, a source that
will be denoised gets no scene detection ahead: its base exists only once the job runs.

The denoise ahead (measured 12-02: ~5 cores, 8 GB, ~94 KB/frame of AV1 intermediate, 85-90 min for a 4K episode, the
card the limit) overlaps the encode phase it runs beside by 60-75 minutes, for ~10% of that phase's CPU. The grain
service runs one job at a time, so the running job's grain synthesis waits behind it; that costs the running job,
not the queue, because the next job then starts with its denoise done. It needs MIN_FREE_GB on the work volume.

Only with one worker (workers.concurrency 1): with more, the next pending job starts as soon as a worker is free and
there is nothing to get ahead of. workers.prefetch_next turns it off.

Prefetcher.status() is what the queue page shows (GET /api/status "prefetch"): the step at hand and its progress, the
steps done, and - once it ends - how, for as long as its job is still waiting to start.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

MAX_AGE_S = 12 * 3600.0
# the longest a job waits for its own prefetch to finish before doing the steps itself
WAIT_S = 3 * 3600.0
# how often a prefetch asks the store whether its job is still wanted
_POLL_S = 2.0
# free space the work volume must have before a denoise ahead starts: its intermediate and base (~9 GB each at 4K
# for a while), beside the running job's own base, shot encodes and probes
MIN_FREE_GB = 50.0
# Bump when what a step leaves here changes meaning - its format, or what the job does with it - while its key stays
# the same: the first start with the new number empties the cache (tidy). 1: 013221f, whose cache has no mark.
FORMAT = 1
_MARK = "FORMAT"


class _Busy:
    """A source being prefetched: done is set when it ends; stage/progress say what it is at (for a job that waits)."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.stage = ""
        self.progress = 0.0


_busy_lock = threading.Lock()
_busy: Dict[str, _Busy] = {}                      # real path of a source being prefetched


def cache_dir(settings) -> Path:
    return Path(settings.dirs.work) / "prefetch"


def key(source, *parts) -> Optional[str]:
    """The key of a step's result for source: its real path, size and mtime, plus parts. None when the file is
    not there to say."""
    try:
        st = os.stat(source)
    except OSError:
        return None
    blob = json.dumps([os.path.realpath(source), st.st_size, st.st_mtime_ns, *parts], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _file(settings, kind: str, k: str, ext: str) -> Path:
    return cache_dir(settings) / f"{kind}-{k}.{ext}"


def _fresh(p: Path) -> bool:
    try:
        return time.time() - p.stat().st_mtime < MAX_AGE_S
    except OSError:
        return False


def put_json(settings, kind: str, k: Optional[str], obj: Any) -> None:
    if k is None:
        return
    dst = _file(settings, kind, k, "json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, dst)


def take_json(settings, kind: str, k: Optional[str]) -> Optional[Any]:
    """The stored result, removed from the cache; None when there is none (or it is stale or unreadable)."""
    if k is None:
        return None
    p = _file(settings, kind, k, "json")
    if not p.exists():
        return None
    obj = None
    if _fresh(p):
        try:
            obj = json.loads(p.read_text())
        except (OSError, ValueError):
            obj = None
    p.unlink(missing_ok=True)
    return obj


def peek_json(settings, kind: str, k: Optional[str]) -> Optional[Any]:
    """take_json without the taking: the stored result stays for the job (the card probes ahead read the shots
    the scene detection ahead left for it)."""
    if k is None:
        return None
    p = _file(settings, kind, k, "json")
    if not _fresh(p):
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def part_path(settings, kind: str, k: str, ext: str) -> Path:
    """Where a step writes a file result before put_file takes it in (same directory, so a rename)."""
    p = _file(settings, kind, k, f"{ext}.part")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def put_file(settings, kind: str, k: Optional[str], src: Path, ext: str) -> None:
    if k is None:
        return
    os.replace(src, _file(settings, kind, k, ext))


def take_file(settings, kind: str, k: Optional[str], ext: str, dest: Path) -> bool:
    """Copy the stored file to dest and drop it from the cache. False when there is none, or the copy failed."""
    if k is None:
        return False
    p = _file(settings, kind, k, ext)
    if not p.exists():
        return False
    try:
        if not _fresh(p) or p.stat().st_size == 0:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        return True
    except OSError as e:
        logger.warning("prefetch: could not hand {} over to {}: {}", p.name, dest, e)
        return False
    finally:
        p.unlink(missing_ok=True)


def rpu_key(source, profile) -> Optional[str]:
    return key(source, "rpu", profile)


def take_rpu(settings, source, profile, dest: Path) -> bool:
    """The RPU of source, extracted ahead, copied to dest (where the job would have had dovi_tool write it)."""
    return take_file(settings, "rpu", rpu_key(source, profile), "rpu", dest)


def clear(settings) -> None:
    shutil.rmtree(cache_dir(settings), ignore_errors=True)


def _format_ok(settings) -> bool:
    try:
        was = int((cache_dir(settings) / _MARK).read_text().strip())
    except FileNotFoundError:
        was = 1                                   # 013221f wrote no mark
    except (OSError, ValueError):
        return False
    return was == FORMAT


def tidy(settings) -> None:
    """At startup, before any worker: keep the results a job may still take and drop the rest - what a killed run
    was still writing (*.part, *.tmp, scdet scratch directories), results past MAX_AGE_S (with their bases), and
    everything when the cache is from another FORMAT."""
    d = cache_dir(settings)
    if d.is_dir() and not _format_ok(settings):
        logger.info("prefetch: the cache in {} is from another format; emptied", d)
        clear(settings)
    if d.is_dir():
        for p in d.iterdir():
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.name.endswith((".part", ".tmp")):
                p.unlink(missing_ok=True)
        sweep(settings)
        kept = sorted(p.name for p in d.iterdir() if p.name != _MARK)
        if kept:
            logger.info("prefetch: kept {} result(s) from before the restart: {}", len(kept), ", ".join(kept))
    d.mkdir(parents=True, exist_ok=True)
    (d / _MARK).write_text(f"{FORMAT}\n")


def kept_bases(settings) -> set:
    """The denoised bases a fresh record still offers to a job: the startup sweep of the work directory
    (transcoder.sweep_stale_work) leaves them alone."""
    d = cache_dir(settings)
    out: set = set()
    if not d.is_dir() or not _format_ok(settings):
        return out
    for p in d.glob("grain_denoise-*.json"):
        if not _fresh(p):
            continue
        try:
            base = Path(json.loads(p.read_text()).get("base") or "")
        except (OSError, ValueError, AttributeError):
            continue
        if base.name and base.parent == Path(settings.dirs.work):
            out.add(base)
    return out


def wait(source, cancel_flag: Optional[Callable[[], bool]] = None, timeout: float = WAIT_S,
         on_stage: Optional[Callable[[str], None]] = None,
         on_progress: Optional[Callable[[float], None]] = None) -> bool:
    """Block while source's prefetch is still running, so the job does not do the same steps beside it. True when
    there was one to wait for. on_stage / on_progress (0..100) follow the step it is at, so the job shows it."""
    with _busy_lock:
        b = _busy.get(os.path.realpath(source))
    if b is None:
        return False
    logger.info("prefetch: {} is still being got ready ({}); the job waits for it", Path(source).name,
                b.stage or "starting")
    t0, shown = time.monotonic(), None
    while not b.done.wait(2.0):
        if b.stage and b.stage != shown and on_stage is not None:
            shown = b.stage
            on_stage(b.stage)
        if on_progress is not None:
            on_progress(round(b.progress * 100, 1))
        if (cancel_flag is not None and cancel_flag()) or time.monotonic() - t0 > timeout:
            break
    return True


def room(settings) -> bool:
    """Whether the work volume has MIN_FREE_GB free for a denoise ahead."""
    try:
        return shutil.disk_usage(settings.dirs.work).free >= MIN_FREE_GB * 1024 ** 3
    except OSError:
        return False


def sweep(settings) -> None:
    """Drop what no job took: results past MAX_AGE_S, and the denoised bases their records point at (those live in
    the work directory itself, where the job reads them in place)."""
    d = cache_dir(settings)
    if not d.is_dir():
        return
    for p in d.iterdir():
        if p.is_dir() or p.name == _MARK or _fresh(p):
            continue
        if p.name.startswith("grain_denoise-") and p.suffix == ".json":
            try:
                base = Path(json.loads(p.read_text()).get("base") or "")
                if base.name and base.parent == Path(settings.dirs.work):
                    base.unlink(missing_ok=True)
                    logger.info("prefetch: {} was denoised ahead for a job that never took it; removed", base.name)
            except (OSError, ValueError, AttributeError):
                pass
        p.unlink(missing_ok=True)


def prepare(settings, source: Path, preset: str, overrides: Optional[dict], log_path: Optional[Path],
            cancel: Callable[[], bool], note: Optional[Callable[[str, float], None]] = None,
            on_step: Optional[Callable[[str, dict], None]] = None,
            gate: Optional[Callable[[], bool]] = None) -> List[str]:
    """Run, for one job, the steps that can go ahead; their results go into the cache. -> what was done, for the log.
    note(stage, progress 0..1) follows the step at hand; on_step(stage, detail) gets each step that ended with
    something to say: done (with what it found), or left to the job ({"skipped": why}). gate() says whether the
    card is still free for the card probes ahead (the running job is still encoding); without one they are not
    run."""
    from app import analyzer, decisions, dovi    # local imports: the queue imports this module

    def at(stage: str, progress: float = 0.0) -> None:
        if note is not None:
            note(stage, progress)

    def ended(stage: str, text: Optional[str], **detail: Any) -> None:
        if text:
            done.append(text)
        if on_step is not None:
            on_step(stage, detail)

    done: List[str] = []
    at("analyzing")
    info = analyzer.analyze(settings, str(source))
    if info is None:
        return done
    plan = decisions.decide_action(settings, info, preset, overrides)
    if plan.skip:
        return done
    video = plan.params or settings.transcode.video

    # the RPU (dovi_tool reads the whole file)
    if info.dovi.present:
        p5_meta = bool(plan.p5 and settings.transcode.dovi.enabled and settings.transcode.hdr.preserve)
        if plan.rpu_path is not None or p5_meta:
            k = rpu_key(source, info.dovi.profile)
            if k is not None:
                at("rpu")
                part = part_path(settings, "rpu", k, "rpu")
                if dovi.extract_rpu(settings, source, part, info.dovi.profile):
                    put_file(settings, "rpu", k, part, "rpu")
                    ended("rpu", "RPU")
                else:
                    part.unlink(missing_ok=True)
                    ended("rpu", None, skipped="failed")
    if cancel():
        return done

    # grain_auto's analysis (the grain service, on the card), and the denoise when asked for
    engine_input: Optional[Path] = source
    if video.grain_auto and video.engine == "optimizer":
        from app import grain

        at("grain_analyse")
        dec = grain.analyse_ahead(settings, bool(plan.p5), source, log_path, cancel)
        if dec is None:
            engine_input = None                  # not known: the engine's input is not known either
            if not cancel():
                ended("grain_analyse", None, skipped="failed")
        else:
            on = bool(dec.get("on") or video.grain_force)
            ended("grain_analyse", f"grain analysis ({'on' if dec.get('on') else 'off'})", denoise=on,
                  level=dec.get("level"), forced=bool(video.grain_force and not dec.get("on")))
            if on:
                engine_input = None              # the denoised base, which does not exist yet
                want = bool(getattr(settings.workers, "prefetch_denoise", False)) and not cancel()
                if want and not room(settings):
                    logger.info("prefetch: {} not denoised ahead: under {:.0f} GB free on the work volume",
                                source.name, MIN_FREE_GB)
                    ended("denoising", None, skipped="room")
                elif want:
                    at("denoising")
                    rec = grain.denoise_ahead(settings, bool(plan.p5), source, log_path, cancel,
                                              lambda p: at("denoising", p))
                    if rec is not None:
                        ended("denoising", f"denoise ({rec.get('frames')} frames, {rec.get('seconds')} s)",
                              frames=rec.get("frames"), seconds=rec.get("seconds"))
                        engine_input = Path(rec["base"])
                    elif not cancel():
                        ended("denoising", None, skipped="failed")
    if cancel():
        return done

    # scene detection, on what the engine will read
    if video.engine == "optimizer" and engine_input is not None \
            and (settings.transcode.optimizer.scenedetect_engine or "scdet").lower() == "scdet":
        from app import optimizer

        at("scenedetect")
        if optimizer.scdet_ahead(settings, info, plan, engine_input, cancel):
            ended("scenedetect", "scene detection" + (" (denoised)" if engine_input != source else ""),
                  denoised=engine_input != source)
        elif not cancel():
            ended("scenedetect", None, skipped="failed")
            return done
        else:
            return done

        # the card probes of every shot (probe_encoder qsv+svt), while the running job leaves the card alone
        if gate is not None and bool(getattr(settings.workers, "prefetch_cards", True)) \
                and (settings.transcode.optimizer.probe_encoder or "svt").lower() == "qsv+svt":
            if not gate():
                ended("card_probes", None, skipped="busy")
                return done
            at("card_probes")
            try:
                got = optimizer.cards_ahead(settings, info, plan, engine_input, cancel, gate,
                                            lambda p: at("card_probes", p))
            except Exception as e:  # noqa: BLE001 - the job probes on the card itself
                logger.info("prefetch: {} card probes not done ahead: {}", source.name, e)
                got = None
            if got and got[0]:
                ended("card_probes", f"card probes ({got[0]} of {got[1]} shots)", shots=got[0], of=got[1])
            elif not cancel():
                ended("card_probes", None, skipped="busy" if not gate() else "failed")
    return done


class Prefetcher:
    """Gets the queue's next pending job ready, one at a time, on a thread of its own."""

    def __init__(self, settings, store) -> None:
        self.settings, self.store = settings, store
        self._thread: Optional[threading.Thread] = None
        self._tried: set = set()                       # job ids already prefetched (or attempted)
        self._stop = threading.Event()
        self._halt = threading.Event()                 # the queue was paused now: stop the one in flight
        self._lock = threading.Lock()
        self._state: Optional[dict] = None             # the last prefetch, for status(); under _state_lock
        self._state_lock = threading.Lock()
        self._running: Optional[str] = None            # the job whose encode phase kicked the prefetch

    def enabled(self) -> bool:
        w = self.settings.workers
        return bool(getattr(w, "prefetch_next", True)) and int(w.concurrency) == 1

    def kick(self, running_jid: str) -> bool:
        """The running job's encode phase has started: get the next pending job ready. False when there is
        nothing to do (off, already running, no next job, or that one was tried)."""
        if not self.enabled() or self._stop.is_set():
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._halt.clear()
            job = self.store.peek_pending()
            if not job or job["id"] == running_jid or job["id"] in self._tried:
                return False
            self._tried.add(job["id"])
            self._running = running_jid
            self._thread = threading.Thread(target=self._run, args=(job,), name="prefetch", daemon=True)
            self._thread.start()
            return True

    def status(self) -> dict:
        """For the queue page: whether it is on, and the last prefetch - while it runs, and after it ended for as
        long as its job is still pending (once the job starts, its own stages say the rest)."""
        w = self.settings.workers
        with self._state_lock:
            st = None if self._state is None else {**self._state, "steps": [dict(x) for x in self._state["steps"]]}
        if st is not None and st["state"] != "running":
            row = self.store.get(st["job_id"])
            if not row or row.get("status") != "pending":
                st = None
        return {"enabled": self.enabled(), "denoise": bool(getattr(w, "prefetch_denoise", False)),
                "grain_parallel": bool(getattr(w, "grain_parallel", False)), "current": st}

    def _set(self, **kw: Any) -> None:
        with self._state_lock:
            if self._state is not None:
                self._state.update(kw)

    def _run(self, job: dict) -> None:
        from app import db

        source = Path(job["source"])
        rp = os.path.realpath(source)
        b = _Busy()
        with _busy_lock:
            _busy[rp] = b
        with self._state_lock:
            self._state = {"job_id": job["id"], "source": source.name, "state": "running", "stage": "",
                           "progress": 0.0, "steps": [], "started_at": time.time(), "finished_at": None,
                           "error": None}
        polled = [0.0, False]

        def note(stage: str, progress: float) -> None:
            b.stage, b.progress = stage, progress
            self._set(stage=stage, progress=round(progress * 100, 1))

        def on_step(stage: str, detail: dict) -> None:
            with self._state_lock:
                if self._state is not None:
                    self._state["steps"].append({"stage": stage, **detail})

        def cancel() -> bool:
            if self._stop.is_set() or self._halt.is_set():
                return True
            now = time.monotonic()
            if now - polled[0] >= _POLL_S:
                polled[0] = now
                row = self.store.get(job["id"])
                polled[1] = (not row or row.get("status") in ("cancelled", "done", "failed", "skipped")
                             or row.get("stage") == "cancelling")
            return polled[1]

        gated = [0.0, True]

        def gate() -> bool:
            """Whether the job that kicked this prefetch is still in its encode phase, which leaves the card
            free: its verification and grain synthesis come next, and the next job itself after that."""
            now = time.monotonic()
            if now - gated[0] >= _POLL_S:
                gated[0] = now
                row = self.store.get(self._running) if self._running else None
                gated[1] = bool(row) and row.get("status") == "running" and row.get("stage") == "encoding"
            return gated[1]

        t0 = time.monotonic()
        try:
            params = db.loads(job.get("params")) or {}
            log_path = self.settings.dirs.logs / f"job_{job['id']}.log"
            sweep(self.settings)
            logger.info("prefetch: getting {} ready while the running job encodes", source.name)
            done = prepare(self.settings, source, job.get("preset") or "", params.get("overrides"), log_path, cancel,
                           note, on_step, gate=gate)
            stopped = cancel()
            logger.info("prefetch: {} {} in {:.0f} s: {}", source.name,
                        "stopped" if stopped else "ready", time.monotonic() - t0,
                        ", ".join(done) or "nothing to do ahead")
            self._set(state="stopped" if stopped else "ready", stage="", progress=0.0, finished_at=time.time())
        except Exception as e:  # noqa: BLE001 - a prefetch never fails a job; the job does the steps itself
            logger.warning("prefetch: {}: {}; the job will do these steps itself", source.name, e)
            self._set(state="failed", error=str(e) or type(e).__name__, finished_at=time.time())
        finally:
            with _busy_lock:
                _busy.pop(rp, None)
            b.done.set()

    def stop(self) -> None:
        self._stop.set()

    def halt(self) -> None:
        """Stop the prefetch in flight, if any (the queue was paused now); the next kick starts afresh."""
        self._halt.set()

    def join(self, timeout: Optional[float] = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout)
