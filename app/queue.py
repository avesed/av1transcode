from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from loguru import logger

from app import analyzer as analyzer_mod
from app import db, decisions, prefetch, resume as resume_mod, sidecars
from app.config import Settings
from app.transcoder import run_full_transcode


def _pause_file(settings: Settings) -> Path:
    return settings.dirs.settings_file.with_name("paused.json")


def pause_state(settings: Settings) -> Optional[Dict]:
    """{"since": epoch, "by": ...} while the queue is paused, else None. A file beside settings.json, so a pause
    outlives a restart (a deploy comes back up paused) and `cli pause` reaches a running server."""
    p = _pause_file(settings)
    try:
        st = json.loads(p.read_text() or "{}")
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        st = {}
    return st if isinstance(st, dict) else {}


def pause_running_now(store: "db.JobStore") -> List[str]:
    """Ask every running job to stop now and keep its progress (stage "pausing", which the engine does not write
    over and the process running the job reads within a second - also from another process, `cli pause --now`)."""
    jids = [j["id"] for j in store.list(status=db.RUNNING, limit=1000)]
    return [jid for jid in jids if store.update(jid, stage="pausing", only_from=(db.RUNNING,))]


def set_paused(settings: Settings, paused: bool, by: str = "web") -> Optional[Dict]:
    """Pause (no job starts; the running ones finish) or resume the queue. -> the state now."""
    p = _pause_file(settings)
    if not paused:
        p.unlink(missing_ok=True)
        return None
    st = pause_state(settings)
    if st:
        return st                                      # already paused: keep when and by whom
    st = {"since": time.time(), "by": by}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(st))
    os.replace(tmp, p)
    return st


class TranscodeManager:
    """Owns the job queue, spawns worker threads, tracks status in DB."""

    def __init__(self, settings: Settings, store: "db.JobStore") -> None:
        self.settings = settings
        self.store = store
        self._condition = threading.Condition()
        self._running = False
        self._threads: list[threading.Thread] = []
        self._next_idx = 0
        self._cancel: set[str] = set()
        self._pausing: set[str] = set()       # running jobs asked to stop now and keep their progress
        self._shrink_to: Optional[int] = None
        self.on_event: Optional[Callable[[str, str], None]] = None
        # the next job's first steps, run while the current one encodes (app/prefetch.py)
        self._prefetch = prefetch.Prefetcher(settings, store)

    # ---------------- control ----------------
    def start(self) -> None:
        with self._condition:
            if self._running:
                return
            self._running = True
        n = max(1, self.settings.workers.concurrency)
        prefetch.tidy(self.settings)    # what a job may still take survives the restart; the rest goes
        recovered = self.store.reset_interrupted()
        if recovered:
            logger.info("Recovered {} job(s) stuck in running/analyzing -> pending (they go on from their kept "
                        "progress)", recovered)
        # the kept progress of a job that is not waiting any more goes; a waiting job's stays for it
        resume_mod.sweep(self.settings, (j["id"] for j in self.store.list(status=db.PENDING, limit=100000)))
        st = pause_state(self.settings)
        if st is not None:
            logger.warning("The queue is paused (since {}, by {}): no job starts until it is resumed on the queue "
                           "page or with `cli resume`", time.strftime("%F %T", time.localtime(st.get("since") or 0)),
                           st.get("by") or "?")
        self._spawn_workers(n)
        logger.info("Started {} transcode worker(s)", n)

    def _spawn_workers(self, count: int) -> None:
        with self._condition:
            for _ in range(count):
                idx = self._next_idx
                self._next_idx += 1
                t = threading.Thread(target=self._worker_loop, args=(idx,),
                                     name=f"worker-{idx}", daemon=True)
                self._threads.append(t)
                t.start()

    def stop(self) -> None:
        with self._condition:
            self._running = False
            self._condition.notify_all()
        self._prefetch.stop()
        for t in self._threads:
            t.join(timeout=5)
        logger.info("Transcode workers stopped")

    @property
    def running(self) -> bool:
        return self._running

    def worker_count(self) -> int:
        return len(self._threads)

    def pause(self, by: str = "web", now: bool = False) -> Optional[Dict]:
        """No job starts until resume(). The running ones finish - or, with now, stop at once, keep what they have
        done (app/resume.py) and wait at the head of the queue to go on from it; the next job's prefetch stops
        then too (it would hold the card)."""
        was = pause_state(self.settings)
        st = set_paused(self.settings, True, by)
        if was is None:
            logger.info("Queue paused ({}): {}", by, "running jobs stop now and keep their progress" if now
                        else "running jobs finish, no new one starts")
        if now:
            for jid in pause_running_now(self.store):
                self._pausing.add(jid)
                logger.info("Pause requested for running job {}", jid)
            self._prefetch.halt()
        return st

    def resume(self, by: str = "web") -> None:
        if pause_state(self.settings) is not None:
            logger.info("Queue resumed ({})", by)
        set_paused(self.settings, False)
        with self._condition:
            self._condition.notify_all()

    def paused(self) -> Optional[Dict]:
        return pause_state(self.settings)

    def prefetch_status(self) -> dict:
        """What the next job's prefetch is doing (app/prefetch.py Prefetcher.status)."""
        return self._prefetch.status()

    # ---------------- submission ----------------
    def enqueue_file(self, source: str, preset: str = "",
                     overrides: Optional[dict] = None) -> Optional[str]:
        """Enqueue a file (or a whole directory). Returns first job id created."""
        src = Path(source)
        if not src.exists():
            logger.error("Cannot enqueue missing file: {}", source)
            return None
        if src.is_dir():
            jids = []
            for child in sorted(src.iterdir()):
                if self._is_video(child):
                    jid = self._enqueue_single(child, preset, overrides)
                    if jid:
                        jids.append(jid)
            if jids:
                logger.info("Enqueued {} file(s) from directory {}", len(jids), src)
            return jids[0] if jids else None
        return self._enqueue_single(src, preset, overrides)

    def enqueue_new_file(self, source: str) -> Optional[str]:
        """The watcher's entry point: enqueue only files never seen before.

        Deliberately stricter than enqueue_file, which refuses only a job that
        is currently in flight. That is right for a person re-submitting a file
        on purpose, and wrong for the watcher, whose whole job is to notice NEW
        files.

        The only thing that used to stop a second submission was the watcher's
        own in-memory seen-set, which is empty at startup. So every restart
        re-enqueued every file still sitting in the input directory, including
        the ones already transcoded - the source stays in place by default and
        the output goes to an excluded av1/ subdirectory, so nothing else
        noticed. Reproduced: file transcoded to done, fresh watcher over the
        same database, second pending job for the same source.

        Any job at all counts, not just a successful one. A file that failed
        past max_retries would otherwise be retried on every restart forever,
        and one that was skipped or cancelled was a decision, not an accident.
        Pruning the job history deliberately forgets all of this.
        """
        if self.store.has_job(source):
            return None
        return self.enqueue_file(source)

    def _is_video(self, p: Path) -> bool:
        return p.is_file() and p.suffix.lower().lstrip(".") in self.settings.watcher.extensions

    def _enqueue_single(self, src: Path, preset: str, overrides: Optional[dict] = None) -> Optional[str]:
        # de-duplicate: only one active job per source. Asked of the DB rather
        # than filtered out of a page of recent jobs - see JobStore.find_active
        # for what the paged version silently missed.
        existing = self.store.find_active(str(src))
        if existing:
            logger.info("File already queued/active: {}", src)
            return existing
        jid = self.store.create(
            source=str(src), preset=preset or self.settings.transcode.default_preset,
            overrides=overrides,
        )
        logger.info("Enqueued '{}' -> job {}", src.name, jid)
        with self._condition:
            self._condition.notify_all()
        return jid

    def cancel(self, jid: Optional[str] = None) -> int:
        if jid:
            job = self.store.get(jid)
            if not job:
                return 0
            self._pausing.discard(jid)               # a cancel wins over a pause
            # Pending or analyzing: mark it cancelled now, so no worker picks
            # it up, and the worker analyzing it finds the status changed when
            # it tries to move the job on (_process writes only_from ANALYZING).
            # The DB write alone used to be all an analyzing job got, and its
            # worker then wrote RUNNING over it and encoded the whole file.
            # A finished job is left alone: this used to turn done into cancelled.
            if self.store.update(jid, status=db.CANCELLED, stage="cancelled",
                                 finished_at=time.time(),
                                 only_from=(db.PENDING, db.ANALYZING)):
                resume_mod.Resume.drop_dir(self.settings, jid)
                self._emit(jid, "cancelled")
                logger.info("Cancelled job {} (status={})", jid, job.get("status"))
                return 1
            # running (possibly only just): request an abort at the next check
            self._cancel.add(jid)
            if not self.store.update(jid, stage="cancelling", only_from=(db.RUNNING,)):
                self._cancel.discard(jid)
                return 0
            logger.info("Cancel requested for running job {}", jid)
            return 1
        waiting = [j["id"] for j in self.store.list(status=db.PENDING, limit=100000)]
        n = self.store.cancel_pending()
        for wid in waiting:
            if (self.store.get(wid) or {}).get("status") == db.CANCELLED:
                resume_mod.Resume.drop_dir(self.settings, wid)
        logger.info("Cancelled {} pending job(s)", n)
        return n

    # ---------------- worker loop ----------------
    def _worker_loop(self, idx: int) -> None:
        while True:
            with self._condition:
                if not self._running:
                    return
                if self._retire_self(idx):
                    return
                if pause_state(self.settings) is not None:
                    self._condition.wait(timeout=2)
                    continue
                jid = self.store.next_pending()
                if not jid:
                    self._condition.wait(timeout=2)
                    continue
            logger.debug("worker-{} picked job {}", idx, jid)
            self._process(jid)
            if self._retire_self(idx):
                return

    def _retire_self(self, idx: int) -> bool:
        """Exit this worker when the pool is shrinking past its target.
        Returns True when this thread should stop."""
        with self._condition:
            if self._shrink_to is not None and idx >= self._shrink_to:
                try:
                    self._threads.remove(threading.current_thread())
                except ValueError:
                    pass
                return True
            return False

    def queued_count(self) -> int:
        return self.store.count_by_status().get("pending", 0)

    def set_concurrency(self, n: int) -> int:
        """Dynamically grow/shrink the running worker pool. Returns new count."""
        n = max(1, int(n))
        with self._condition:
            current = len(self._threads)
            if n > current:
                self._spawn_workers(n - current)
                logger.info("Grew worker pool to {}", n)
            elif n < current:
                self._shrink_to = n
                self._condition.notify_all()
                logger.info("Shrinking worker pool to {} (in-flight jobs finish)", n)
            else:
                self._shrink_to = None
            self._condition.notify_all()
        return len(self._threads)

    # ---------------- processing ----------------
    def _process(self, jid: str) -> None:
        job = self.store.get(jid)
        if not job:
            return
        source = Path(job["source"])
        preset = job["preset"]
        overrides = None
        raw_params = job.get("params")
        if raw_params:
            overrides = (db.loads(raw_params) or {}).get("overrides")
        self.store.update(jid, status=db.ANALYZING, stage="analyzing")
        self._emit(jid, "analyzing")
        out: Optional[Path] = None

        try:
            logger.debug("analyzing {} (job {})", source, jid)
            info = analyzer_mod.analyze(self.settings, str(source))
            if jid in self._cancel:
                self._cancel.discard(jid)
                self.store.update(jid, status=db.CANCELLED, stage="cancelled",
                                  finished_at=time.time())
                self._emit(jid, "cancelled")
                logger.info("Job {} cancelled during analysis", jid)
                return
            if info is None:
                logger.warning("analysis returned None for {} (job {})", source, jid)
                self._fail(jid, "analysis failed", job)
                return
            plan = decisions.decide_action(self.settings, info, preset, overrides)
            if plan.skip:
                if not self.store.update(
                    jid,
                    status=db.SKIPPED,
                    meta=self._meta(info),
                    stage="skipped",
                    error=plan.skip_reason,
                    finished_at=time.time(),
                    only_from=(db.ANALYZING,),
                ):
                    return self._cancelled_while_analyzing(jid)
                self._emit(jid, "skipped")
                logger.info("Skip {}: {}", source.name, plan.skip_reason)
                return

            if not self.store.update(
                jid, status=db.RUNNING, stage="encoding",
                meta=self._meta(info), started_at=time.time(),
                size_before=source.stat().st_size,
                rpu_path=str(plan.rpu_path) if plan.rpu_path else "",
                only_from=(db.ANALYZING,),
            ):
                return self._cancelled_while_analyzing(jid)
            self._emit(jid, "running")

            out = plan.output_path or (self.settings.dirs.output or source.parent / "av1") / f"{info.path.stem}.av1.mkv"
            out.parent.mkdir(parents=True, exist_ok=True)
            # what this job did before it was stopped (a pause, a restart, a failed attempt), and where it keeps
            # what it does now; the shot engine only
            video = getattr(plan, "params", None) or self.settings.transcode.video
            res = resume_mod.Resume.open(self.settings, jid, source, plan) if video.engine == "optimizer" else None
            if res is not None and res.resumed:
                logger.info("Job {} goes on from its kept progress: {}", jid, resume_mod.summary(self.settings, jid))
            if plan.rpu_path:
                plan.rpu_path.parent.mkdir(parents=True, exist_ok=True)
            log_path = self.settings.dirs.logs / f"job_{jid}.log"

            def progress_cb(pct: float, stats: Optional[dict] = None) -> None:
                # stage is owned by stage_cb: progress updates must not
                # overwrite "scenedetect" back to "encoding"
                fields = {"progress": round(pct, 1)}
                if stats:
                    fields["progress_fps"] = stats.get("fps") or 0
                    fields["progress_done"] = stats.get("done") or 0
                    fields["progress_total"] = stats.get("total") or 0
                self.store.update(jid, **fields)

            def stage_cb(stage: str) -> None:
                self.store.set_stage(jid, stage)
                if stage == "encoding":
                    # the encode phase holds every core and leaves the card idle: the next job's RPU,
                    # grain analysis and scene detection go ahead now (app/prefetch.py)
                    self._prefetch.kick(jid)

            # A cancel from this process lands in self._cancel. One from
            # another process (cli cancel) can only reach this one through the
            # DB, as stage=cancelling on the row; set_stage keeps the engine
            # from overwriting it. The engines call this from their polling
            # loops, so the DB is read at most once a second.
            db_checked = [0.0]

            def cancel_flag() -> bool:
                # a pause stops the job the way a cancel does; what happens to it afterwards differs
                if jid in self._cancel or jid in self._pausing:
                    return True
                now = time.monotonic()
                if now - db_checked[0] < 1.0:
                    return False
                db_checked[0] = now
                row = self.store.get(jid)
                if row and row.get("stage") == "cancelling":
                    logger.info("Job {}: cancel requested from another process", jid)
                    self._cancel.add(jid)
                    return True
                if row and row.get("stage") == "pausing":
                    logger.info("Job {}: pause requested from another process", jid)
                    self._pausing.add(jid)
                    return True
                return False

            # the job before this one may still be getting it ready (a denoise ahead can run past its end): the job
            # shows the step it waits for
            prefetch.wait(source, cancel_flag, on_stage=stage_cb, on_progress=lambda p: progress_cb(p))
            run_full_transcode(
                self.settings, info, plan, source, out, log_path,
                progress_cb=progress_cb, cancel_flag=cancel_flag, stage_cb=stage_cb, resume=res,
            )
            self._pausing.discard(jid)               # it got to the end: nothing to stop any more

            if jid in self._cancel:
                self._cancel.remove(jid)
                self.store.update(jid, status=db.CANCELLED, stage="cancelled",
                                  finished_at=time.time())
                if out.exists():
                    out.unlink()
                if res is not None:
                    res.drop()
                self._emit(jid, "cancelled")
                logger.info("Job {} cancelled", jid)
                return

            self.store.update(
                jid, status=db.DONE, stage="done",
                output_path=str(out), size_after=out.stat().st_size,
                progress=100.0, finished_at=time.time(),
            )
            if res is not None:
                res.drop()
            self._emit(jid, "done")
            logger.info("Job {} done: {}", jid, out)

            carried = self._carry_subtitles(jid, source, out, log_path)
            self._postprocess(jid, source)
            self._drop_carried(jid, source, carried)

        except Exception as e:  # noqa: BLE001
            if jid in self._cancel:
                # cancelled mid-encode: mark cancelled, not failed
                self._cancel.discard(jid)
                self._pausing.discard(jid)
                self.store.update(jid, status=db.CANCELLED, error=str(e),
                                 stage="cancelled", finished_at=time.time())
                resume_mod.Resume.drop_dir(self.settings, jid)
                self._emit(jid, "cancelled")
                logger.info("Job {} cancelled during encoding", jid)
            elif jid in self._pausing:
                self._paused(jid, out)
            else:
                self._fail(jid, str(e), job)

    def _paused(self, jid: str, out: Optional[Path]) -> None:
        """A job stopped by a pause: back to the head of the queue (it is the oldest pending job), its progress
        kept for when it runs again. A half-written output goes; the mux makes it again."""
        self._pausing.discard(jid)
        if out is not None and out.exists():
            try:
                out.unlink()
            except OSError:
                pass
        if self.store.update(jid, status=db.PENDING, stage="paused", started_at=None, progress=0.0,
                             progress_fps=0, progress_done=0, progress_total=0, error=None,
                             only_from=(db.RUNNING, db.ANALYZING)):
            self._emit(jid, "paused")
            logger.info("Job {} paused; it goes on from its kept progress: {}", jid,
                        resume_mod.summary(self.settings, jid))

    def _cancelled_while_analyzing(self, jid: str) -> None:
        """The job left ANALYZING under this worker: a cancel (from the API,
        cancel-all, or another process's CLI) got there first. Leave it."""
        self._cancel.discard(jid)
        logger.info("Job {} was cancelled during analysis; not starting it", jid)

    def _fail(self, jid: str, error: str, job: dict) -> None:
        if jid in self._cancel:
            self._cancel.discard(jid)
            self.store.update(jid, status=db.CANCELLED, error=error,
                              stage="cancelled", finished_at=time.time())
            resume_mod.Resume.drop_dir(self.settings, jid)
            self._emit(jid, "cancelled")
            logger.info("Job {} cancelled (was failing: {})", jid, error)
            return
        retries = int(job.get("retries") or 0)
        live = (db.ANALYZING, db.RUNNING)   # cancelled elsewhere meanwhile: stays cancelled
        if retries < self.settings.workers.max_retries:
            if not self.store.update(jid, retries=retries + 1, error=error,
                                     status=db.PENDING, stage="retry",
                                     started_at=None, only_from=live):
                return
            logger.warning("Job {} failed ({}) - will retry ({}/{}), from its kept progress",
                          jid, error, retries + 1, self.settings.workers.max_retries)
        else:
            if not self.store.update(jid, status=db.FAILED, error=error,
                                     stage="failed", finished_at=time.time(), only_from=live):
                return
            resume_mod.Resume.drop_dir(self.settings, jid)
            logger.error("Job {} failed after retries: {}", jid, error)
        self._emit(jid, "failed")

    def _carry_subtitles(self, jid: str, source: Path, out: Path,
                         log_path: Path) -> List[sidecars.Carried]:
        """transcode.carry_subtitles: the source's sidecar subtitles, renamed
        for the output and put beside it (app/sidecars.py). Never fails the
        job; what happened goes to the app log and the job's log."""
        if not self.settings.transcode.carry_subtitles or not sidecars.applies_to(source):
            return []
        try:
            carried = sidecars.carry(source, out)
        except Exception as e:  # noqa: BLE001 - the encode is done; subtitles must not undo it
            logger.warning("Job {}: could not carry the subtitles of {}: {}", jid, source.name, e)
            return []
        for item in carried:
            log = logger.warning if item.status in (sidecars.KEPT, sidecars.FAILED) else logger.info
            log("Job {}: subtitle {}", jid, item.line())
        if carried:
            try:
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write("\n[subtitles] carried to the output's name:\n")
                    fh.writelines(f"[subtitles] {item.line()}\n" for item in carried)
            except OSError:
                pass
        return carried

    def _drop_carried(self, jid: str, source: Path, carried: List[sidecars.Carried]) -> None:
        """With delete_source the source is gone: its sidecars that now sit
        beside the output go too, so carrying them was a move. Only once the
        source really is gone - a failed delete keeps both."""
        if not carried or not self.settings.transcode.delete_source or source.exists():
            return
        for path in sidecars.remove_sources(carried):
            logger.info("Job {}: removed the source's subtitle {}", jid, path)

    def _postprocess(self, jid: str, source: Path) -> None:
        """Optional: delete the source after a successful encode."""
        if self.settings.transcode.delete_source:
            try:
                source.unlink()
                logger.info("Deleted source after success: {}", source)
            except OSError as e:
                logger.warning("Could not delete source {}: {}", source, e)
        # archive functionality removed - source files are kept in place
        # output already written to av1/ subdirectory

    def _emit(self, jid: str, event: str) -> None:
        if self.on_event:
            try:
                self.on_event(jid, event)
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _meta(info) -> dict:
        return {
            "display": info.display,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "codec": info.video_codec,
            "duration": info.duration,
            "size": info.size,
            "audio_count": info.audio_count,
            "is_hdr": info.is_hdr,
            "is_hlg": info.is_hlg,
            "dovi": {"present": info.dovi.present, "profile": info.dovi.profile},
        }