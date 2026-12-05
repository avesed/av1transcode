"""A job's progress, kept so that a pause, a restart or a retry goes on from where it stopped.

Owner 2026-12-03: "更细精度的暂停 ... 编码分片任务记下完成了什么没完成什么，暂停下来，可以之后继续". A 4K episode
with grain_auto is ~3.5 h: 6 min of grain analysis, 80 of denoise, 7 of scene detection, 30 of probing, 60 of shot
encodes. Before this, stopping it anywhere - a cancel, a container restart, a deploy, a shot encode that hung and
failed the job - threw all of it away.

Each optimizer job that runs has a directory <work>/resume/<job id>/:
  state.json     what the steps before the shots found: the RPU, the grain analysis, the denoised base, the shot count
  scdet.json     the scdet pass (scores, timestamps, MAFD of every frame: a few MB at 4K, so a file of its own)
  probes.jsonl   one line per probed shot, written as each finishes: its window and {crf: score}
  encoded.jsonl  one line per encoded shot: its window, CRF, file and size
  engine/        the engine's working directory (the shot encodes, enc_NNNNN.ivf, live in engine/probes/)
  *.grain_base_* the denoised base the job built itself, built here so the startup sweep of the work root leaves it
                 alone. A base denoised ahead (app/prefetch.py) stays in the work root where the prefetch built it -
                 the scene detection done ahead on it is keyed by its path (moving it cost E06 a 7 min scdet rerun,
                 12-03) - and is only recorded in state.json: kept_bases() spares it at startup, and it goes with
                 the directory

What is lost on a stop is only what was in flight: the shots being probed or encoded at that moment, a denoise not
yet finished (the grain service writes it as one file and cannot resume it), and the steps after the shot encodes
(concatenation, mux, verification, grain synthesis: minutes), which always run again.

A result is used again only if it still fits: the whole directory goes when the source or anything that shapes the
encode has changed (fingerprint: the source's path, size and mtime, the preset's video parameters, the optimizer,
grain and Dolby Vision settings, FORMAT), and a shot's probes or encode only when that shot still spans the same
frames - and, for an encode, gets the same CRF. So a deploy in between (the point of a pause) keeps it all unless it
changes what the steps make; bump FORMAT when it does.

The directory goes when the job is done, cancelled or has failed for good (TranscodeManager), and at startup for
every job that is not pending (sweep).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from loguru import logger

# Bump when what is kept here changes meaning while the fingerprint's inputs stay the same.
FORMAT = 1


def root(settings) -> Path:
    return Path(settings.dirs.work) / "resume"


def dir_of(settings, jid: str) -> Path:
    return root(settings) / jid


# settings that say how fast or where the work runs, or what the steps after the shot encodes do (which always run
# again), not what a kept step made: changing one during a pause keeps the progress
_SCHEDULING = {
    "optimizer": {"probe_cpu_charge", "probe_shared_reads", "vmaf_threads", "probe_workers", "encode_workers", "encode_threads",
                  "vmaf_sycl_workers", "gpu_vram_budget_mb", "gpu_watch", "gpu_watch_kernel_log", "gpu_watch_test_s",
                  "probe_dataset", "keep_probes", "verify_shots", "drop_empty_subtitles", "ass_srt_companion"},
    "grain": {"url", "timeout_hours", "keep_intermediate"},
}


def fingerprint(settings, source: Path, plan) -> Optional[str]:
    """What the kept progress was made for; None when the source cannot be read (nothing is kept then)."""
    try:
        st = os.stat(source)
    except OSError:
        return None
    video = getattr(plan, "params", None) or settings.transcode.video
    t = settings.transcode
    blob = json.dumps([FORMAT, os.path.realpath(source), st.st_size, st.st_mtime_ns,
                       video.model_dump(mode="json"),
                       t.optimizer.model_dump(mode="json", exclude=_SCHEDULING["optimizer"]),
                       t.grain.model_dump(mode="json", exclude=_SCHEDULING["grain"]), t.dovi.model_dump(mode="json"),
                       bool(getattr(plan, "p5", False))], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


class Resume:
    """One job's kept progress. Thread-safe: probe and encode workers record from their own threads."""

    def __init__(self, settings, jid: str, fp: str) -> None:
        self.settings, self.jid, self.fp = settings, jid, fp
        self.dir = dir_of(settings, jid)
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {}
        self.resumed = False                  # whether anything was found to go on from

    @classmethod
    def open(cls, settings, jid: str, source: Path, plan) -> Optional["Resume"]:
        """The job's kept progress, or a fresh directory for it; None when nothing can be kept (the source cannot
        be read, or the work directory cannot be written)."""
        fp = fingerprint(settings, source, plan)
        if fp is None:
            return None
        r = cls(settings, jid, fp)
        try:
            state = json.loads((r.dir / "state.json").read_text())
        except FileNotFoundError:
            state = None
        except (OSError, ValueError):
            state = {}
        if state is not None and (not isinstance(state, dict) or state.get("fingerprint") != fp):
            logger.info("resume: the progress kept for job {} was made for another source file or other settings; "
                        "starting over", jid)
            _remove(settings, r.dir)
            state = None
        try:
            r.dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.warning("resume: cannot keep the progress of job {} ({}); it starts over if stopped", jid, e)
            return None
        if state is None:
            r._state = {"fingerprint": fp, "created": time.time()}
            r._write()
        else:
            r._state = state
            r.resumed = bool(set(state) - {"fingerprint", "created", "updated"}) or bool(r.probes()) \
                or bool(r.encoded())
        return r

    # ---- the steps before the shots ----
    def get(self, key: str) -> Any:
        with self._lock:
            return self._state.get(key)

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._state[key] = value
            self._write()

    def _write(self) -> None:
        self._state["updated"] = time.time()
        tmp = self.dir / f"state.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(self._state, default=str))
        os.replace(tmp, self.dir / "state.json")

    def save(self, name: str, obj: Any) -> None:
        """A large result in a file of its own (state.json is read on every queue page poll)."""
        tmp = self.dir / f"{name}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(obj, default=str))
        os.replace(tmp, self.dir / name)

    def load(self, name: str) -> Any:
        try:
            return json.loads((self.dir / name).read_text())
        except (OSError, ValueError):
            return None

    def engine_dir(self) -> Path:
        d = self.dir / "engine"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- per shot ----
    def _append(self, name: str, rec: dict) -> None:
        line = json.dumps(rec, default=str) + "\n"
        with self._lock:
            with open(self.dir / name, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def _read(self, name: str) -> Dict[int, dict]:
        """idx -> its last whole line (a line cut short by a kill is skipped)."""
        out: Dict[int, dict] = {}
        try:
            with open(self.dir / name, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                        out[int(rec["idx"])] = rec
                    except (ValueError, KeyError, TypeError):
                        continue
        except FileNotFoundError:
            pass
        return out

    def add_probe(self, idx: int, s0: int, s1: int, scores: Dict[int, Optional[float]], **extra: Any) -> None:
        self._append("probes.jsonl", {"idx": idx, "s0": s0, "s1": s1,
                                      "scores": {str(c): s for c, s in scores.items()}, **extra})

    def probes(self) -> Dict[int, dict]:
        return self._read("probes.jsonl")

    def probes_for(self, shots: List[tuple]) -> Dict[int, dict]:
        """The kept probes of the shots that still span the same frames, scores keyed by int CRF again."""
        out: Dict[int, dict] = {}
        for idx, rec in self.probes().items():
            if 0 <= idx < len(shots) and (rec.get("s0"), rec.get("s1")) == tuple(shots[idx]):
                try:
                    rec = dict(rec, scores={int(c): (None if s is None else float(s))
                                            for c, s in rec["scores"].items()})
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                out[idx] = rec
        return out

    def add_encoded(self, idx: int, s0: int, s1: int, crf: float, path: Path) -> None:
        self._append("encoded.jsonl", {"idx": idx, "s0": s0, "s1": s1, "crf": crf, "path": str(path),
                                       "bytes": path.stat().st_size})

    def encoded(self) -> Dict[int, dict]:
        return self._read("encoded.jsonl")

    def encoded_for(self, shots: List[tuple], chosen: Dict[int, float], default_crf: float) -> Dict[int, Path]:
        """The kept shot encodes still good for this encode: same frames, same CRF, the file as it was written."""
        out: Dict[int, Path] = {}
        for idx, rec in self.encoded().items():
            if not 0 <= idx < len(shots) or (rec.get("s0"), rec.get("s1")) != tuple(shots[idx]):
                continue
            try:
                if abs(float(rec["crf"]) - float(chosen.get(idx, default_crf))) > 1e-9:
                    continue
                p = Path(rec["path"])
                if p.parent.resolve() != (self.dir / "engine" / "probes").resolve() or \
                        p.stat().st_size != int(rec["bytes"]):
                    continue
            except (KeyError, TypeError, ValueError, OSError):
                continue
            out[idx] = p
        return out

    def drop(self) -> None:
        _remove(self.settings, self.dir)

    @staticmethod
    def drop_dir(settings, jid: str) -> None:
        """The job's kept progress goes (done, cancelled, failed for good)."""
        _remove(settings, dir_of(settings, jid))


def _external_base(settings, d: Path) -> Optional[Path]:
    """The base denoised ahead that the job in d took: in the work root, recorded in its state.json."""
    try:
        state = json.loads((d / "state.json").read_text())
        base = Path((state.get("grain_denoise") or {}).get("base") or "")
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    if base.name and base.parent == Path(settings.dirs.work) and ".grain_base_" in base.name:
        return base
    return None


def _remove(settings, d: Path) -> None:
    """A job's kept progress goes, with the base denoised ahead it took (which lives outside the directory)."""
    base = _external_base(settings, d)
    if base is not None:
        try:
            base.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning("resume: could not remove {}: {}", base, e)
    shutil.rmtree(d, ignore_errors=True)


def kept_bases(settings) -> set:
    """The bases denoised ahead that a job's kept progress holds: the startup sweep of the work directory
    (transcoder.sweep_stale_work) leaves them alone; sweep() below removes those of jobs no longer waiting."""
    d = root(settings)
    out: set = set()
    if d.is_dir():
        for p in d.iterdir():
            base = _external_base(settings, p) if p.is_dir() else None
            if base is not None:
                out.add(base)
    return out


def summary(settings, jid: str) -> Optional[Dict[str, Any]]:
    """What a pending job has kept, for the queue page: None when nothing."""
    d = dir_of(settings, jid)
    if not d.is_dir():
        return None
    try:
        state = json.loads((d / "state.json").read_text())
    except (OSError, ValueError):
        state = {}

    def lines(name: str) -> int:
        try:
            with open(d / name, encoding="utf-8") as fh:
                return len({json.loads(x).get("idx") for x in fh if x.strip().endswith("}")})
        except (OSError, ValueError):
            return 0
    out = {"analysed": state.get("grain_analyse") is not None,
           "denoised": bool((state.get("grain_denoise") or {}).get("base")),
           "shots": state.get("shots"), "probed": lines("probes.jsonl"), "encoded": lines("encoded.jsonl"),
           "updated": state.get("updated")}
    if not any((out["analysed"], out["denoised"], out["shots"], out["probed"], out["encoded"])):
        return None
    return out


def sweep(settings, keep: Iterable[str]) -> int:
    """At startup: drop the kept progress of every job not in keep (the pending ones). -> how many went."""
    d = root(settings)
    if not d.is_dir():
        return 0
    keep = set(keep)
    n = 0
    for p in d.iterdir():
        if p.is_dir() and p.name not in keep:
            _remove(settings, p)
            n += 1
    if n:
        logger.info("resume: dropped the kept progress of {} job(s) that are no longer waiting", n)
    return n
