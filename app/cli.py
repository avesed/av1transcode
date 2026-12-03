from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import typer
from loguru import logger

from app import db
from app.config import Settings, load_settings

app = typer.Typer(help="AV1 auto-transcoding archive system (Python scheduler + frontend)")


def _build_manager(settings: Settings):
    from app.queue import TranscodeManager

    store = db.JobStore(settings)
    manager = TranscodeManager(settings, store)
    return manager, store


@app.command()
def run(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="config.yaml path"),
    no_watch: bool = typer.Option(False, "--no-watch", help="disable directory watching"),
    no_web: bool = typer.Option(False, "--no-web", help="disable API server"),
) -> None:
    """Run the full scheduler: watcher + workers (+ web server by default)."""
    settings = load_settings(config)
    from app.logger import setup_logging, cleanup_old_job_logs

    setup_logging(settings)
    settings.ensure_dirs()

    from app.queue import TranscodeManager

    store = db.JobStore(settings)
    manager = TranscodeManager(settings, store)

    # Reclaim what a killed process could not: this runs before manager.start(),
    # so every temp tree still on disk belongs to a job that is already over.
    from app.transcoder import sweep_stale_work

    try:
        n = sweep_stale_work(settings)
        if n:
            logger.info("Reclaimed {} stale work file(s)/dir(s) from {}",
                        n, settings.dirs.work)
    except OSError as e:
        logger.warning("stale work sweep failed: {}", e)

    # prune old job logs at startup and periodically
    try:
        n = cleanup_old_job_logs(settings)
        if n:
            logger.info("Cleaned up {} old job log(s)", n)
    except Exception:  # noqa: BLE001
        logger.debug("job log cleanup failed", exc_info=True)

    def _log_cleanup_loop() -> None:
        while True:
            time.sleep(6 * 3600)
            try:
                n = cleanup_old_job_logs(settings)
                if n:
                    logger.info("Cleaned up {} old job log(s)", n)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=_log_cleanup_loop, daemon=True).start()

    if settings.watcher.enabled and not no_watch:
        from app.watcher import FileWatcher

        # enqueue_new_file, not enqueue_file: the watcher must not re-submit a
        # file this system has already handled. See TranscodeManager.
        watcher = FileWatcher(settings, manager.enqueue_new_file)
        watcher.start()
    else:
        watcher = None
        logger.info("Watcher disabled")

    from app import gpuwatch
    gpuwatch.start(settings)          # before the first job: every GPU entry point asks it (see app/gpuwatch.py)
    manager.start()

    if settings.web.enabled and not no_web:
        import uvicorn
        from app.api import create_app

        web_app = create_app(settings, store, manager)
        logger.info("Starting web UI on http://{}:{}", settings.web.host, settings.web.port)
        try:
            uvicorn.run(web_app, host=settings.web.host, port=settings.web.port,
                        log_level="warning")
        except KeyboardInterrupt:
            pass
        finally:
            manager.stop()
            if watcher:
                watcher.stop()
    else:
        logger.info("Running headless (no web UI). Ctrl-C to stop.")
        try:
            import time as _t
            while True:
                _t.sleep(2)
        except KeyboardInterrupt:
            pass
        finally:
            manager.stop()
            if watcher:
                watcher.stop()


@app.command()
def scan(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    preset: str = typer.Option("", help="preset name to use"),
) -> None:
    """Enqueue every video in the input dir that has never had a job.

    The same rule as the watcher (enqueue_new_file): a file with any job in
    the history - done, failed, skipped, cancelled - was a decision, and
    `process FILE` is how to submit it again. scan used to enqueue every file
    not currently in flight, so each run re-queued the whole library, and it
    walked into <input>/av1/ and queued the outputs (skipped as AV1)."""
    settings = load_settings(config)
    settings.ensure_dirs()
    store = db.JobStore(settings)
    from app.queue import TranscodeManager
    from app.watcher import input_videos

    manager = TranscodeManager(settings, store)
    n = known = 0
    for p in input_videos(settings):
        if store.has_job(str(p)):
            known += 1
            continue
        if manager.enqueue_file(str(p), preset=preset):
            n += 1
    typer.echo(f"Enqueued {n} new file(s); {known} already have a job "
               f"(resubmit one with: {sys.argv[0]} process FILE).")


def _parse_custom(items: Optional[List[str]]) -> dict:
    """Parse --custom key=value pairs into an overrides dict for VideoParams."""
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            typer.echo(f"warning: ignoring --custom '{item}' (expected key=value)")
            continue
        key, _, val = item.partition("=")
        key = key.strip()
        val = val.strip()
        if key in ("crf", "preset", "film_grain", "luminance_qp_bias", "passes", "keyint",
                   "extra_split_sec", "min_scene_len", "tune",
                   "probes", "probing_rate", "vmaf_threads"):
            out[key] = int(val)
        elif key in ("film_grain_denoise",):
            out[key] = val.lower() in ("1", "true", "yes", "on")
        else:
            out[key] = val
    return out


@app.command()
def process(
    file: str = typer.Argument(..., help="path to a video file"),
    preset: str = typer.Option("", "-p", "--preset"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    single: bool = typer.Option(False, "-s", "--single", help="process synchronously in foreground"),
    custom: Optional[List[str]] = typer.Option(
        None, "--custom", help="override VideoParams, repeatable: --custom crf=24 --custom preset=3"),
) -> None:
    """Submit one file for processing (or run it synchronously with --single)."""
    settings = load_settings(config)
    settings.ensure_dirs()

    from app.queue import TranscodeManager

    store = db.JobStore(settings)
    manager = TranscodeManager(settings, store)
    overrides = _parse_custom(custom)
    if single:
        jid = manager.enqueue_file(file, preset=preset, overrides=overrides)
        if not jid:
            typer.echo(f"Nothing submitted: {file} does not exist, or holds no video files.")
            raise typer.Exit(1)
        manager._process(jid)
    else:
        # Enqueue only. The `run` service's workers poll the shared DB and pick
        # it up. manager.start() here used to reset every running/analyzing job
        # of that service to pending (reset_interrupted is for a service that
        # restarts, not for a second process), and its daemon workers died with
        # this command - a job one of them had claimed stayed "analyzing".
        existing = store.find_active(str(Path(file)))
        if existing:
            typer.echo(f"Already queued or running as job {existing}; nothing submitted.")
            return
        jid = manager.enqueue_file(file, preset=preset, overrides=overrides)
        if not jid:
            typer.echo(f"Nothing submitted: {file} does not exist, or holds no video files.")
            raise typer.Exit(1)
        typer.echo(f"Submitted job {jid}; the running service picks it up "
                   f"(start one with: {sys.argv[0]} run). Check with: {sys.argv[0]} status")


@app.command()
def status(config: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    """Show job summary."""
    settings = load_settings(config)
    store = db.JobStore(settings)
    counts = store.count_by_status()
    from app.queue import pause_state

    st = pause_state(settings)
    if st is not None:
        typer.echo(f"queue PAUSED since {time.strftime('%F %T', time.localtime(st.get('since') or 0))} "
                   f"(by {st.get('by') or '?'}): `resume` to go on")
    for s, c in counts.items():
        typer.echo(f"{s}: {c}")
    typer.echo("")
    for j in store.list(status=None, limit=15):
        pct = round(float(j["progress"] or 0))
        print(f"  {j['id'][:8]} {j['status']:<9} {pct:>3}%  {Path(j['source']).name}")


@app.command()
def cancel(
    job_id: Optional[str] = typer.Argument(None, help="job id, or omit to cancel all pending"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    settings = load_settings(config)
    manager, store = _build_manager(settings)
    if not job_id:
        typer.echo(f"Cancelled {manager.cancel()} queued job(s).")
        return
    # `status` prints the first 8 characters of an id; accept those
    if not store.get(job_id):
        ids = store.ids_with_prefix(job_id)
        if len(ids) != 1:
            typer.echo(f"No job with id {job_id}." if not ids else f"{job_id} matches more than one job.")
            raise typer.Exit(1)
        job_id = ids[0]
    if not manager.cancel(job_id):
        job = store.get(job_id) or {}
        typer.echo(f"Job {job_id} has already finished ({job.get('status')}); nothing to cancel.")
        raise typer.Exit(1)
    job = store.get(job_id) or {}
    if job.get("status") == db.RUNNING:
        # this process cannot stop the encode itself: the `run` service
        # reads stage=cancelling at its next check (at most a second or so)
        typer.echo(f"Cancel requested for running job {job_id}; the service stops it at its next check.")
    else:
        typer.echo(f"Cancelled job {job_id}.")


@app.command()
def pause(
    now: bool = typer.Option(False, "--now", help="stop the running job now and keep its progress"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Pause the queue: the running job finishes, no new one starts (kept across restarts). With --now the
    running job stops at once and goes on from where it stopped once the queue is resumed."""
    from app.queue import pause_running_now, set_paused

    settings = load_settings(config)
    st = set_paused(settings, True, "cli")
    since = time.strftime('%F %T', time.localtime(st['since']))
    if not now:
        typer.echo(f"Queue paused since {since}; the running job finishes. `resume` to go on.")
        return
    store = db.JobStore(settings)
    try:
        jids = pause_running_now(store)
    finally:
        store.close()
    # the service running the job reads stage=pausing within a second and stops it
    typer.echo(f"Queue paused since {since}; asked {len(jids)} running job(s) to stop now and keep their progress"
               f"{': ' + ', '.join(j[:8] for j in jids) if jids else ''}. `resume` to go on.")


@app.command()
def resume(config: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    """Resume a paused queue."""
    from app.queue import set_paused

    set_paused(load_settings(config), False)
    typer.echo("Queue resumed.")


@app.command()
def retag(
    paths: List[Path] = typer.Argument(..., help="finished .mkv files, or directories to search"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Write an existing output's header again, the way a new encode's is.

    What finish_metadata writes, for files made before it did: the video
    track's default flag, bit depth, chroma subsampling and siting, colour
    description, and the HDR10 metadata the AV1 bitstream actually carries in
    place of a configured default; and the release groups' signatures taken
    out of the title, tags, track names and attachments. Header only, in
    place, and only on files whose video is AV1 - a directory can hold sources
    too. Without the source there is no language, chapters or tags to take
    back."""
    from app.analyzer import analyze
    from app.transcoder import finish_metadata

    settings = load_settings(config)
    files: List[Path] = []
    for p in paths:
        if p.is_dir():
            files += sorted(p.rglob("*.mkv"))
        elif p.is_file():
            files.append(p)
        else:
            typer.echo(f"not found: {p}", err=True)
    failed = 0
    for f in files:
        info = analyze(settings, str(f))
        if info is None or not info.is_av1:
            typer.echo(f"skipped (not AV1): {f}")
            continue
        if finish_metadata(settings, f):
            typer.echo(f"retagged {f}")
        else:
            failed += 1
            typer.echo(f"FAILED (see the log): {f}", err=True)
    if failed:
        raise typer.Exit(1)


@app.command()
def presets(config: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    """Show current encode presets."""
    settings = load_settings(config)
    for name, v in settings.transcode.presets.items():
        print(f"[{name}]")
        print("  crf={} preset={} film_grain={} passes={}".format(
            v.crf, v.preset, v.film_grain, v.passes))
        if v.additional_video_params:
            print(f"  extra: {v.additional_video_params}")


@app.command()
def check(config: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    """Verify all required tools are present."""
    settings = load_settings(config)
    import shutil

    ok = True
    for tool, bin in settings.tools.model_dump().items():
        found = shutil.which(bin)
        if found:
            print(f"  [ok] {tool}: {found}")
        else:
            print(f"  [MISSING] {tool}: {bin}")
            ok = False
    if not ok:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()