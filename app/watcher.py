"""Filesystem watcher: debounced incremental ingest when DATA_DIR changes."""

from __future__ import annotations

import logging

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from app.config import DATA_DIR
from app.ingest import schedule_reconcile_debounced

logger = logging.getLogger(__name__)


class _IngestEventHandler(FileSystemEventHandler):
    def on_any_event(self, event):
        if getattr(event, "is_synthetic", False):
            return
        schedule_reconcile_debounced()


def start_watcher() -> Observer | None:
    if not DATA_DIR.is_dir():
        logger.warning("DATA_DIR missing, file watcher not started: %s", DATA_DIR)
        return None
    obs = Observer()
    obs.schedule(_IngestEventHandler(), str(DATA_DIR.resolve()), recursive=True)
    obs.start()
    logger.info("file watcher active on %s", DATA_DIR)
    return obs


def stop_watcher(obs: Observer | None) -> None:
    if obs is None:
        return
    obs.stop()
    obs.join(timeout=5)
