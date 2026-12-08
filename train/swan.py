"""Optional SwanLab logging with a no-op fallback and async upload.

Enabled when SWANLAB_API_KEY is set and the swanlab package is installed.
Logging calls are queued and uploaded by a background thread so training never
blocks on the network. The run is finished on normal exit, on exceptions, and on
SIGTERM/SIGINT.
"""
from __future__ import annotations

import atexit
import os
import queue
import signal
import threading


def make_run_name(stage: str, model: str, data: str, extra: str = "") -> str:
    """Human-readable, sortable run name: stage-model-data-extra-YYYYmmdd-HHMM."""
    import time
    ts = time.strftime("%Y%m%d-%H%M")
    parts = [stage, model, data]
    if extra:
        parts.append(extra)
    parts.append(ts)
    return "-".join(p.replace(" ", "") for p in parts if p)


class Swan:
    def __init__(self, project: str, run: str, config: dict | None = None):
        self.ok = False
        self.s = None
        self._closed = False
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._thread: threading.Thread | None = None
        if not os.environ.get("SWANLAB_API_KEY"):
            print("[swanlab] disabled (no SWANLAB_API_KEY)", flush=True)
            return
        try:
            import swanlab  # noqa: F401

            key = os.environ.get("SWANLAB_API_KEY", "")
            if key:
                swanlab.login(api_key=key)
            swanlab.init(project=project, experiment_name=run, config=config or {})
            self.s = swanlab
            self.ok = True
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
            atexit.register(self.finish)
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    signal.signal(sig, self._on_signal)
                except (ValueError, OSError):
                    pass
            print(f"[swanlab] run {run} in project {project} (async)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[swanlab] disabled: {type(e).__name__}: {e}", flush=True)

    def _worker(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            data, step = item
            try:
                self.s.log(data, step=step)
            except Exception:
                pass
            finally:
                self._q.task_done()

    def _on_signal(self, signum, frame):
        self.finish()
        raise SystemExit(128 + signum)

    def log(self, data: dict, step: int) -> None:
        if self.ok and not self._closed:
            try:
                self._q.put_nowait((data, step))
            except queue.Full:
                pass  # drop metrics rather than stall training

    def finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.ok:
            try:
                self._q.put_nowait(None)
                if self._thread is not None:
                    self._thread.join(timeout=15)
                self.s.finish()
            except Exception:
                pass
