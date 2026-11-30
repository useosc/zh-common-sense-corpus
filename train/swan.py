"""Optional SwanLab logging with a no-op fallback.

Enabled when SWANLAB_API_KEY is set and the swanlab package is installed.
The run is finished on normal exit, on exceptions, and on SIGTERM/SIGINT, so
killed jobs do not leave a "running" run behind.
"""
from __future__ import annotations

import atexit
import os
import signal


class Swan:
    def __init__(self, project: str, run: str, config: dict | None = None):
        self.ok = False
        self.s = None
        self._closed = False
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
            atexit.register(self.finish)
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    signal.signal(sig, self._on_signal)
                except (ValueError, OSError):
                    pass
            print(f"[swanlab] run {run} in project {project}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[swanlab] disabled: {type(e).__name__}: {e}", flush=True)

    def _on_signal(self, signum, frame):
        self.finish()
        raise SystemExit(128 + signum)

    def log(self, data: dict, step: int) -> None:
        if self.ok and not self._closed:
            try:
                self.s.log(data, step=step)
            except Exception:
                self.ok = False

    def finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.ok:
            try:
                self.s.finish()
            except Exception:
                pass
