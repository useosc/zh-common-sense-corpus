"""Optional SwanLab logging with a no-op fallback.

Enabled when SWANLAB_API_KEY is set and the swanlab package is installed.
"""
from __future__ import annotations

import os


class Swan:
    def __init__(self, project: str, run: str, config: dict | None = None):
        self.ok = False
        self.s = None
        try:
            import swanlab  # noqa: F401

            key = os.environ.get("SWANLAB_API_KEY", "")
            if key:
                swanlab.login(api_key=key)
            swanlab.init(project=project, experiment_name=run, config=config or {})
            self.s = swanlab
            self.ok = True
            print(f"[swanlab] run {run} in project {project}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[swanlab] disabled: {type(e).__name__}: {e}", flush=True)

    def log(self, data: dict, step: int) -> None:
        if self.ok:
            try:
                self.s.log(data, step=step)
            except Exception:
                self.ok = False

    def finish(self) -> None:
        if self.ok:
            try:
                self.s.finish()
            except Exception:
                pass
