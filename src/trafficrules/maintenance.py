from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PrunePlan:
    candidates: list[Path]
    free_gb: float
    required_free_gb: float


class EventMaintenance:
    def __init__(self, root: str | Path = "events") -> None:
        self.root = Path(root)

    def plan_prune(self, retention_days: int, min_free_gb: float) -> PrunePlan:
        candidates: list[Path] = []
        if self.root.exists():
            cutoff = datetime.now().date() - timedelta(days=retention_days)
            for date_dir in sorted(item for item in self.root.iterdir() if item.is_dir()):
                try:
                    date_value = datetime.strptime(date_dir.name, "%Y-%m-%d").date()
                except ValueError:
                    continue
                if date_value < cutoff:
                    candidates.extend(sorted(item for item in date_dir.iterdir() if item.is_dir()))

        usage = shutil.disk_usage(self.root if self.root.exists() else self.root.parent)
        free_gb = usage.free / (1024**3)
        return PrunePlan(candidates=candidates, free_gb=free_gb, required_free_gb=min_free_gb)

    def prune(self, retention_days: int, min_free_gb: float, confirm: bool = False) -> PrunePlan:
        plan = self.plan_prune(retention_days, min_free_gb)
        if not confirm:
            return plan

        for event_dir in plan.candidates:
            resolved = event_dir.resolve()
            root = self.root.resolve()
            if not str(resolved).startswith(str(root)):
                raise PermissionError(f"拒绝删除事件目录外路径：{resolved}")
            shutil.rmtree(resolved)
        self._drop_empty_date_dirs()
        return plan

    def _drop_empty_date_dirs(self) -> None:
        if not self.root.exists():
            return
        for date_dir in self.root.iterdir():
            if date_dir.is_dir() and not any(date_dir.iterdir()):
                date_dir.rmdir()

