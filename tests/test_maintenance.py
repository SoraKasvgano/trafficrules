from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from trafficrules.maintenance import EventMaintenance


class MaintenanceTest(unittest.TestCase):
    def test_prune_plan_finds_old_event_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_event = root / "2000-01-01" / "EVT_old_TEST"
            old_event.mkdir(parents=True)
            (old_event / "meta.json").write_text("{}", encoding="utf-8")

            maintenance = EventMaintenance(root)
            plan = maintenance.prune(retention_days=30, min_free_gb=0, confirm=False)
            self.assertEqual(plan.candidates, [old_event])
            self.assertTrue(old_event.exists())

            maintenance.prune(retention_days=30, min_free_gb=0, confirm=True)
            self.assertFalse(old_event.exists())


if __name__ == "__main__":
    unittest.main()
