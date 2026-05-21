from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from trafficrules.analysis_replay import load_analysis_replay, run_analysis_replay
from trafficrules.config import load_config
from trafficrules.violation_catalog import ViolationCatalog


ROOT = Path(__file__).resolve().parents[1]


class AnalysisReplayTest(unittest.TestCase):
    def test_load_analysis_replay(self) -> None:
        frames, model_versions = load_analysis_replay(ROOT / "samples" / "analysis_replay_multi_vehicle.json")

        self.assertEqual(len(frames), 2)
        self.assertEqual(model_versions["vehicle_detector"], "sample-detector-v0")
        self.assertEqual(frames[1].detections[0].track_id, 1)

    def test_run_analysis_replay_records_multiple_events(self) -> None:
        catalog = ViolationCatalog.load(ROOT / "data" / "violation_codes.json")
        config = load_config(ROOT / "configs" / "default.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            config.storage.events_dir = Path(temp_dir)

            result = run_analysis_replay(
                ROOT / "samples" / "analysis_replay_multi_vehicle.json",
                config=config,
                catalog=catalog,
            )

            self.assertEqual(result.frames, 2)
            self.assertEqual(len(result.event_dirs), 2)

            metadata_items = []
            for event_dir in result.event_dirs:
                with (event_dir / "meta.json").open("r", encoding="utf-8") as file:
                    metadata_items.append(json.load(file))

            plates = {item["plate"] for item in metadata_items}
            codes = {code["code"] for item in metadata_items for code in item["violation_codes"]}
            track_ids = {item["source"]["track"]["track_id"] for item in metadata_items}

            self.assertEqual(plates, {"TEST001", "TEST002"})
            self.assertEqual(codes, {"1043", "1230"})
            self.assertEqual(track_ids, {1, 2})


if __name__ == "__main__":
    unittest.main()

