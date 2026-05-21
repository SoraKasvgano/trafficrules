from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from trafficrules.event_archive import EventArchive
from trafficrules.pipeline import TrafficRulesPipeline
from trafficrules.violation_catalog import ViolationCatalog


ROOT = Path(__file__).resolve().parents[1]


class CatalogAndArchiveTest(unittest.TestCase):
    def test_multi_behavior_matches_multiple_codes(self) -> None:
        catalog = ViolationCatalog.load(ROOT / "data" / "violation_codes.json")

        codes = catalog.match_behavior_tags(["crossing_solid_line", "unsafe_lane_change"])
        code_values = {item.code for item in codes}

        self.assertIn("1230", code_values)
        self.assertIn("1043", code_values)

    def test_pipeline_creates_event_metadata(self) -> None:
        catalog = ViolationCatalog.load(ROOT / "data" / "violation_codes.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            archive = EventArchive(temp_dir)
            pipeline = TrafficRulesPipeline(catalog, archive)

            result = pipeline.create_manual_event(
                plate="粤B12345",
                behavior_tags=["crossing_solid_line", "unsafe_lane_change"],
                plate_confidence=0.91,
            )

            self.assertTrue(result.metadata_path.is_file())
            self.assertTrue(result.hash_path.is_file())

            with result.metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            self.assertEqual(metadata["plate"], "粤B12345")
            self.assertEqual(metadata["review_status"], "pending")
            self.assertGreaterEqual(len(metadata["violation_codes"]), 2)


if __name__ == "__main__":
    unittest.main()

