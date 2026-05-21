from __future__ import annotations

import tempfile
import unittest
import zipfile

from trafficrules.event_archive import EventArchive
from trafficrules.pipeline import TrafficRulesPipeline
from trafficrules.review import EventStore
from trafficrules.violation_catalog import ViolationCatalog


class ReviewStoreTest(unittest.TestCase):
    def test_list_and_update_event(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = TrafficRulesPipeline(catalog, EventArchive(temp_dir))
            result = pipeline.create_manual_event(
                plate="TEST123",
                behavior_tags=["crossing_solid_line"],
            )

            store = EventStore(temp_dir)
            records = store.list_events(plate="TEST")
            self.assertEqual(len(records), 1)
            date_part = store.relative_event_dir(result.event_dir).split("/")[0]
            self.assertEqual(len(store.list_events(date=date_part)), 1)
            self.assertEqual(store.list_events(date="1999-01-01"), [])

            relative_dir = store.relative_event_dir(result.event_dir)
            updated = store.update_event(
                relative_dir=relative_dir,
                plate="TEST999",
                review_status="confirmed",
                notes="人工复核通过",
                behaviors_json='[{"tag": "crossing_solid_line", "label": "压实线", "confidence": 0.9}]',
            )

            self.assertEqual(updated.metadata["plate"], "TEST999")
            self.assertEqual(updated.metadata["review_status"], "confirmed")
            self.assertEqual(updated.metadata["behaviors"][0]["tag"], "crossing_solid_line")

            output_zip = store.export_event(relative_dir, f"{temp_dir}/export.zip")
            self.assertTrue(output_zip.is_file())
            with zipfile.ZipFile(output_zip, "r") as archive:
                self.assertIn("meta.json", archive.namelist())


if __name__ == "__main__":
    unittest.main()
