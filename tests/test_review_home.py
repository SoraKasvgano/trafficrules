from __future__ import annotations

import tempfile
import unittest

from trafficrules.event_archive import EventArchive
from trafficrules.pipeline import TrafficRulesPipeline
from trafficrules.review import EventStore, ReviewHandler
from trafficrules.violation_catalog import ViolationCatalog


class ReviewHomeTest(unittest.TestCase):
    def test_render_home_includes_summary_and_recent_link(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = TrafficRulesPipeline(catalog, EventArchive(temp_dir))
            result = pipeline.create_manual_event(plate="TEST123", behavior_tags=["crossing_solid_line"])
            store = EventStore(temp_dir)

            class Handler(ReviewHandler):
                pass

            Handler.store = store
            handler = object.__new__(Handler)
            html_text = Handler._render_home(handler, {})

            self.assertIn("复核首页", html_text)
            self.assertIn("最近事件", html_text)
            self.assertIn("TEST123", html_text)
            self.assertIn(store.relative_event_dir(result.event_dir), html_text)


if __name__ == "__main__":
    unittest.main()
