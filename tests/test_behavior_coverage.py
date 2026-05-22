from __future__ import annotations

import unittest

from trafficrules.behavior_coverage import check_behavior_catalog_coverage, uncovered_behavior_tags
from trafficrules.violation_catalog import ViolationCatalog


class BehaviorCoverageTest(unittest.TestCase):
    def test_default_rule_tags_are_covered_by_seed_catalog(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")

        items = check_behavior_catalog_coverage(catalog)

        self.assertEqual(uncovered_behavior_tags(items), [])
        self.assertIn("crossing_solid_line", {item.tag for item in items})

    def test_uncovered_tag_is_reported(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")

        items = check_behavior_catalog_coverage(catalog, ["unknown_behavior_for_test"])

        self.assertEqual(uncovered_behavior_tags(items), ["unknown_behavior_for_test"])
        self.assertFalse(items[0].covered)


if __name__ == "__main__":
    unittest.main()
