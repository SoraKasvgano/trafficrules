from __future__ import annotations

import unittest

from trafficrules.vlm_annotation import parse_vlm_labels


class VlmAnnotationTest(unittest.TestCase):
    def test_parse_pixel_bbox_response(self) -> None:
        labels = parse_vlm_labels(
            '{"boxes":[{"class_name":"license_plate","confidence":0.9,"bbox_xyxy":[10,20,110,60]}]}',
            classes=["license_plate"],
            width=200,
            height=100,
        )

        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0]["class_id"], 0)
        self.assertAlmostEqual(labels[0]["cx"], 0.3)
        self.assertAlmostEqual(labels[0]["cy"], 0.4)
        self.assertAlmostEqual(labels[0]["w"], 0.5)
        self.assertAlmostEqual(labels[0]["h"], 0.4)

    def test_parse_markdown_json_and_filter_confidence(self) -> None:
        labels = parse_vlm_labels(
            """```json
            {"boxes":[
              {"class_id":0,"confidence":0.1,"bbox_xyxy":[0.1,0.1,0.2,0.2]},
              {"class_id":0,"confidence":0.8,"bbox_xyxy":[0.2,0.3,0.6,0.7]}
            ]}
            ```""",
            classes=["license_plate"],
            width=100,
            height=100,
            min_confidence=0.25,
        )

        self.assertEqual(len(labels), 1)
        self.assertAlmostEqual(labels[0]["cx"], 0.4)
        self.assertAlmostEqual(labels[0]["cy"], 0.5)


if __name__ == "__main__":
    unittest.main()
