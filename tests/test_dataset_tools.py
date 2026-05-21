from __future__ import annotations

import unittest

from trafficrules.dataset_tools import _bbox_to_yolo_label, parse_ccpd_filename


class DatasetToolsTest(unittest.TestCase):
    def test_bbox_to_yolo_label(self) -> None:
        label = _bbox_to_yolo_label((10, 20, 30, 60), width=100, height=100)
        self.assertEqual(label, "0 0.200000 0.400000 0.200000 0.400000\n")

    def test_parse_ccpd_filename(self) -> None:
        annotation = parse_ccpd_filename("025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-19_0_22_27_27_33_16-37-15.jpg")

        self.assertIsNotNone(annotation)
        assert annotation is not None
        self.assertEqual(annotation["bbox"], (154.0, 383.0, 386.0, 473.0))
        self.assertEqual(annotation["plate"], "粤AY339S")


if __name__ == "__main__":
    unittest.main()
