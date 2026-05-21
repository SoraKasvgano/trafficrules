from __future__ import annotations

import unittest

from trafficrules.dataset_tools import _bbox_to_yolo_label


class DatasetToolsTest(unittest.TestCase):
    def test_bbox_to_yolo_label(self) -> None:
        label = _bbox_to_yolo_label((10, 20, 30, 60), width=100, height=100)
        self.assertEqual(label, "0 0.200000 0.400000 0.200000 0.400000\n")


if __name__ == "__main__":
    unittest.main()

