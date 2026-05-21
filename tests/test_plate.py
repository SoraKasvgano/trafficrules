from __future__ import annotations

import unittest

from trafficrules.plate import _parse_hyperlpr_result


class PlateTest(unittest.TestCase):
    def test_parse_tuple_hyperlpr_result(self) -> None:
        text, confidence, bbox = _parse_hyperlpr_result(("粤B12345", 0.91, [1, 2, 3, 4]))
        self.assertEqual(text, "粤B12345")
        self.assertEqual(confidence, 0.91)
        self.assertEqual(bbox, (1.0, 2.0, 3.0, 4.0))

    def test_parse_hyperlpr3_list_result_with_plate_type(self) -> None:
        text, confidence, bbox = _parse_hyperlpr_result(["粤M1S00S", 0.54, 0, [550, 566, 700, 622]])
        self.assertEqual(text, "粤M1S00S")
        self.assertEqual(confidence, 0.54)
        self.assertEqual(bbox, (550.0, 566.0, 700.0, 622.0))

    def test_parse_dict_hyperlpr_result(self) -> None:
        text, confidence, bbox = _parse_hyperlpr_result({"code": "京A12345", "conf": 0.88, "box": [5, 6, 7, 8]})
        self.assertEqual(text, "京A12345")
        self.assertEqual(confidence, 0.88)
        self.assertEqual(bbox, (5.0, 6.0, 7.0, 8.0))


if __name__ == "__main__":
    unittest.main()
