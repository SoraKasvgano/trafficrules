from __future__ import annotations

import unittest

from trafficrules.demo_yolo import DemoBehaviorAnalyzer
from trafficrules.plate import PlateResult
from trafficrules.vision import Detection, FrameAnalysis


class FakeAnalyzer:
    def analyze(self, frame, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=[
                Detection("car", 0.9, (0, 0, 10, 10)),
                Detection("person", 0.8, (20, 20, 30, 30)),
            ],
        )


class DemoYoloTest(unittest.TestCase):
    def test_demo_behavior_analyzer_injects_behavior_for_vehicles_only(self) -> None:
        analyzer = DemoBehaviorAnalyzer(
            base=FakeAnalyzer(),
            behavior_tags=["crossing_solid_line"],
            plate_prefix="TEST",
        )

        analysis = analyzer.analyze("frame", 1, 100)

        car = analysis.detections[0]
        person = analysis.detections[1]
        self.assertEqual(car.attributes["plate"], "TEST001")
        self.assertIn("crossed_solid_line", car.attributes["observations"])
        self.assertNotIn("observations", person.attributes)

    def test_demo_behavior_analyzer_uses_plate_reader_when_available(self) -> None:
        class FakePlateReader:
            def read_plate(self, image):
                return PlateResult("粤B12345", 0.93)

        analyzer = DemoBehaviorAnalyzer(
            base=FakeAnalyzer(),
            behavior_tags=["crossing_solid_line"],
            plate_reader=FakePlateReader(),
        )

        analysis = analyzer.analyze(_FakeImage(), 1, 100)

        self.assertEqual(analysis.detections[0].attributes["plate"], "粤B12345")
        self.assertEqual(analysis.detections[0].attributes["plate_confidence"], 0.93)


class _FakeImage:
    shape = (100, 100, 3)

    def __getitem__(self, key):
        return self


if __name__ == "__main__":
    unittest.main()
