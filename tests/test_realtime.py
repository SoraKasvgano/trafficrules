from __future__ import annotations

import unittest

from trafficrules.multi_object import MultiVehicleEventManager
from trafficrules.behavior_observer import RoadScene, RoadSceneObserver
from trafficrules.realtime import StreamingProcessor
from trafficrules.road_geometry import LineSegment, Point
from trafficrules.video import VideoFrame
from trafficrules.violation_catalog import ViolationCatalog
from trafficrules.vision import Detection, FrameAnalysis


class FakeAnalyzer:
    def analyze(self, frame, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=[
                Detection(
                    label="car",
                    confidence=0.9,
                    bbox_xyxy=(0, 0, 100, 100),
                    attributes={
                        "observations": {
                            "crossed_solid_line": {"active": True, "confidence": 0.8}
                        }
                    },
                ),
                Detection(
                    label="car",
                    confidence=0.9,
                    bbox_xyxy=(200, 0, 300, 100),
                    attributes={
                        "observations": {
                            "unsafe_lane_change": {"active": True, "confidence": 0.8}
                        }
                    },
                ),
            ],
        )


class RealtimeTest(unittest.TestCase):
    def test_streaming_processor_runs_analyzer_once_and_emits_two_vehicle_events(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")
        processor = StreamingProcessor(
            analyzer=FakeAnalyzer(),
            event_manager=MultiVehicleEventManager(catalog=catalog),
        )

        result = processor.process_frame(VideoFrame(index=1, timestamp_ms=1000, image="frame"))

        self.assertEqual(len(result.analysis.detections), 2)
        self.assertEqual(len(result.events), 2)
        self.assertEqual({event.track_id for event in result.events}, {1, 2})

    def test_streaming_processor_can_emit_event_from_geometry_observer(self) -> None:
        class MovingAnalyzer:
            def analyze(self, frame, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
                if frame_index == 1:
                    bbox = (25, 10, 65, 50)
                else:
                    bbox = (35, 10, 75, 50)
                return FrameAnalysis(
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    detections=[Detection("car", 0.9, bbox)],
                )

        catalog = ViolationCatalog.load("data/violation_codes.json")
        processor = StreamingProcessor(
            analyzer=MovingAnalyzer(),
            event_manager=MultiVehicleEventManager(catalog=catalog),
            observers=[
                RoadSceneObserver(
                    RoadScene(solid_lines=[LineSegment(Point(50, 0), Point(50, 100))])
                )
            ],
        )

        first = processor.process_frame(VideoFrame(index=1, timestamp_ms=1000, image="frame-1"))
        second = processor.process_frame(VideoFrame(index=2, timestamp_ms=1040, image="frame-2"))

        self.assertEqual(first.events, [])
        self.assertEqual(len(second.events), 1)
        self.assertEqual(second.events[0].behaviors[0].tag, "crossing_solid_line")


if __name__ == "__main__":
    unittest.main()
