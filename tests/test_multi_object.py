from __future__ import annotations

import unittest

from trafficrules.multi_object import MultiVehicleEventManager
from trafficrules.violation_catalog import ViolationCatalog
from trafficrules.vision import Detection, FrameAnalysis


class MultiObjectTest(unittest.TestCase):
    def test_multiple_tracks_emit_independent_events(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")
        manager = MultiVehicleEventManager(catalog=catalog, event_cooldown_seconds=10)

        analysis = FrameAnalysis(
            frame_index=100,
            timestamp_ms=5000,
            detections=[
                Detection(
                    label="car",
                    confidence=0.9,
                    bbox_xyxy=(10, 20, 100, 160),
                    track_id=1,
                    attributes={
                        "plate": "TEST001",
                        "plate_confidence": 0.88,
                        "observations": {
                            "crossed_solid_line": {"active": True, "confidence": 0.83}
                        },
                    },
                ),
                Detection(
                    label="car",
                    confidence=0.92,
                    bbox_xyxy=(220, 30, 330, 180),
                    track_id=2,
                    attributes={
                        "plate": "TEST002",
                        "plate_confidence": 0.91,
                        "observations": {
                            "unsafe_lane_change": {"active": True, "confidence": 0.77}
                        },
                    },
                ),
            ],
        )

        events = manager.update(analysis)

        self.assertEqual({event.track_id for event in events}, {1, 2})
        by_track = {event.track_id: event for event in events}
        self.assertEqual(by_track[1].plate, "TEST001")
        self.assertEqual(by_track[2].plate, "TEST002")
        self.assertEqual({code.code for code in by_track[1].violation_codes}, {"1230"})
        self.assertEqual({code.code for code in by_track[2].violation_codes}, {"1043"})

    def test_event_cooldown_prevents_duplicate_same_track(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")
        manager = MultiVehicleEventManager(catalog=catalog, event_cooldown_seconds=10)

        first = FrameAnalysis(
            frame_index=1,
            timestamp_ms=1000,
            detections=[
                Detection(
                    label="car",
                    confidence=0.9,
                    bbox_xyxy=(0, 0, 100, 100),
                    track_id=7,
                    attributes={
                        "observations": {
                            "crossed_solid_line": {"active": True, "confidence": 0.9}
                        }
                    },
                )
            ],
        )
        second = FrameAnalysis(
            frame_index=2,
            timestamp_ms=2000,
            detections=[
                Detection(
                    label="car",
                    confidence=0.9,
                    bbox_xyxy=(1, 1, 101, 101),
                    track_id=7,
                    attributes={
                        "observations": {
                            "crossed_solid_line": {"active": True, "confidence": 0.9}
                        }
                    },
                )
            ],
        )

        self.assertEqual(len(manager.update(first)), 1)
        self.assertEqual(manager.update(second), [])


if __name__ == "__main__":
    unittest.main()

