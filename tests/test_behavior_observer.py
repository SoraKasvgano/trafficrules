from __future__ import annotations

import unittest

from trafficrules.behavior_observer import RoadScene, RoadSceneObserver
from trafficrules.road_geometry import LineSegment, Point
from trafficrules.vision import Detection, FrameAnalysis


class BehaviorObserverTest(unittest.TestCase):
    def test_crossing_solid_line_observation(self) -> None:
        observer = RoadSceneObserver(
            RoadScene(
                solid_lines=[LineSegment(Point(50, 0), Point(50, 100), label="solid")]
            )
        )

        observer.update(
            FrameAnalysis(
                frame_index=1,
                timestamp_ms=1000,
                detections=[Detection("car", 0.9, (10, 10, 40, 50), track_id=1)],
            )
        )
        analysis = observer.update(
            FrameAnalysis(
                frame_index=2,
                timestamp_ms=1040,
                detections=[Detection("car", 0.9, (55, 10, 85, 50), track_id=1)],
            )
        )

        observations = analysis.detections[0].attributes["observations"]
        self.assertTrue(observations["crossed_solid_line"]["active"])

    def test_red_light_stop_line_observation(self) -> None:
        observer = RoadSceneObserver(
            RoadScene(
                stop_lines=[LineSegment(Point(0, 50), Point(100, 50), label="stop")],
                red_light_active=True,
            )
        )

        observer.update(
            FrameAnalysis(
                frame_index=1,
                timestamp_ms=1000,
                detections=[Detection("car", 0.9, (20, 0, 40, 30), track_id=1)],
            )
        )
        analysis = observer.update(
            FrameAnalysis(
                frame_index=2,
                timestamp_ms=1040,
                detections=[Detection("car", 0.9, (20, 40, 40, 70), track_id=1)],
            )
        )

        observations = analysis.detections[0].attributes["observations"]
        self.assertTrue(observations["red_light_crossing"]["active"])

    def test_wrong_way_observation(self) -> None:
        observer = RoadSceneObserver(RoadScene(expected_traffic_vector=(0, 1)))

        observer.update(
            FrameAnalysis(
                frame_index=1,
                timestamp_ms=1000,
                detections=[Detection("car", 0.9, (20, 50, 40, 80), track_id=1)],
            )
        )
        analysis = observer.update(
            FrameAnalysis(
                frame_index=2,
                timestamp_ms=1040,
                detections=[Detection("car", 0.9, (20, 10, 40, 40), track_id=1)],
            )
        )

        observations = analysis.detections[0].attributes["observations"]
        self.assertTrue(observations["wrong_way"]["active"])

    def test_dynamic_lane_line_detection_updates_scene(self) -> None:
        observer = RoadSceneObserver(RoadScene())

        observer.update(
            FrameAnalysis(
                frame_index=1,
                timestamp_ms=1000,
                detections=[
                    Detection("car", 0.9, (10, 10, 40, 50), track_id=1),
                    Detection("lane_line", 0.8, (48, 0, 52, 100)),
                ],
            )
        )
        analysis = observer.update(
            FrameAnalysis(
                frame_index=2,
                timestamp_ms=1040,
                detections=[
                    Detection("car", 0.9, (55, 10, 85, 50), track_id=1),
                    Detection("lane_line", 0.8, (48, 0, 52, 100)),
                ],
            )
        )

        observations = analysis.detections[0].attributes["observations"]
        self.assertTrue(observations["crossed_solid_line"]["active"])
        self.assertEqual(analysis.observations["road_scene"]["solid_lines"][0]["label"], "lane_line")

    def test_dynamic_stop_line_and_red_light_detection(self) -> None:
        observer = RoadSceneObserver(RoadScene())

        observer.update(
            FrameAnalysis(
                frame_index=1,
                timestamp_ms=1000,
                detections=[
                    Detection("car", 0.9, (20, 0, 40, 30), track_id=1),
                    Detection("stop_line", 0.9, (0, 48, 100, 52)),
                    Detection("traffic_light_red", 0.95, (80, 0, 100, 30)),
                ],
            )
        )
        analysis = observer.update(
            FrameAnalysis(
                frame_index=2,
                timestamp_ms=1040,
                detections=[
                    Detection("car", 0.9, (20, 40, 40, 70), track_id=1),
                    Detection("stop_line", 0.9, (0, 48, 100, 52)),
                    Detection("traffic_light_red", 0.95, (80, 0, 100, 30)),
                ],
            )
        )

        observations = analysis.detections[0].attributes["observations"]
        self.assertTrue(observations["red_light_crossing"]["active"])
        self.assertTrue(analysis.observations["road_scene"]["red_light_active"])

    def test_traffic_sign_kind_is_recorded(self) -> None:
        observer = RoadSceneObserver(RoadScene())

        analysis = observer.update(
            FrameAnalysis(
                frame_index=1,
                timestamp_ms=1000,
                detections=[
                    Detection(
                        "traffic_sign_speed_limit",
                        0.82,
                        (10, 10, 30, 30),
                        attributes={"original_label": "pl40"},
                    )
                ],
            )
        )

        sign = analysis.observations["road_scene"]["traffic_signs"][0]
        self.assertEqual(sign["kind"], "speed_limit")
        self.assertEqual(sign["original_label"], "pl40")

    def test_non_red_traffic_light_clears_red_state(self) -> None:
        observer = RoadSceneObserver(RoadScene(red_light_active=True))

        analysis = observer.update(
            FrameAnalysis(
                frame_index=1,
                timestamp_ms=1000,
                detections=[Detection("traffic_light_green", 0.9, (10, 10, 30, 30))],
            )
        )

        self.assertFalse(analysis.observations["road_scene"]["red_light_active"])


if __name__ == "__main__":
    unittest.main()
