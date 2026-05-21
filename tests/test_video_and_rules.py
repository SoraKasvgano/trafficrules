from __future__ import annotations

import unittest

from trafficrules.rule_engine import RuleEngine
from trafficrules.tracking import SimpleIoUTracker, iou
from trafficrules.video import VideoFrame, VideoRingBuffer, collect_manual_trigger_clip
from trafficrules.vision import Detection, FrameAnalysis


class VideoAndRulesTest(unittest.TestCase):
    def test_ring_buffer_keeps_recent_frames(self) -> None:
        buffer = VideoRingBuffer(seconds=2, fps_hint=10)
        for index in range(40):
            buffer.add(VideoFrame(index=index, timestamp_ms=index * 100, image=f"frame-{index}"))

        frames = buffer.frames()
        self.assertEqual(frames[0].timestamp_ms, 1900)
        self.assertEqual(frames[-1].timestamp_ms, 3900)

    def test_collect_manual_trigger_clip(self) -> None:
        frames = [
            VideoFrame(index=index, timestamp_ms=index * 1000, image=f"frame-{index}")
            for index in range(10)
        ]

        clip = collect_manual_trigger_clip(
            frames=frames,
            fps=1,
            trigger_second=4,
            before_seconds=2,
            after_seconds=2,
        )

        self.assertEqual([frame.index for frame in clip.frames], [2, 3, 4, 5, 6])
        self.assertEqual(clip.trigger_frame.index, 4)

    def test_rule_engine_evaluates_multiple_behaviors(self) -> None:
        analyses = [
            FrameAnalysis(
                frame_index=10,
                timestamp_ms=1000,
                observations={
                    "crossed_solid_line": {"active": True, "confidence": 0.82},
                    "unsafe_lane_change": {"active": True, "confidence": 0.74},
                },
            )
        ]

        behaviors = RuleEngine().evaluate(analyses)
        tags = {item.tag for item in behaviors}

        self.assertIn("crossing_solid_line", tags)
        self.assertIn("unsafe_lane_change", tags)

    def test_simple_tracker_keeps_track_id(self) -> None:
        self.assertGreater(iou((0, 0, 10, 10), (1, 1, 11, 11)), 0.6)
        tracker = SimpleIoUTracker(min_iou=0.3)
        first = tracker.update([Detection("car", 0.9, (0, 0, 10, 10))], frame_index=1)
        second = tracker.update([Detection("car", 0.9, (1, 1, 11, 11))], frame_index=2)

        self.assertEqual(first[0].track_id, second[0].track_id)


if __name__ == "__main__":
    unittest.main()
