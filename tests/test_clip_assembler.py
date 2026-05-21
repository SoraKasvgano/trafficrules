from __future__ import annotations

import unittest

from trafficrules.clip_assembler import EvidenceClipAssembler
from trafficrules.domain import BehaviorCandidate, ViolationCode
from trafficrules.multi_object import VehicleEventCandidate
from trafficrules.video import VideoFrame


class ClipAssemblerTest(unittest.TestCase):
    def test_assembler_returns_before_and_after_frames(self) -> None:
        assembler = EvidenceClipAssembler(before_seconds=2, after_seconds=2, fps_hint=1)
        candidate = _candidate(trigger_timestamp_ms=4000)

        for index in range(5):
            ready = assembler.add_frame(VideoFrame(index=index, timestamp_ms=index * 1000, image=f"frame-{index}"))
            self.assertEqual(ready, [])

        assembler.submit_candidate(candidate)
        assembler.add_frame(VideoFrame(index=5, timestamp_ms=5000, image="frame-5"))
        ready = assembler.add_frame(VideoFrame(index=6, timestamp_ms=6000, image="frame-6"))

        self.assertEqual(len(ready), 1)
        self.assertEqual([frame.index for frame in ready[0].clip.frames], [2, 3, 4, 5, 6])
        self.assertEqual(ready[0].clip.trigger_frame.index, 4)

    def test_flush_returns_pending_clip_even_without_full_after_window(self) -> None:
        assembler = EvidenceClipAssembler(before_seconds=2, after_seconds=10, fps_hint=1)
        candidate = _candidate(trigger_timestamp_ms=2000)
        for index in range(3):
            assembler.add_frame(VideoFrame(index=index, timestamp_ms=index * 1000, image=f"frame-{index}"))

        assembler.submit_candidate(candidate)
        ready = assembler.flush()

        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0].clip.trigger_frame.index, 2)


def _candidate(trigger_timestamp_ms: int) -> VehicleEventCandidate:
    return VehicleEventCandidate(
        track_id=1,
        plate="TEST001",
        plate_confidence=0.9,
        trigger_timestamp_ms=trigger_timestamp_ms,
        behaviors=[
            BehaviorCandidate(
                tag="crossing_solid_line",
                label="压实线或跨越禁止标线",
                confidence=0.8,
            )
        ],
        violation_codes=[
            ViolationCode(
                code="1230",
                title="机动车违反禁止标线指示的",
                points=1,
                fine=None,
                source_status="needs_official_review",
                matched_behavior_tags=["crossing_solid_line"],
            )
        ],
    )


if __name__ == "__main__":
    unittest.main()

