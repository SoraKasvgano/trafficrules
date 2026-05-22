from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from trafficrules.auto_processor import AutoEvidenceProcessor
from trafficrules.event_archive import EventArchive
from trafficrules.video import ClipFrames, VideoFrame
from trafficrules.violation_catalog import ViolationCatalog
from trafficrules.vision import Detection, FrameAnalysis


class FakeAnalyzer:
    def analyze(self, frame, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        observations = {}
        if frame_index == 4:
            observations["crossed_solid_line"] = {"active": True, "confidence": 0.81}
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=[
                Detection(
                    label="car",
                    confidence=0.9,
                    bbox_xyxy=(10 + frame_index, 20, 100 + frame_index, 140),
                    attributes={
                        "plate": "TEST001",
                        "plate_confidence": 0.9,
                        "observations": observations,
                    },
                )
            ],
            model_versions={"fake_analyzer": "v1"},
        )


class FakeExporter:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def export(self, clip: ClipFrames, behavior_tags: list[str], plate: str):
        path = self.output_dir / f"{plate}_{clip.trigger_frame.index}.jpg"
        path.write_text(",".join(behavior_tags), encoding="utf-8")
        return {"img_trigger": path}


class AutoProcessorTest(unittest.TestCase):
    def test_auto_processor_records_event_after_post_window(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            processor = AutoEvidenceProcessor(
                analyzer=FakeAnalyzer(),
                catalog=catalog,
                archive=EventArchive(temp_path / "events"),
                before_seconds=2,
                after_seconds=2,
                fps_hint=1,
                exporter=FakeExporter(temp_path),
            )
            frames = [
                VideoFrame(index=index, timestamp_ms=index * 1000, image=f"frame-{index}")
                for index in range(7)
            ]

            result = processor.process_frames(frames)

            self.assertEqual(result.frames, 7)
            self.assertEqual(len(result.candidates), 1)
            self.assertEqual(len(result.archives), 1)
            event_dir = result.archives[0].event_dir
            self.assertTrue((event_dir / "meta.json").is_file())
            self.assertTrue((event_dir / "img_trigger.jpg").is_file())

            metadata = json.loads((event_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["source"]["track"]["track_id"], 1)
            self.assertEqual(metadata["vehicle_behavior_events"][0]["track_id"], 1)
            self.assertEqual(metadata["vehicle_behavior_events"][0]["plate"], "TEST001")
            self.assertEqual(metadata["vehicle_behavior_events"][0]["behavior"]["tag"], "crossing_solid_line")
            self.assertEqual(
                {code["code"] for code in metadata["vehicle_behavior_events"][0]["violation_codes"]},
                {"1230"},
            )

    def test_auto_processor_accepts_streaming_iterable(self) -> None:
        catalog = ViolationCatalog.load("data/violation_codes.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            processor = AutoEvidenceProcessor(
                analyzer=FakeAnalyzer(),
                catalog=catalog,
                archive=EventArchive(temp_path / "events"),
                before_seconds=2,
                after_seconds=2,
                fps_hint=1,
                exporter=FakeExporter(temp_path),
            )

            def stream():
                for index in range(7):
                    yield VideoFrame(index=index, timestamp_ms=index * 1000, image=f"frame-{index}")

            result = processor.process_frames(stream())

            self.assertEqual(result.frames, 7)
            self.assertEqual(len(result.archives), 1)


if __name__ == "__main__":
    unittest.main()
