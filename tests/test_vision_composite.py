from __future__ import annotations

import unittest

from trafficrules.vision import (
    CompositeFrameAnalyzer,
    Detection,
    FrameAnalysis,
    LabelMappingAnalyzer,
    PlateAssociationAnalyzer,
    RknnYoloAnalyzer,
    normalize_detection_label,
)


class StaticAnalyzer:
    def __init__(self, name: str, detections: list[Detection]) -> None:
        self.name = name
        self.detections = detections

    def analyze(self, frame, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=list(self.detections),
            observations={self.name: True},
            model_versions={self.name: "v1"},
            timings_ms={self.name: 1.0},
        )


class StaticPlateReader:
    def read_plate(self, image):
        return type("Plate", (), {"text": "粤B12345", "confidence": 0.92})()


class FakeRknnRuntime:
    def __init__(self, outputs):
        self.outputs = outputs

    def inference(self, inputs):
        self.inputs = inputs
        return self.outputs

    def release(self):
        pass


class FakeFrame:
    shape = (100, 160, 3)

    def __getitem__(self, key):
        return ("crop", key)


class CompositeFrameAnalyzerTest(unittest.TestCase):
    def test_composite_merges_detections_and_metadata(self) -> None:
        analyzer = CompositeFrameAnalyzer(
            [
                StaticAnalyzer("vehicle", [Detection("car", 0.9, (0, 0, 10, 10))]),
                StaticAnalyzer("road", [Detection("lane_line", 0.8, (5, 0, 6, 10))]),
            ]
        )

        analysis = analyzer.analyze("frame", frame_index=1, timestamp_ms=1000)

        self.assertEqual([item.label for item in analysis.detections], ["car", "lane_line"])
        self.assertEqual(analysis.model_versions, {"vehicle": "v1", "road": "v1"})
        self.assertEqual(analysis.timings_ms, {"vehicle": 1.0, "road": 1.0})

    def test_label_mapping_normalizes_tt100k_and_road_labels(self) -> None:
        self.assertEqual(normalize_detection_label("pl40"), "traffic_sign_speed_limit")
        self.assertEqual(normalize_detection_label("pn"), "traffic_sign_prohibition")
        self.assertEqual(normalize_detection_label("i5"), "traffic_sign_instruction")
        self.assertEqual(normalize_detection_label("stopline"), "stop_line")

        analyzer = LabelMappingAnalyzer(
            StaticAnalyzer(
                "sign",
                [
                    Detection("pl40", 0.8, (1, 1, 10, 10)),
                    Detection("车牌", 0.9, (20, 20, 50, 30)),
                ],
            )
        )
        analysis = analyzer.analyze(FakeFrame(), frame_index=1, timestamp_ms=1000)

        self.assertEqual([item.label for item in analysis.detections], ["traffic_sign_speed_limit", "license_plate"])
        self.assertEqual(analysis.detections[0].attributes["original_label"], "pl40")

    def test_plate_association_binds_best_plate_to_vehicle(self) -> None:
        analyzer = PlateAssociationAnalyzer(
            StaticAnalyzer(
                "detector",
                [
                    Detection("car", 0.9, (10, 10, 120, 80)),
                    Detection("license_plate", 0.85, (45, 55, 90, 70)),
                ],
            ),
            plate_reader=StaticPlateReader(),
            ocr_interval_frames=1,
        )

        analysis = analyzer.analyze(FakeFrame(), frame_index=2, timestamp_ms=2000)

        vehicle = analysis.detections[0]
        self.assertEqual(vehicle.attributes["plate"], "粤B12345")
        self.assertEqual(vehicle.attributes["plate_confidence"], 0.92)
        self.assertEqual(vehicle.attributes["plate_bbox_xyxy"], (45, 55, 90, 70))

    def test_rknn_yolo_analyzer_decodes_flat_output(self) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise unittest.SkipTest("缺少 numpy，跳过 RKNN YOLO 适配器测试") from exc

        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        output = np.array(
            [
                [
                    [100.0],
                    [50.0],
                    [80.0],
                    [40.0],
                    [0.92],
                ]
            ],
            dtype=np.float32,
        )
        runtime = FakeRknnRuntime([output])
        analyzer = RknnYoloAnalyzer(
            "fake.rknn",
            confidence=0.5,
            role="plate_detector",
            input_size=(200, 100),
            class_names=["license_plate"],
            runtime=runtime,
        )

        analysis = analyzer.analyze(frame, frame_index=1, timestamp_ms=100)

        self.assertEqual(len(analysis.detections), 1)
        detection = analysis.detections[0]
        self.assertEqual(detection.label, "license_plate")
        self.assertAlmostEqual(detection.confidence, 0.92, places=3)
        self.assertEqual(detection.bbox_xyxy, (60.0, 30.0, 140.0, 70.0))
        self.assertEqual(runtime.inputs[0].shape, (1, 100, 200, 3))


if __name__ == "__main__":
    unittest.main()
