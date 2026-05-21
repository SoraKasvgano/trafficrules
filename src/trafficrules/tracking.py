from __future__ import annotations

from dataclasses import dataclass

from .vision import Detection


@dataclass(slots=True)
class Track:
    track_id: int
    label: str
    bbox_xyxy: tuple[float, float, float, float]
    last_seen_frame: int
    age: int = 1


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


class SimpleIoUTracker:
    """轻量 IoU 跟踪器。

    真实部署时可替换为 ByteTrack/OC-SORT；这个实现用于接口验证和低复杂度场景。
    """

    def __init__(self, min_iou: float = 0.3, max_missing_frames: int = 15) -> None:
        self.min_iou = min_iou
        self.max_missing_frames = max_missing_frames
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection], frame_index: int) -> list[Detection]:
        assigned_tracks: set[int] = set()
        updated: list[Detection] = []

        for detection in detections:
            best_track: Track | None = None
            best_iou = 0.0
            for track in self._tracks.values():
                if track.track_id in assigned_tracks or track.label != detection.label:
                    continue
                score = iou(track.bbox_xyxy, detection.bbox_xyxy)
                if score > best_iou:
                    best_iou = score
                    best_track = track

            if best_track is not None and best_iou >= self.min_iou:
                best_track.bbox_xyxy = detection.bbox_xyxy
                best_track.last_seen_frame = frame_index
                best_track.age += 1
                detection.track_id = best_track.track_id
                assigned_tracks.add(best_track.track_id)
            else:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = Track(
                    track_id=track_id,
                    label=detection.label,
                    bbox_xyxy=detection.bbox_xyxy,
                    last_seen_frame=frame_index,
                )
                detection.track_id = track_id
                assigned_tracks.add(track_id)
            updated.append(detection)

        self._drop_stale(frame_index)
        return updated

    def _drop_stale(self, frame_index: int) -> None:
        stale_ids = [
            track_id
            for track_id, track in self._tracks.items()
            if frame_index - track.last_seen_frame > self.max_missing_frames
        ]
        for track_id in stale_ids:
            del self._tracks[track_id]

