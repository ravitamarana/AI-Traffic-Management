"""Feature 2: Occlusion-resilient multi-frame vehicle detection & tracking.

Builds on top of the project's existing `vehicle_counter.py` while adding:
  - Dedicated per-camera YOLOv8n + ByteTrack instance (no cross-camera ID leakage)
  - Tuned ByteTrack config (`configs/bytetrack_traffic.yaml`) with extended
    track_buffer so vehicles temporarily hidden behind buses/trucks keep IDs
  - Sliding time-window counting (eliminates single-frame count flicker)
  - Majority-vote class stabilization per track ID (prevents double counting
    when an occluded vehicle flickers between Car/Truck/Bus)
  - Partial-occlusion heuristic flagging (overlapping box IoU with larger vehicles)
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from vehicle_counter import update_vehicle_count

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "yolov8n.pt"
DEFAULT_TRACKER_CFG = BASE_DIR / "configs" / "bytetrack_traffic.yaml"

VEHICLE_CLASSES = {
    2: "Cars",
    3: "Motorcycles",
    5: "Buses",
    7: "Trucks",
}

LARGE_OCCLUDER_CLASSES = {5, 7}  # Buses & Trucks frequently hide smaller vehicles


@dataclass
class TrackedVehicle:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    occluded: bool = False


@dataclass
class TrackingSnapshot:
    frame_index: int
    active_vehicles: List[TrackedVehicle]
    active_counts: Dict[str, int]
    window_counts: Dict[str, int]
    cumulative_unique: int
    occluded_count: int
    annotated_frame: np.ndarray
    window_total: int = field(init=False)

    def __post_init__(self) -> None:
        self.window_total = sum(self.window_counts.values())


def compute_ioa(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> float:
    """Intersection over Area of `inner` box (detects partial overlap/occlusion)."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area = float(max(1, (inner[2] - inner[0]) * (inner[3] - inner[1])))
    return inter / area


def get_density_label(vehicle_count: int) -> str:
    """Consistent project density thresholds."""
    if vehicle_count <= 10:
        return "LOW"
    if vehicle_count <= 25:
        return "MEDIUM"
    return "HIGH"


class RoadVehicleTracker:
    """Maintains an isolated ByteTrack tracker and sliding window for one camera."""

    def __init__(
        self,
        camera_id: int,
        model_path: Optional[Path] = None,
        tracker_cfg: Optional[Path] = None,
        conf: float = 0.22,
        window_size: int = 20,
    ) -> None:
        self.camera_id = camera_id
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.tracker_cfg = Path(tracker_cfg) if tracker_cfg else DEFAULT_TRACKER_CFG
        self.conf = conf
        self.window_size = max(1, window_size)

        self.model = YOLO(str(self.model_path))
        self.frame_index = 0
        self._id_votes: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._recent_window: Deque[Dict[int, str]] = deque(maxlen=self.window_size)
        self._last_seen: Dict[int, int] = {}
        self._unique_ids: set[int] = set()

    def reset(self) -> None:
        """Reset all tracking state cleanly (e.g., when video loops or restarts)."""
        self.model = YOLO(str(self.model_path))
        self.frame_index = 0
        self._id_votes.clear()
        self._recent_window.clear()
        self._last_seen.clear()
        self._unique_ids.clear()

    def process_frame(self, frame: np.ndarray, draw: bool = True) -> TrackingSnapshot:
        """Run ByteTrack on one frame and update sliding-window & unique counts."""
        self.frame_index += 1
        tracker_arg = str(self.tracker_cfg) if self.tracker_cfg.exists() else "bytetrack.yaml"

        results = self.model.track(
            frame,
            persist=True,
            classes=list(VEHICLE_CLASSES.keys()),
            conf=self.conf,
            iou=0.55,
            tracker=tracker_arg,
            verbose=False,
        )

        res = results[0]
        boxes = res.boxes
        vehicles: List[TrackedVehicle] = []
        active_counts = {name: 0 for name in VEHICLE_CLASSES.values()}
        frame_map: Dict[int, str] = {}

        raw_items = []
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.int().cpu().tolist()
            cls_list = boxes.cls.int().cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            id_list = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else [-1000 - idx for idx in range(len(cls_list))]
            )
            for bbox, cls_id, c_score, tid in zip(xyxy_list, cls_list, conf_list, id_list):
                if cls_id not in VEHICLE_CLASSES:
                    continue
                raw_items.append((tuple(bbox), cls_id, float(c_score), int(tid)))

        # Flag vehicles partially overlapped by larger vehicles (buses/trucks/other cars)
        occluder_boxes = [b for b, cid, _, _ in raw_items if cid in LARGE_OCCLUDER_CLASSES]
        occluded_count = 0

        new_real_ids = []
        for bbox, cls_id, c_score, tid in raw_items:
            is_tracked = tid >= 0
            raw_name = VEHICLE_CLASSES[cls_id]
            if is_tracked:
                self._id_votes[tid][raw_name] += 1
                stable_name = max(self._id_votes[tid].items(), key=lambda kv: kv[1])[0]
                self._unique_ids.add(tid)
                self._last_seen[tid] = self.frame_index
                frame_map[tid] = stable_name
                new_real_ids.append(tid)
            else:
                stable_name = raw_name

            occluded = any(
                ob != bbox and compute_ioa(bbox, ob) >= 0.20 for ob in occluder_boxes
            )
            if not occluded:
                # Also detect severe overlap with any larger vehicle box
                own_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                for other_box, _, _, other_id in raw_items:
                    if other_id == tid:
                        continue
                    other_area = max(1, (other_box[2] - other_box[0]) * (other_box[3] - other_box[1]))
                    if other_area > own_area * 1.4 and compute_ioa(bbox, other_box) >= 0.28:
                        occluded = True
                        break

            if occluded:
                occluded_count += 1

            active_counts[stable_name] += 1
            vehicles.append(
                TrackedVehicle(
                    track_id=tid,
                    class_id=cls_id,
                    class_name=stable_name,
                    confidence=c_score,
                    bbox=bbox,
                    occluded=occluded,
                )
            )

        if new_real_ids:
            update_vehicle_count(self.camera_id, new_real_ids)

        self._recent_window.append(frame_map)

        # Aggregate unique tracked IDs across the recent sliding time window
        window_ids: Dict[int, str] = {}
        for f_map in self._recent_window:
            window_ids.update(f_map)

        window_counts = {name: 0 for name in VEHICLE_CLASSES.values()}
        for v_name in window_ids.values():
            window_counts[v_name] += 1

        annotated = frame.copy()
        if draw:
            for v in vehicles:
                x1, y1, x2, y2 = v.bbox
                color = (0, 165, 255) if v.occluded else (46, 204, 113)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                id_tag = f"#{v.track_id}" if v.track_id >= 0 else "tmp"
                occ_tag = " [OCC]" if v.occluded else ""
                label = f"{v.class_name[:-1]} {id_tag} {v.confidence:.2f}{occ_tag}"
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        return TrackingSnapshot(
            frame_index=self.frame_index,
            active_vehicles=vehicles,
            active_counts=active_counts,
            window_counts=window_counts,
            cumulative_unique=len(self._unique_ids),
            occluded_count=occluded_count,
            annotated_frame=annotated,
        )
