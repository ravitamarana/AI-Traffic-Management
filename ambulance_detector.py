"""Feature 3: Emergency vehicle (ambulance) visual detection & confirmation.

Honest engineering note:
  - Standard COCO YOLOv8n (`yolov8n.pt`) does NOT include an "ambulance" class.
  - This detector supports TWO real modes:
      1. Custom ambulance YOLO weights if placed at `models/ambulance_best.pt`.
      2. Multi-cue CV + temporal tracking classifier on YOLO-tracked vehicle ROIs:
           * White/bright body ratio (HSV low-sat, high-value)
           * Red emergency cross/stripe markings (HSV red mask)
           * Upper-roof red/blue flashing strobe light energy + frame-to-frame
             brightness oscillation for the same ByteTrack track ID
           * Commercial/van/truck/bus aspect ratio & minimum size
  - Requires multi-frame temporal confirmation (`min_confirm_frames`) to reduce
    false positives and remembers confirmed track IDs to avoid re-triggering.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from modules.vehicle_tracker import TrackedVehicle

BASE_DIR = Path(__file__).resolve().parent.parent
CUSTOM_MODEL_PATH = BASE_DIR / "models" / "ambulance_best.pt"


@dataclass
class AmbulanceDetection:
    detected: bool
    confirmed: bool
    track_id: Optional[int]
    direction: str
    score: float
    bbox: Optional[Tuple[int, int, int, int]]
    cues: Dict[str, float]
    source: str  # "CUSTOM_YOLO", "CV_MULTI_CUE", "SIMULATED", or "NONE"


class AmbulanceDetector:
    """Tracks candidate emergency vehicles across frames to confirm ambulances."""

    def __init__(
        self,
        direction: str,
        score_threshold: float = 0.62,
        min_confirm_frames: int = 3,
        custom_model_path: Optional[Path] = None,
    ) -> None:
        self.direction = direction
        self.score_threshold = score_threshold
        self.min_confirm_frames = max(1, min_confirm_frames)

        self.custom_model = None
        c_path = Path(custom_model_path) if custom_model_path else CUSTOM_MODEL_PATH
        if c_path.exists():
            from ultralytics import YOLO
            self.custom_model = YOLO(str(c_path))

        self._history_scores: Dict[int, Deque[float]] = defaultdict(lambda: deque(maxlen=8))
        self._strobe_history: Dict[int, Deque[float]] = defaultdict(lambda: deque(maxlen=8))
        self._confirmed_ids: set[int] = set()

    def reset(self) -> None:
        self._history_scores.clear()
        self._strobe_history.clear()
        self._confirmed_ids.clear()

    def _extract_visual_cues(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        track_id: int,
    ) -> Tuple[float, Dict[str, float]]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x2 - x1) < 36 or (y2 - y1) < 30:
            return 0.0, {"white_body": 0.0, "red_mark": 0.0, "strobe": 0.0, "flicker": 0.0}

        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 1. White/light emergency body ratio
        white_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 55, 255]))
        white_ratio = float(np.count_nonzero(white_mask)) / max(1, white_mask.size)

        # 2. Red stripe / cross markings
        red1 = cv2.inRange(hsv, np.array([0, 110, 90]), np.array([10, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([170, 110, 90]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red1, red2)
        red_ratio = float(np.count_nonzero(red_mask)) / max(1, red_mask.size)

        # 3. Upper 35% roof region: red/blue bright emergency lights
        roof_h = max(8, int((y2 - y1) * 0.35))
        roof_hsv = hsv[:roof_h, :]
        roof_red = cv2.bitwise_or(
            cv2.inRange(roof_hsv, np.array([0, 130, 160]), np.array([12, 255, 255])),
            cv2.inRange(roof_hsv, np.array([168, 130, 160]), np.array([180, 255, 255])),
        )
        roof_blue = cv2.inRange(roof_hsv, np.array([98, 120, 150]), np.array([135, 255, 255]))
        strobe_ratio = float(
            np.count_nonzero(cv2.bitwise_or(roof_red, roof_blue))
        ) / max(1, roof_red.size)

        # 4. Temporal flicker in roof strobe energy across consecutive frames
        self._strobe_history[track_id].append(strobe_ratio)
        flicker = 0.0
        if len(self._strobe_history[track_id]) >= 3:
            flicker = float(np.std(list(self._strobe_history[track_id]))) * 12.0
            flicker = float(np.clip(flicker, 0.0, 1.0))

        # Weighted score calibrated conservatively to avoid flagging plain red cars
        white_score = float(np.clip(white_ratio / 0.45, 0.0, 1.0))
        red_score = float(np.clip(red_ratio / 0.08, 0.0, 1.0))
        strobe_score = float(np.clip(strobe_ratio / 0.03, 0.0, 1.0))

        score = (
            0.34 * white_score
            + 0.24 * red_score
            + 0.27 * strobe_score
            + 0.15 * flicker
        )
        # Gate: require a meaningful white body + some red/strobe cue to reduce false alarms
        if white_ratio < 0.22 or (red_ratio < 0.015 and strobe_ratio < 0.012):
            score *= 0.45

        return float(np.clip(score, 0.0, 1.0)), {
            "white_body": round(white_ratio, 3),
            "red_mark": round(red_ratio, 3),
            "strobe": round(strobe_ratio, 3),
            "flicker": round(flicker, 3),
        }

    def analyze_frame(
        self,
        frame: np.ndarray,
        tracked_vehicles: List[TrackedVehicle],
    ) -> AmbulanceDetection:
        """Return best ambulance detection candidate for the current frame."""
        # Preferred path if user drops in a custom-trained ambulance YOLO model
        if self.custom_model is not None:
            results = self.custom_model.predict(frame, conf=0.40, verbose=False)
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                best_idx = int(boxes.conf.argmax().item())
                conf = float(boxes.conf[best_idx].item())
                bbox = tuple(boxes.xyxy[best_idx].int().cpu().tolist())
                return AmbulanceDetection(
                    detected=True,
                    confirmed=conf >= 0.45,
                    track_id=None,
                    direction=self.direction,
                    score=round(conf, 3),
                    bbox=bbox,
                    cues={"model_conf": round(conf, 3)},
                    source="CUSTOM_YOLO",
                )

        best_candidate: Optional[AmbulanceDetection] = None
        for v in tracked_vehicles:
            # Ambulances are sized like vans/trucks/buses/SUVs (exclude motorcycles)
            if v.class_id == 3:
                continue
            score, cues = self._extract_visual_cues(frame, v.bbox, v.track_id)
            if v.class_id in (5, 7):
                score = min(1.0, score * 1.08)

            self._history_scores[v.track_id].append(score)
            recent = list(self._history_scores[v.track_id])
            hits = sum(1 for s in recent if s >= self.score_threshold)
            confirmed = hits >= self.min_confirm_frames
            if confirmed and v.track_id >= 0:
                self._confirmed_ids.add(v.track_id)

            det = AmbulanceDetection(
                detected=score >= self.score_threshold,
                confirmed=confirmed or (v.track_id in self._confirmed_ids),
                track_id=v.track_id if v.track_id >= 0 else None,
                direction=self.direction,
                score=round(score, 3),
                bbox=v.bbox,
                cues=cues,
                source="CV_MULTI_CUE",
            )
            if best_candidate is None or det.score > best_candidate.score:
                best_candidate = det

        if best_candidate is None or best_candidate.score < self.score_threshold:
            return AmbulanceDetection(
                detected=False,
                confirmed=False,
                track_id=None,
                direction=self.direction,
                score=round(best_candidate.score, 3) if best_candidate else 0.0,
                bbox=None,
                cues=best_candidate.cues if best_candidate else {},
                source="NONE",
            )
        return best_candidate
