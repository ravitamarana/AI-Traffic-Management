import csv
import os
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from vehicle_counter import update_vehicle_count, get_vehicle_count

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_FILE = RESULTS_DIR / "vehicle_counts.csv"

os.makedirs(RESULTS_DIR, exist_ok=True)

# Four camera video sources
VIDEO_PATHS = [
    ("Camera 1", BASE_DIR / "videos" / "cam1.mp4"),
    ("Camera 2", BASE_DIR / "videos" / "cam2.mp4"),
    ("Camera 3", BASE_DIR / "videos" / "cam3.mp4"),
    ("Camera 4", BASE_DIR / "videos" / "cam4.mp4"),
]

# Vehicle classes in COCO model
VEHICLE_CLASSES = {
    2: "Cars",
    3: "Motorcycles",
    5: "Buses",
    7: "Trucks",
}

FIELDNAMES = ["Camera", "Cars", "Motorcycles", "Buses", "Trucks"]


def count_vehicles_in_video(camera_id, camera_name, video_path):
    """Track and count unique vehicles by class for a single camera video."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found for {camera_name}: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for {camera_name}: {video_path}")

    # Dedicated model instance keeps ByteTrack state isolated per camera
    model = YOLO(str(MODEL_PATH))

    # Map each unique track ID to the class seen most frequently for that ID
    id_class_votes = defaultdict(lambda: defaultdict(int))
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            results = model.track(
                frame,
                persist=True,
                classes=list(VEHICLE_CLASSES.keys()),
                conf=0.25,
                tracker="bytetrack.yaml",
                verbose=False,
            )

            boxes = results[0].boxes
            if boxes is None or boxes.id is None:
                continue

            track_ids = boxes.id.int().cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()

            update_vehicle_count(camera_id, track_ids)

            for track_id, class_id in zip(track_ids, class_ids):
                vehicle_type = VEHICLE_CLASSES.get(class_id)
                if vehicle_type:
                    id_class_votes[track_id][vehicle_type] += 1
    finally:
        cap.release()

    counts = {name: 0 for name in VEHICLE_CLASSES.values()}
    for votes in id_class_votes.values():
        assigned_class = max(votes.items(), key=lambda item: item[1])[0]
        counts[assigned_class] += 1

    total_unique = get_vehicle_count(camera_id)
    print(
        f"{camera_name}: processed {frame_count} frames | "
        f"Unique={total_unique} "
        f"(Cars={counts['Cars']}, Motorcycles={counts['Motorcycles']}, "
        f"Buses={counts['Buses']}, Trucks={counts['Trucks']})"
    )

    return {
        "Camera": camera_name,
        "Cars": counts["Cars"],
        "Motorcycles": counts["Motorcycles"],
        "Buses": counts["Buses"],
        "Trucks": counts["Trucks"],
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

    rows = []
    for camera_id, (camera_name, video_path) in enumerate(VIDEO_PATHS, start=1):
        print(f"Processing {camera_name}: {video_path.name} ...")
        rows.append(count_vehicles_in_video(camera_id, camera_name, video_path))

    with open(OUTPUT_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nVehicle counts saved successfully: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
