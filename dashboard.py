import cv2
import numpy as np
import os
from pathlib import Path
from ultralytics import YOLO
from modules.weather_enhancement import enhance_frame
from modules.vehicle_tracker import RoadVehicleTracker, get_density_label
from modules.ambulance_detector import AmbulanceDetector

BASE_DIR = Path(__file__).resolve().parent

print("=" * 60)
print("       FOUR CAMERA LIVE TRAFFIC DASHBOARD")
print("=" * 60)

# Four video paths
video_paths = [
    str(BASE_DIR / "videos" / "cam1.mp4"),
    str(BASE_DIR / "videos" / "cam2.mp4"),
    str(BASE_DIR / "videos" / "cam3.mp4"),
    str(BASE_DIR / "videos" / "cam4.mp4")
]

direction_names = ["North", "East", "South", "West"]

# Dedicated per-camera occlusion-resilient trackers & ambulance detectors
trackers = [
    RoadVehicleTracker(camera_id=i + 1, window_size=20)
    for i in range(4)
]
ambulance_detectors = [
    AmbulanceDetector(direction=direction_names[i])
    for i in range(4)
]

# Open all videos
caps = []

for i, path in enumerate(video_paths):

    if not os.path.exists(path):
        print("Missing video:", path)
        for opened_cap in caps:
            opened_cap.release()
        raise SystemExit(1)

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("Cannot open Camera", i + 1)
        for opened_cap in caps:
            opened_cap.release()
        raise SystemExit(1)

    caps.append(cap)
    print(f"Camera {i+1} connected successfully")

# Dashboard settings
WIDTH = 640
HEIGHT = 360

def get_density(total):
    return get_density_label(total)


def process_camera(cap, camera_number):

    ret, frame = cap.read()

    # Restart video when it reaches the end
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        trackers[camera_number - 1].reset()
        ambulance_detectors[camera_number - 1].reset()
        ret, frame = cap.read()

    if not ret:
        return None

    # Feature 1: Auto weather & night/low-light enhancement
    enhanced, condition = enhance_frame(frame, mode="AUTO")

    # Feature 2: Multi-frame ByteTrack tracking + sliding window counting
    snap = trackers[camera_number - 1].process_frame(enhanced, draw=True)

    # Feature 3: Visual ambulance detection (non-blocking)
    amb = ambulance_detectors[camera_number - 1].analyze_frame(enhanced, snap.active_vehicles)

    output = snap.annotated_frame
    counts = snap.window_counts
    total = snap.window_total
    density = get_density(total)

    # Resize camera frame
    output = cv2.resize(output, (WIDTH, HEIGHT))

    # Display camera information
    cv2.rectangle(
        output,
        (0, 0),
        (WIDTH, 118),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        f"CAMERA {camera_number} ({direction_names[camera_number - 1]})  [{condition.condition}]",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Cars: {counts['Cars']}  Bikes: {counts['Motorcycles']}  Occ: {snap.occluded_count}",
        (15, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1
    )

    cv2.putText(
        output,
        f"Buses: {counts['Buses']}  Trucks: {counts['Trucks']}  Unique: {snap.cumulative_unique}",
        (15, 83),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1
    )

    status_color = (0, 0, 255) if amb.confirmed else (0, 255, 0)
    amb_txt = "  | AMBULANCE!" if amb.confirmed else ""
    cv2.putText(
        output,
        f"WINDOW TOTAL: {total}  DENSITY: {density}{amb_txt}",
        (15, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        status_color,
        2
    )

    return output, total


print("\nStarting four-camera dashboard...")
print("Press Q to close the dashboard.")

while True:

    camera_frames = []
    grand_total = 0

    # Process all four cameras
    for i, cap in enumerate(caps):

        result = process_camera(cap, i + 1)

        if result is not None:

            frame, total = result
            camera_frames.append(frame)
            grand_total += total

        else:

            blank = np.zeros((HEIGHT, WIDTH, 3), dtype="uint8")
            camera_frames.append(blank)

    # Arrange cameras in 2x2 layout
    top_row = cv2.hconcat([
        camera_frames[0],
        camera_frames[1]
    ])

    bottom_row = cv2.hconcat([
        camera_frames[2],
        camera_frames[3]
    ])

    footer = np.zeros((50, WIDTH * 2, 3), dtype="uint8")

    # Display overall vehicle count inside footer bar so it is never clipped
    cv2.putText(
        footer,
        f"ALL CAMERA VEHICLES: {grand_total}",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    dashboard = cv2.vconcat([
        top_row,
        bottom_row,
        footer
    ])

    cv2.imshow(
        "INTELLIGENT FOUR CAMERA TRAFFIC DASHBOARD",
        dashboard
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
for cap in caps:
    cap.release()

cv2.destroyAllWindows()

print("\nFour-camera dashboard closed successfully.")