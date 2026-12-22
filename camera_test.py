from pathlib import Path
from ultralytics import YOLO
import cv2

BASE_DIR = Path(__file__).resolve().parent

# Load YOLO model
model = YOLO(str(BASE_DIR / "yolov8n.pt"))

# Open four recorded videos
caps = [
    cv2.VideoCapture(str(BASE_DIR / "videos" / "cam1.mp4")),
    cv2.VideoCapture(str(BASE_DIR / "videos" / "cam2.mp4")),
    cv2.VideoCapture(str(BASE_DIR / "videos" / "cam3.mp4")),
    cv2.VideoCapture(str(BASE_DIR / "videos" / "cam4.mp4"))
]

# Check videos
finished = []
for i, cap in enumerate(caps):
    if not cap.isOpened():
        print(f"Camera {i+1} video not opened!")
        finished.append(True)
    else:
        print(f"Camera {i+1} video opened successfully!")
        finished.append(False)

# Vehicle classes in COCO model
vehicle_classes = [2, 3, 5, 7]

# Run all four videos
while True:

    all_finished = True

    for i, cap in enumerate(caps):

        if finished[i]:
            continue

        ret, frame = cap.read()

        if ret:
            all_finished = False

            # YOLO vehicle detection
            results = model(
                frame,
                classes=vehicle_classes,
                conf=0.25,
                verbose=False
            )

            # Draw detection boxes
            annotated_frame = results[0].plot()

            # Display camera window
            cv2.imshow(
                f"Camera {i+1} - Vehicle Detection",
                annotated_frame
            )

        else:
            finished[i] = True
            print(f"Camera {i+1} video finished")

    # Stop when all videos finish
    if all_finished:
        break

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release all videos
for cap in caps:
    cap.release()

cv2.destroyAllWindows()

print("All cameras stopped.")