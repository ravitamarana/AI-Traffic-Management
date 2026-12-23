import os
import sys
import subprocess
import importlib.util
from pathlib import Path

# ==========================================
# INTELLIGENT FOUR-CAMERA TRAFFIC SYSTEM
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

REQUIRED_PACKAGES = {
    "cv2": "opencv-python",
    "ultralytics": "ultralytics",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "lap": "lap",
}

VIDEOS = [
    "videos/cam1.mp4",
    "videos/cam2.mp4",
    "videos/cam3.mp4",
    "videos/cam4.mp4",
]

PIPELINE_STEPS = [
    "vehicle_count.py",
    "traffic_density.py",
    "traffic_visualization.py",
    "traffic_summary.py",
]

REQUIRED_OUTPUTS = [
    "results/vehicle_counts.csv",
    "results/traffic_density.csv",
    "results/final_traffic_summary.csv",
    "results/graphs/vehicle_count.png",
    "results/graphs/vehicle_types.png",
    "results/graphs/traffic_density.png",
    "results/graphs/vehicle_type_totals.png",
]


def check_dependencies():
    missing = [
        pip_name
        for mod_name, pip_name in REQUIRED_PACKAGES.items()
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print("ERROR: Missing required packages:", ", ".join(missing))
        print(f"Active Python: {sys.executable}")
        venv_py = BASE_DIR / "venv" / "Scripts" / "python.exe"
        if venv_py.exists():
            print(f"Run using project venv: & \"{venv_py}\" \"{BASE_DIR / 'main.py'}\"")
        else:
            print("Install dependencies with: pip install -r requirements.txt")
        sys.exit(1)


def run_program(filename):
    print("\n" + "=" * 55)
    print("RUNNING:", filename)
    print("=" * 55)

    script_path = BASE_DIR / filename
    if not script_path.is_file():
        print("ERROR: File not found:", filename)
        sys.exit(1)

    try:
        subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            cwd=BASE_DIR,
        )
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: {filename} failed with exit code {exc.returncode}")
        sys.exit(exc.returncode or 1)


def main():
    os.chdir(BASE_DIR)

    print("=" * 55)
    print(" INTELLIGENT FOUR-CAMERA TRAFFIC MANAGEMENT")
    print("=" * 55)

    # Check Python environment and dependencies
    check_dependencies()

    # Create results folder
    os.makedirs(BASE_DIR / "results", exist_ok=True)

    # Check YOLO model weights
    model_path = BASE_DIR / "yolov8n.pt"
    if not model_path.is_file():
        print(f"ERROR: YOLO model file missing: {model_path}")
        sys.exit(1)

    # STEP 1: Check video files
    print("\nSTEP 1: CHECKING FOUR CAMERA VIDEOS")

    for i, video in enumerate(VIDEOS, start=1):
        if (BASE_DIR / video).is_file():
            print(f"Camera {i}: Video found")
        else:
            print(f"ERROR: Camera {i} video missing: {video}")
            sys.exit(1)

    # STEPS 2-5: Run project pipeline modules
    for step_file in PIPELINE_STEPS:
        run_program(step_file)

    # STEP 6: Check generated files
    print("\n" + "=" * 55)
    print("CHECKING PROJECT OUTPUT FILES")
    print("=" * 55)

    all_found = True

    for filename in REQUIRED_OUTPUTS:
        if (BASE_DIR / filename).is_file():
            print("[OK]", filename)
        else:
            print("[MISSING]", filename)
            all_found = False

    # FINAL MESSAGE
    print("\n" + "=" * 55)

    if all_found:
        print(" PROJECT COMPLETED SUCCESSFULLY!")
    else:
        print(" PROJECT FINISHED WITH MISSING OUTPUTS")
        print("=" * 55)
        sys.exit(1)

    print("=" * 55)
    print("\nCheck your results folder.")
    print("\nThank you!")


if __name__ == "__main__":
    main()