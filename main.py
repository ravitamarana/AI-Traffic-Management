import os
import sys
import subprocess
from pathlib import Path

# ==========================================
# INTELLIGENT FOUR-CAMERA TRAFFIC SYSTEM
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

os.chdir(BASE_DIR)

print("=" * 55)
print(" INTELLIGENT FOUR-CAMERA TRAFFIC MANAGEMENT")
print("=" * 55)

# Create results folder
os.makedirs("results", exist_ok=True)

# STEP 1: Check video files

videos = [
    "videos/cam1.mp4",
    "videos/cam2.mp4",
    "videos/cam3.mp4",
    "videos/cam4.mp4"
]

print("\nSTEP 1: CHECKING FOUR CAMERA VIDEOS")

for i, video in enumerate(videos, start=1):

    if os.path.exists(video):
        print(f"Camera {i}: Video found")
    else:
        print(f"ERROR: Camera {i} video missing: {video}")
        sys.exit(1)

# STEP 2: Run project modules

def run_program(filename):

    print("\n" + "=" * 55)
    print("RUNNING:", filename)
    print("=" * 55)

    if not os.path.isfile(filename):
        print("ERROR: File not found:", filename)
        sys.exit(1)

    subprocess.run(
        [sys.executable, filename],
        check=True,
        cwd=BASE_DIR
    )

# STEP 3: Vehicle detection and counting

run_program("vehicle_count.py")

# STEP 4: Traffic density calculation

run_program("traffic_density.py")

# STEP 5: Generate graphs

run_program("traffic_visualization.py")

# STEP 6: Generate final traffic summary

run_program("traffic_summary.py")

# STEP 7: Check generated files

print("\n" + "=" * 55)
print("CHECKING PROJECT OUTPUT FILES")
print("=" * 55)

required_files = [
    "results/vehicle_counts.csv",
    "results/traffic_density.csv",
    "results/final_traffic_summary.csv",
    "results/graphs/vehicle_count.png",
    "results/graphs/vehicle_types.png",
    "results/graphs/traffic_density.png",
    "results/graphs/vehicle_type_totals.png"
]

all_found = True

for filename in required_files:

    if os.path.exists(filename):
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

print("\nCheck your results folder.")
print("\nThank you!")