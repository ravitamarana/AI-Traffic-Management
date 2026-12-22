import csv
import os
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = str(RESULTS_DIR / "vehicle_counts.csv")

OUTPUT_FILE = str(RESULTS_DIR / "traffic_density.csv")

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================
# 2. TRAFFIC DENSITY CALCULATION
# ==========================================

def calculate_density(total):

    if total <= 10:
        return "LOW"

    elif total <= 25:
        return "MEDIUM"

    else:
        return "HIGH"


# ==========================================
# 3. READ VEHICLE COUNT DATA
# ==========================================

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        "vehicle_counts.csv not found! "
        "Run vehicle_count.py first."
    )

results = []

with open(INPUT_FILE, "r", newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:

        camera = row["Camera"]

        cars = int(row["Cars"])
        motorcycles = int(row["Motorcycles"])
        buses = int(row["Buses"])
        trucks = int(row["Trucks"])

        total = (
            cars +
            motorcycles +
            buses +
            trucks
        )

        density = calculate_density(total)

        results.append({

            "Camera": camera,
            "Cars": cars,
            "Motorcycles": motorcycles,
            "Buses": buses,
            "Trucks": trucks,
            "Total": total,
            "Density": density

        })


# ==========================================
# 4. DISPLAY TRAFFIC REPORT
# ==========================================

print("\n====================================")
print("      FOUR CAMERA TRAFFIC REPORT")
print("====================================")

for row in results:

    print("\nCamera:", row["Camera"])

    print("Cars:", row["Cars"])

    print("Motorcycles:", row["Motorcycles"])

    print("Buses:", row["Buses"])

    print("Trucks:", row["Trucks"])

    print("Total Vehicles:", row["Total"])

    print("Traffic Density:", row["Density"])

    print("------------------------------------")


# ==========================================
# 5. SAVE TRAFFIC DENSITY CSV
# ==========================================

with open(OUTPUT_FILE, "w", newline="") as file:

    fieldnames = [
        "Camera",
        "Cars",
        "Motorcycles",
        "Buses",
        "Trucks",
        "Total",
        "Density"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(results)


# ==========================================
# 6. COMPLETION
# ==========================================

print("\n====================================")
print("TRAFFIC DENSITY CALCULATION DONE")
print("====================================")

print("Saved:", OUTPUT_FILE)