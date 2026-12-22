import csv
import os
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

VEHICLE_FILE = str(RESULTS_DIR / "vehicle_counts.csv")

DENSITY_FILE = str(RESULTS_DIR / "traffic_density.csv")

OUTPUT_FILE = str(RESULTS_DIR / "final_traffic_summary.csv")


# ==========================================
# 2. CHECK INPUT FILES
# ==========================================

if not os.path.exists(VEHICLE_FILE):
    raise FileNotFoundError("Vehicle count file not found!")

if not os.path.exists(DENSITY_FILE):
    raise FileNotFoundError("Traffic density file not found!")


# ==========================================
# 3. READ VEHICLE COUNT DATA
# ==========================================

vehicle_data = {}

with open(VEHICLE_FILE, "r", newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:

        camera = row["Camera"]

        cars = int(row["Cars"])
        motorcycles = int(row["Motorcycles"])
        buses = int(row["Buses"])
        trucks = int(row["Trucks"])

        total = cars + motorcycles + buses + trucks

        vehicle_data[camera] = {
            "Cars": cars,
            "Motorcycles": motorcycles,
            "Buses": buses,
            "Trucks": trucks,
            "Total": total
        }


# ==========================================
# 4. READ TRAFFIC DENSITY
# ==========================================

density_data = {}

with open(DENSITY_FILE, "r", newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:

        density_data[row["Camera"]] = row["Density"]


# ==========================================
# 5. GENERATE FINAL SUMMARY
# ==========================================

grand_total = sum(
    data["Total"] for data in vehicle_data.values()
)

grand_cars = sum(
    data["Cars"] for data in vehicle_data.values()
)

grand_motorcycles = sum(
    data["Motorcycles"] for data in vehicle_data.values()
)

grand_buses = sum(
    data["Buses"] for data in vehicle_data.values()
)

grand_trucks = sum(
    data["Trucks"] for data in vehicle_data.values()
)

print("\n======================================")
print("       FINAL TRAFFIC SUMMARY")
print("======================================")


# ==========================================
# 6. SAVE FINAL CSV REPORT
# ==========================================

fieldnames = [
    "Camera",
    "Cars",
    "Motorcycles",
    "Buses",
    "Trucks",
    "Total",
    "Density"
]

with open(OUTPUT_FILE, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for camera, data in vehicle_data.items():

        density = density_data.get(
            camera,
            "Not Available"
        )

        print("\n", camera)

        print("Cars:", data["Cars"])
        print("Motorcycles:", data["Motorcycles"])
        print("Buses:", data["Buses"])
        print("Trucks:", data["Trucks"])

        print("Total Vehicles:", data["Total"])
        print("Traffic Density:", density)

        print("--------------------------------")

        writer.writerow({
            "Camera": camera,
            "Cars": data["Cars"],
            "Motorcycles": data["Motorcycles"],
            "Buses": data["Buses"],
            "Trucks": data["Trucks"],
            "Total": data["Total"],
            "Density": density
        })

    # Combined total row

    writer.writerow({
        "Camera": "ALL CAMERAS",
        "Cars": grand_cars,
        "Motorcycles": grand_motorcycles,
        "Buses": grand_buses,
        "Trucks": grand_trucks,
        "Total": grand_total,
        "Density": ""
    })


# ==========================================
# 7. COMPLETION
# ==========================================

print("\n======================================")

print("TOTAL CARS:", grand_cars)
print("TOTAL MOTORCYCLES:", grand_motorcycles)
print("TOTAL BUSES:", grand_buses)
print("TOTAL TRUCKS:", grand_trucks)

print("--------------------------------------")

print("GRAND TOTAL VEHICLES:", grand_total)

print("======================================")

print("\nFinal report saved successfully!")
print("File:", OUTPUT_FILE)