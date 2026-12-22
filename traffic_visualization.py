import os
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = str(BASE_DIR / "results")
GRAPH_DIR = os.path.join(RESULTS_DIR, "graphs")

os.makedirs(GRAPH_DIR, exist_ok=True)

# Read vehicle count data
csv_file = os.path.join(RESULTS_DIR, "vehicle_counts.csv")

if not os.path.exists(csv_file):
    raise FileNotFoundError(
        "vehicle_counts.csv not found. Run vehicle_count.py first."
    )

df = pd.read_csv(csv_file)

required_columns = [
    "Camera", "Cars", "Motorcycles", "Buses", "Trucks"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# Calculate total vehicles for each camera
vehicle_columns = ["Cars", "Motorcycles", "Buses", "Trucks"]
df["Total"] = df[vehicle_columns].sum(axis=1)

# Graph 1: Total vehicle count per camera
plt.figure(figsize=(8, 5))
plt.bar(df["Camera"], df["Total"])
plt.title("Vehicle Count by Camera")
plt.xlabel("Camera")
plt.ylabel("Number of Vehicles")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "vehicle_count.png"))
plt.close()

# Graph 2: Vehicle types for each camera
df.set_index("Camera")[vehicle_columns].plot(
    kind="bar",
    figsize=(9, 5)
)
plt.title("Vehicle Types by Camera")
plt.xlabel("Camera")
plt.ylabel("Number of Vehicles")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "vehicle_types.png"))
plt.close()

# Graph 3: Traffic density by camera
def get_density(total):
    if total <= 10:
        return "LOW"
    elif total <= 25:
        return "MEDIUM"
    else:
        return "HIGH"

df["Density"] = df["Total"].apply(get_density)

plt.figure(figsize=(8, 5))
plt.bar(df["Camera"], df["Total"])
plt.title("Traffic Density by Camera")
plt.xlabel("Camera")
plt.ylabel("Vehicle Count")

for index, row in df.iterrows():
    plt.text(
        index,
        row["Total"],
        row["Density"],
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "traffic_density.png"))
plt.close()

# Graph 4: Total of each vehicle type across all cameras
vehicle_totals = df[vehicle_columns].sum()

plt.figure(figsize=(8, 5))
plt.bar(vehicle_totals.index, vehicle_totals.values)
plt.title("Total Vehicle Types Across All Cameras")
plt.xlabel("Vehicle Type")
plt.ylabel("Total Count")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "vehicle_type_totals.png"))
plt.close()

print("\nAll four traffic graphs generated successfully!")
print("Graphs saved in:", GRAPH_DIR)