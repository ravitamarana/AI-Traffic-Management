def calculate_green_time(vehicle_count):
    if vehicle_count > 25:
        return 60
    elif vehicle_count > 10:
        return 40
    else:
        return 20


camera_counts = {
    "Camera 1": 30,
    "Camera 2": 8,
    "Camera 3": 45,
    "Camera 4": 15
}

for camera, count in camera_counts.items():
    green_time = calculate_green_time(count)

    print(f"{camera}: {count} vehicles")
    print(f"Green signal: {green_time} seconds")
    print("--------------------------")