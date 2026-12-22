from collections import defaultdict

# Separate vehicle IDs for each camera
camera_tracks = defaultdict(set)

def update_vehicle_count(camera_id, track_ids):

    for track_id in track_ids:
        camera_tracks[camera_id].add(track_id)

    return len(camera_tracks[camera_id])


# Example test
print("Camera 1:", update_vehicle_count(1, [1, 2, 3, 4]))
print("Camera 1:", update_vehicle_count(1, [2, 3, 4, 5]))
print("Camera 2:", update_vehicle_count(2, [1, 2, 3]))


