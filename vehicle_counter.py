
from collections import defaultdict

# Store unique vehicle IDs separately for each camera
camera_tracks = defaultdict(set)


def update_vehicle_count(camera_id, track_ids):
    """
    Update unique vehicle count for a camera.
    Repeated IDs are not counted again.
    """

    for track_id in track_ids:
        if track_id is not None:
            camera_tracks[camera_id].add(int(track_id))

    return len(camera_tracks[camera_id])


def get_vehicle_count(camera_id):
    return len(camera_tracks[camera_id])


def get_all_camera_counts():
    return {
        camera_id: len(track_ids)
        for camera_id, track_ids in camera_tracks.items()
    }


def reset_camera(camera_id):
    camera_tracks[camera_id].clear()


# Display all four camera counts
def display_counts():
    total = 0

    for camera_id in range(1, 5):
        count = get_vehicle_count(camera_id)
        print(f"Camera {camera_id}: {count} unique vehicles")
        total += count

    print("-------------------------")
    print(f"TOTAL UNIQUE VEHICLES: {total}")