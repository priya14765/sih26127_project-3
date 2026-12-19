"""
analytics.py

Turns stitched trajectories (storage.get_all_trajectories) into the
"Urban Traffic Analytics" outputs the PS asks for:
  - OD (Origin-Destination) matrix between camera pairs
  - Average / min / max travel time per route segment
  - Per-camera traffic volume (how many distinct vehicles passed each camera)
  - Simple congestion signal: volume per camera in the observed window
"""

import storage


def build_od_summary():
    od = storage.get_od_matrix()
    summary = []
    for (origin, dest), data in od.items():
        times = data["travel_times"]
        summary.append({
            "origin": origin,
            "destination": dest,
            "vehicle_count": data["count"],
            "avg_travel_time_sec": round(sum(times) / len(times), 1) if times else None,
            "min_travel_time_sec": round(min(times), 1) if times else None,
            "max_travel_time_sec": round(max(times), 1) if times else None,
        })
    summary.sort(key=lambda r: -r["vehicle_count"])
    return summary


def per_camera_volume():
    trajectories = storage.get_all_trajectories()
    volume = {}
    for vid, data in trajectories.items():
        seen_cams = set(s["camera_id"] for s in data["sightings"])
        for cam in seen_cams:
            volume[cam] = volume.get(cam, 0) + 1
    return volume


def fleet_summary():
    trajectories = storage.get_all_trajectories()
    total_vehicles = len(trajectories)
    multi_camera_vehicles = sum(1 for v in trajectories.values() if len(set(s["camera_id"] for s in v["sightings"])) > 1)
    return {
        "total_unique_vehicles": total_vehicles,
        "vehicles_tracked_across_multiple_cameras": multi_camera_vehicles,
        "single_camera_only": total_vehicles - multi_camera_vehicles,
    }
