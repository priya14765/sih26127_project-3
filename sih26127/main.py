"""
main.py

Orchestrator: runs the full pipeline across ALL configured camera feeds and
stitches results together via the fusion engine.

For a live deployment, each camera would run detection in its own
process/thread (or on an edge device) and push sightings to a shared queue
(Kafka/Redis) that the fusion engine consumes centrally. For this demo we
process cameras sequentially/interleaved by timestamp to keep the code
simple and dependency-free -- the fusion logic itself is identical either
way.

USAGE:
    python main.py

Reads videos from config.CAMERAS, detects+tracks+reads plates+embeds
appearance for every vehicle in every frame, feeds each detection into the
fusion engine, and prints a live log of matches. At the end, prints the
reconstructed trajectories and analytics summary.
"""

import cv2
import time
from config import CAMERAS, DETECTION_BACKEND
from vehicle_detector import VehicleDetector
from plate_reader import read_plate_text
from reid_embedding import embed
import fusion_engine
import storage
import analytics
import violations
import catalog


def process_camera(camera_id, video_path, sim_fps=20):
    """Process one camera's full video, generating a stream of
    (timestamp, camera_id, plate_text, plate_confident, embedding, bbox)
    events fed straight into the fusion engine.

    `sim_fps` is used to convert frame_idx -> a simulated wall-clock
    timestamp, since we're replaying pre-recorded video rather than reading
    a live feed with real timestamps.
    """
    detector = VehicleDetector(backend=DETECTION_BACKEND)
    print(f"  [detector backend] {detector.backend_name}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Could not open {video_path} for {camera_id} -- skipping")
        return []

    events = []
    frame_idx = 0
    already_read_track = {}  # track_id -> last frame we OCR'd it (avoid re-OCR every frame)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame, frame_idx)
        ts = frame_idx / sim_fps

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            x1, y1 = max(0, x1), max(0, y1)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Only OCR every ~5 frames per track to save compute (plate text
            # doesn't change frame to frame for the same tracked vehicle).
            last_read = already_read_track.get(det.track_id, -999)
            if frame_idx - last_read >= 5:
                plate_text, plate_confident = read_plate_text(crop)
                already_read_track[det.track_id] = frame_idx
            else:
                plate_text, plate_confident = "", False

            appearance_vec = embed(crop)

            events.append({
                "camera_id": camera_id,
                "timestamp": ts,
                "plate_text": plate_text,
                "plate_confident": plate_confident,
                "embedding": appearance_vec,
                "bbox": det.bbox,
                "local_track_id": det.track_id,
            })

        frame_idx += 1

    cap.release()
    return events


def run_pipeline():
    storage.init_all_dbs()

    print("=" * 70)
    print("SIH26127 -- Multi-Camera ANPR Trajectory Tracking Pipeline")
    print("=" * 70)

    all_events = []
    all_signals = catalog.list_signals()
    for sig in all_signals:
        cam_id, meta_name, video_source = sig["camera_id"], sig["name"], sig["video_source"]
        print(f"\n[Processing] {cam_id} ({meta_name}) -> {video_source}")
        events = process_camera(cam_id, video_source)
        print(f"  -> {len(events)} raw detection events")
        all_events.extend(events)

    # Merge all cameras' events in timestamp order and feed the fusion
    # engine sequentially -- this simulates a central fusion service
    # consuming a time-ordered stream from every camera in the city.
    all_events.sort(key=lambda e: e["timestamp"])

    # De-duplicate to one event per (camera, local_track_id) per ~1s window,
    # so we don't spam the fusion engine with dozens of near-identical
    # per-frame events for the same crossing.
    fused_seen = set()
    print(f"\n[Fusion] Feeding {len(all_events)} events into cross-camera fusion engine...\n")
    match_log = []
    for ev in all_events:
        dedup_key = (ev["camera_id"], ev["local_track_id"], int(ev["timestamp"]))
        if dedup_key in fused_seen:
            continue
        fused_seen.add(dedup_key)

        vehicle_id, reason = fusion_engine.resolve_sighting(
            camera_id=ev["camera_id"],
            timestamp=ev["timestamp"],
            plate_text=ev["plate_text"],
            plate_confident=ev["plate_confident"],
            embedding=ev["embedding"],
            bbox=ev["bbox"],
        )
        log_line = f"  t={ev['timestamp']:6.1f}s  {ev['camera_id']}  plate='{ev['plate_text']}'  -> vehicle_id={vehicle_id}  ({reason})"
        match_log.append(log_line)

    # Print only the "interesting" lines (new vehicle / matched vehicle),
    # collapsed to avoid flooding the console with duplicate frame hits.
    for line in match_log:
        print(line)

    print("\n" + "=" * 70)
    print("RECONSTRUCTED CITY-WIDE TRAJECTORIES")
    print("=" * 70)
    trajectories = storage.get_all_trajectories()
    for vid, data in trajectories.items():
        cams_visited = " -> ".join(f"{s['camera_id']}@{s['timestamp']:.1f}s" for s in data["sightings"])
        print(f"Vehicle #{vid}  [plate: {data['plate']}]\n   route: {cams_visited}\n")

    print("=" * 70)
    print("ANALYTICS SUMMARY")
    print("=" * 70)
    print(analytics.fleet_summary())
    print("\nOD Matrix (top routes):")
    for row in analytics.build_od_summary():
        print(f"  {row['origin']} -> {row['destination']}: "
              f"{row['vehicle_count']} vehicle(s), "
              f"avg travel {row['avg_travel_time_sec']}s")

    print("\n" + "=" * 70)
    print("AUTOMATIC VIOLATION DETECTION (AI-flagged, pending human review)")
    print("=" * 70)
    new_flags = violations.detect_overspeeding_violations()
    print(f"{new_flags} new violation(s) auto-detected this run.")
    for v in violations.list_violations():
        print(f"  [{v['status']}] Vehicle #{v['vehicle_id']} ({v['plate_text']}) -- "
              f"{v['violation_type']}: {v['measured_speed_kmph']} km/h "
              f"(limit {v['speed_limit_kmph']} km/h) on {v['origin_camera']}->{v['dest_camera']} "
              f"[{v['violation_date']}]")

    print("\nDone. Run `python dashboard/app.py` to view results in the web dashboard.")


if __name__ == "__main__":
    run_pipeline()
