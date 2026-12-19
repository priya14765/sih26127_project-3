"""
violations.py

AUTOMATIC VIOLATION DETECTION ("AI integration to put fine").

IMPORTANT DESIGN DECISION (explain this to SIH judges):
  This module AUTO-DETECTS and FLAGS likely violations from the stitched
  trajectory data the fusion engine already produces -- it does NOT
  auto-issue a legal fine. Every real deployed e-challan system in India
  (ITMS/NIC, state deployments) still requires a verification/review step
  before a challan is sent to a vehicle owner. So every record this module
  creates has status "AUTO-DETECTED - PENDING REVIEW" and would, in a real
  deployment, sit in a traffic-police review queue before becoming an
  actual challan.

CURRENT RULE IMPLEMENTED: Overspeeding between two cameras.
  average_speed = route_distance_m(cam_a, cam_b) / travel_time_seconds
  -> flagged if average_speed > SPEED_LIMIT_KMPH

This is deliberately simple (a proof-of-concept rule) so it's easy to
extend: red-light-jump, wrong-way-travel, and stolen-vehicle-watchlist
hits all follow the same "detect from trajectory data -> write a FLAGGED
record -> await human review" pattern -- just swap the condition.
"""

import sqlite3
import time
import datetime
from config import SPEED_LIMIT_KMPH, GLOBAL_INDEX_DB
import storage
import catalog
from integrations import routing_api, notify_api


def init_violations_table():
    conn = storage.get_global_conn()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            violation_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER,
            plate_text TEXT,
            violation_type TEXT,
            origin_camera TEXT,
            dest_camera TEXT,
            measured_speed_kmph REAL,
            speed_limit_kmph REAL,
            detected_at REAL,
            violation_date TEXT,     -- YYYY-MM-DD, for day/month filtering
            status TEXT              -- 'AUTO-DETECTED - PENDING REVIEW' / 'CONFIRMED' / 'DISMISSED'
        )
    """)
    conn.commit()
    conn.close()


def _sim_ts_to_real_date(sim_timestamp_sec):
    """The demo pipeline uses simulated seconds-since-video-start as its
    timestamp. For a believable day/month filterable fine list, we anchor
    that to real wall-clock 'now' -- in production this is simply the
    camera's real capture timestamp, no conversion needed."""
    real_dt = datetime.datetime.now() - datetime.timedelta(seconds=max(0, 300 - sim_timestamp_sec))
    return real_dt


def detect_overspeeding_violations():
    """Scans all stitched trajectories for camera-pair legs that imply an
    average speed above SPEED_LIMIT_KMPH, and inserts a flagged violation
    record for each one found (skipping ones already recorded)."""
    init_violations_table()
    trajectories = storage.get_all_trajectories()

    conn = storage.get_global_conn()
    c = conn.cursor()
    c.execute("SELECT vehicle_id, origin_camera, dest_camera FROM violations")
    already_flagged = set(c.fetchall())

    new_flags = 0
    for vid, data in trajectories.items():
        sightings = data["sightings"]
        for i in range(len(sightings) - 1):
            origin = sightings[i]["camera_id"]
            dest = sightings[i + 1]["camera_id"]
            if (vid, origin, dest) in already_flagged:
                continue

            dt_seconds = sightings[i + 1]["timestamp"] - sightings[i]["timestamp"]

            # API #1 (OSRM): try real road distance if both cameras have
            # GPS coordinates set in the catalog; otherwise this falls
            # back to the static config table automatically.
            coords_origin = catalog.get_signal_coords(origin)
            coords_dest = catalog.get_signal_coords(dest)
            distance_m = routing_api.get_route_distance_m(origin, dest, coords_origin, coords_dest)
            if distance_m is None or dt_seconds <= 0:
                continue

            speed_kmph = (distance_m / dt_seconds) * 3.6  # m/s -> km/h
            if speed_kmph > SPEED_LIMIT_KMPH:
                real_dt = _sim_ts_to_real_date(sightings[i + 1]["timestamp"])
                c.execute("""
                    INSERT INTO violations (vehicle_id, plate_text, violation_type, origin_camera,
                                             dest_camera, measured_speed_kmph, speed_limit_kmph,
                                             detected_at, violation_date, status)
                    VALUES (?, ?, 'Overspeeding', ?, ?, ?, ?, ?, ?, ?)
                """, (vid, data["plate"], origin, dest, round(speed_kmph, 1), SPEED_LIMIT_KMPH,
                       time.time(), real_dt.strftime("%Y-%m-%d"), "AUTO-DETECTED - PENDING REVIEW"))
                new_flags += 1

    conn.commit()
    conn.close()
    return new_flags


def list_violations(day=None, month=None, status=None):
    """day: 'YYYY-MM-DD', month: 'YYYY-MM' -- for the dashboard's Fines tab filters."""
    init_violations_table()
    conn = storage.get_global_conn()
    c = conn.cursor()
    query = "SELECT violation_id, vehicle_id, plate_text, violation_type, origin_camera, dest_camera, measured_speed_kmph, speed_limit_kmph, violation_date, status FROM violations WHERE 1=1"
    params = []
    if day:
        query += " AND violation_date = ?"
        params.append(day)
    if month:
        query += " AND violation_date LIKE ?"
        params.append(f"{month}%")
    if status:
        query += " AND status = ?"
        params.append(status)
    query += " ORDER BY violation_date DESC"
    c.execute(query, params)
    rows = c.fetchall()
    conn.close()

    return [{
        "violation_id": r[0], "vehicle_id": r[1], "plate_text": r[2], "violation_type": r[3],
        "origin_camera": r[4], "dest_camera": r[5], "measured_speed_kmph": r[6],
        "speed_limit_kmph": r[7], "violation_date": r[8], "status": r[9],
    } for r in rows]


def update_violation_status(violation_id, new_status):
    """Human review action: a traffic officer confirms or dismisses a
    flagged violation. Only 'CONFIRMED' violations would go on to become
    an actual e-challan in a real deployment.

    API #2 (Telegram): when a violation is CONFIRMED, sends an instant
    alert to the configured traffic-authority chat (or mock-logs it if no
    credentials are set -- see integrations/notify_api.py)."""
    conn = storage.get_global_conn()
    c = conn.cursor()
    c.execute("UPDATE violations SET status=? WHERE violation_id=?", (new_status, violation_id))
    conn.commit()
    conn.close()

    if new_status == "CONFIRMED":
        matches = [v for v in list_violations() if v["violation_id"] == violation_id]
        if matches:
            notify_api.send_violation_alert(matches[0])
