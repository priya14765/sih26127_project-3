"""
storage.py

AREA-SHARDED STORAGE (catalog-aware).

Each AREA (road/street/zone -- see catalog.py) gets its own local SQLite
file under data/db/areas/. This keeps per-area queries fast and lets
areas be scaled/maintained independently, exactly like a real city
deployment would shard by ward or corridor. Areas can be added at RUNTIME
through the dashboard's "Add-on Camera" wizard (catalog.add_area()) --
this file does not hardcode which areas exist; it always asks catalog.py.

Two tiers:
  1. LOCAL area DB (data/db/areas/<area_id>.db)
     - full detail: sightings (bbox, embedding, plate)
     - used for fast same-road matching (the common case)

  2. GLOBAL INDEX (data/db/global_index.db)
     - vehicle_registry: authoritative plate/first-seen/last-seen per vehicle
     - global_sightings: lightweight fingerprint per sighting, used ONLY to
       detect a vehicle crossing FROM one area INTO another
     - also hosts the catalog tables (areas/streets/signals) -- see catalog.py

This mirrors a standard distributed-systems pattern: process/store locally
by default, sync a thin fingerprint to a shared index only for the
cross-boundary case.
"""

import sqlite3
import json
import os
import numpy as np

from config import AREA_DB_DIR, GLOBAL_INDEX_DB


# --------------------------------------------------------------------------
# Connection helpers
# --------------------------------------------------------------------------

def _area_db_path(area_id: str) -> str:
    return os.path.join(AREA_DB_DIR, f"{area_id}.db")


def get_area_conn(area_id: str):
    os.makedirs(AREA_DB_DIR, exist_ok=True)
    return sqlite3.connect(_area_db_path(area_id))


def get_global_conn():
    os.makedirs(os.path.dirname(GLOBAL_INDEX_DB), exist_ok=True)
    return sqlite3.connect(GLOBAL_INDEX_DB)


# --------------------------------------------------------------------------
# Schema init
# --------------------------------------------------------------------------

def init_area_db(area_id: str):
    """Provision the local storage pool (DB file) for one area. Safe to
    call multiple times (CREATE TABLE IF NOT EXISTS) -- this is also what
    gets called when a brand-new area is added via the dashboard."""
    conn = get_area_conn(area_id)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sightings (
            sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER,          -- GLOBAL vehicle id (see global_index.db)
            camera_id TEXT,
            plate_text TEXT,
            plate_confident INTEGER,
            embedding BLOB,
            timestamp REAL,
            bbox TEXT
        )
    """)
    conn.commit()
    conn.close()


def init_global_index():
    conn = get_global_conn()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS vehicle_registry (
            vehicle_id INTEGER PRIMARY KEY AUTOINCREMENT,
            best_plate TEXT,
            home_area TEXT,
            first_seen_ts REAL,
            last_seen_ts REAL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS global_sightings (
            global_sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER,
            area_id TEXT,
            camera_id TEXT,
            plate_text TEXT,
            plate_confident INTEGER,
            embedding BLOB,
            timestamp REAL
        )
    """)
    conn.commit()
    conn.close()


def init_all_dbs():
    """Call once at startup: creates the global index + catalog tables +
    every currently-known area's local DB (including any added at runtime
    on a previous run)."""
    init_global_index()
    import catalog
    catalog.init_catalog()
    for area in catalog.list_areas():
        init_area_db(area["area_id"])


def list_storage_pools():
    """Returns per-area storage pool stats for the dashboard's Storage Pool
    tab: DB file path, size on disk, and how many sightings it holds."""
    import catalog
    pools = []
    for area in catalog.list_areas():
        area_id = area["area_id"]
        path = _area_db_path(area_id)
        size_kb = round(os.path.getsize(path) / 1024, 1) if os.path.exists(path) else 0.0
        sighting_count = 0
        if os.path.exists(path):
            conn = get_area_conn(area_id)
            sighting_count = conn.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
            conn.close()
        streets = catalog.list_streets(area_id)
        signals = catalog.list_signals()
        signal_count = sum(1 for s in signals if s["street_id"] in [st["street_id"] for st in streets])
        pools.append({
            "area_id": area_id, "area_name": area["name"],
            "db_path": path, "size_kb": size_kb,
            "sighting_count": sighting_count,
            "street_count": len(streets), "signal_count": signal_count,
        })
    return pools


# --------------------------------------------------------------------------
# Vehicle registry (global, authoritative)
# --------------------------------------------------------------------------

def create_global_vehicle(plate_text, ts, home_area) -> int:
    conn = get_global_conn()
    c = conn.cursor()
    c.execute("INSERT INTO vehicle_registry (best_plate, home_area, first_seen_ts, last_seen_ts) VALUES (?, ?, ?, ?)",
               (plate_text, home_area, ts, ts))
    conn.commit()
    vid = c.lastrowid
    conn.close()
    return vid


def update_vehicle_last_seen(vehicle_id, ts, plate_text=None):
    conn = get_global_conn()
    c = conn.cursor()
    if plate_text:
        c.execute("UPDATE vehicle_registry SET last_seen_ts=?, best_plate=? WHERE vehicle_id=?",
                   (ts, plate_text, vehicle_id))
    else:
        c.execute("UPDATE vehicle_registry SET last_seen_ts=? WHERE vehicle_id=?", (ts, vehicle_id))
    conn.commit()
    conn.close()


# --------------------------------------------------------------------------
# Writing a sighting: goes to the LOCAL area DB (full detail) + a lightweight
# copy to the GLOBAL INDEX (for future cross-area lookups)
# --------------------------------------------------------------------------

def add_sighting(vehicle_id, camera_id, plate_text, plate_confident, embedding, ts, bbox):
    import catalog
    area_id = catalog.get_area_for_camera(camera_id)
    emb_bytes = embedding.tobytes() if embedding is not None else None

    # 1) full record -> local area DB
    conn = get_area_conn(area_id)
    c = conn.cursor()
    c.execute("""
        INSERT INTO sightings (vehicle_id, camera_id, plate_text, plate_confident, embedding, timestamp, bbox)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (vehicle_id, camera_id, plate_text, int(plate_confident), emb_bytes, ts, json.dumps(bbox)))
    conn.commit()
    conn.close()

    # 2) lightweight fingerprint -> global index (enables cross-area matching)
    gconn = get_global_conn()
    gc = gconn.cursor()
    gc.execute("""
        INSERT INTO global_sightings (vehicle_id, area_id, camera_id, plate_text, plate_confident, embedding, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (vehicle_id, area_id, camera_id, plate_text, int(plate_confident), emb_bytes, ts))
    gconn.commit()
    gconn.close()


# --------------------------------------------------------------------------
# Fusion engine read paths
# --------------------------------------------------------------------------

def _rows_to_dicts(rows, has_area_col):
    results = []
    for r in rows:
        if has_area_col:
            sid, vid, area, cam, plate, conf, emb, ts = r
        else:
            sid, vid, cam, plate, conf, emb, ts = r
            area = None
        results.append({
            "sighting_id": sid, "vehicle_id": vid, "area_id": area, "camera_id": cam,
            "plate_text": plate, "plate_confident": bool(conf),
            "embedding": np.frombuffer(emb, dtype=np.float32) if emb is not None else None,
            "timestamp": ts,
        })
    return results


def get_recent_local_sightings(area_id, within_seconds, now_ts, exclude_camera=None):
    """FAST PATH: check only this area's own local DB -- the common case,
    since most vehicles are matched against a camera on the same road."""
    conn = get_area_conn(area_id)
    c = conn.cursor()
    query = "SELECT sighting_id, vehicle_id, camera_id, plate_text, plate_confident, embedding, timestamp FROM sightings WHERE timestamp >= ?"
    params = [now_ts - within_seconds]
    if exclude_camera:
        query += " AND camera_id != ?"
        params.append(exclude_camera)
    c.execute(query, params)
    rows = c.fetchall()
    conn.close()
    return _rows_to_dicts(rows, has_area_col=False)


def get_recent_global_sightings(within_seconds, now_ts, exclude_area=None):
    """SLOW/FALLBACK PATH: only queried when no local match was found --
    checks the lightweight global index for a vehicle that recently arrived
    from a DIFFERENT area (cross-road/cross-street boundary crossing)."""
    conn = get_global_conn()
    c = conn.cursor()
    query = "SELECT global_sighting_id, vehicle_id, area_id, camera_id, plate_text, plate_confident, embedding, timestamp FROM global_sightings WHERE timestamp >= ?"
    params = [now_ts - within_seconds]
    if exclude_area:
        query += " AND area_id != ?"
        params.append(exclude_area)
    c.execute(query, params)
    rows = c.fetchall()
    conn.close()
    return _rows_to_dicts(rows, has_area_col=True)


# --------------------------------------------------------------------------
# Aggregation for analytics / dashboard (reads across ALL area DBs)
# --------------------------------------------------------------------------

def get_all_trajectories():
    """Returns {vehicle_id: {plate, sightings: [...sorted by time]}} by
    merging sightings from EVERY area DB, keyed by the shared global
    vehicle_id. This is the one place that deliberately fans out across
    all shards -- fine for a dashboard refresh, not on the hot fusion path."""
    import catalog
    conn = get_global_conn()
    c = conn.cursor()
    c.execute("SELECT vehicle_id, best_plate FROM vehicle_registry")
    plate_by_vehicle = {row[0]: row[1] for row in c.fetchall()}
    conn.close()

    trajectories = {vid: {"plate": plate, "sightings": []} for vid, plate in plate_by_vehicle.items()}

    for area in catalog.list_areas():
        area_id = area["area_id"]
        path = _area_db_path(area_id)
        if not os.path.exists(path):
            continue
        conn = get_area_conn(area_id)
        c = conn.cursor()
        c.execute("SELECT vehicle_id, camera_id, timestamp, plate_text, plate_confident FROM sightings")
        for vid, cam, ts, plate_text, confident in c.fetchall():
            if vid not in trajectories:
                trajectories[vid] = {"plate": plate_by_vehicle.get(vid, "UNKNOWN"), "sightings": []}
            trajectories[vid]["sightings"].append({
                "camera_id": cam, "area_id": area_id, "timestamp": ts,
                "plate_text": plate_text, "plate_confident": bool(confident),
            })
        conn.close()

    for vid in trajectories:
        trajectories[vid]["sightings"].sort(key=lambda s: s["timestamp"])

    return trajectories


def get_od_matrix():
    """Origin-Destination matrix: counts of consecutive camera-to-camera
    transitions across all stitched trajectories (works seamlessly across
    area boundaries since get_all_trajectories() already merged everything)."""
    trajectories = get_all_trajectories()
    od_counts = {}
    for vid, data in trajectories.items():
        sightings = data["sightings"]
        for i in range(len(sightings) - 1):
            origin = sightings[i]["camera_id"]
            dest = sightings[i + 1]["camera_id"]
            travel_time = sightings[i + 1]["timestamp"] - sightings[i]["timestamp"]
            key = (origin, dest)
            od_counts.setdefault(key, {"count": 0, "travel_times": []})
            od_counts[key]["count"] += 1
            od_counts[key]["travel_times"].append(travel_time)
    return od_counts
