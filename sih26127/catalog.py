"""
catalog.py

DB-BACKED CATALOG: Area -> Street -> Signal (camera) hierarchy.

This is what powers the "Add-on Camera" wizard and the "Storage Pool"
view in the dashboard. Unlike config.py's AREAS/CAMERAS (which are
hardcoded defaults used to seed the very first run), everything in this
catalog can be added/edited at runtime through the dashboard -- e.g.
someone can add a brand-new Area ("Adyar"), a Street under it
("Lattice Bridge Road"), and a Signal/camera under that street, all
through the UI, without touching any code.

Hierarchy:
    Area            (= one storage pool / one local SQLite DB)
      └── Street     (a road within that area)
            └── Signal (a physical camera at a junction on that street)

Storage-pool mapping stays exactly as already built: one local DB per
AREA (data/db/areas/<area_id>.db). Streets are a organizational grouping
INSIDE an area for the catalog UI -- they don't get their own DB file,
since a street rarely needs to be scaled/backed-up independently of its
area, but the fusion engine's "local fast path" still works at the AREA
level as already implemented.
"""

import sqlite3
import re
import os
from config import GLOBAL_INDEX_DB, AREAS, CAMERAS


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "unnamed"


def get_conn():
    os.makedirs(os.path.dirname(GLOBAL_INDEX_DB), exist_ok=True)
    return sqlite3.connect(GLOBAL_INDEX_DB)


def init_catalog():
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS areas (
            area_id TEXT PRIMARY KEY,
            name TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS streets (
            street_id TEXT PRIMARY KEY,
            area_id TEXT,
            name TEXT,
            FOREIGN KEY (area_id) REFERENCES areas(area_id)
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            camera_id TEXT PRIMARY KEY,
            street_id TEXT,
            name TEXT,
            x REAL,
            y REAL,
            video_source TEXT,
            added_ts REAL,
            lat REAL,
            lon REAL,
            FOREIGN KEY (street_id) REFERENCES streets(street_id)
        )
    """)
    conn.commit()

    # Migration for DBs created before lat/lon existed (safe no-op otherwise).
    c.execute("PRAGMA table_info(signals)")
    existing_cols = {row[1] for row in c.fetchall()}
    if "lat" not in existing_cols:
        c.execute("ALTER TABLE signals ADD COLUMN lat REAL")
    if "lon" not in existing_cols:
        c.execute("ALTER TABLE signals ADD COLUMN lon REAL")
    conn.commit()

    # Seed from config.py defaults on first run only (won't duplicate/
    # overwrite anything already added through the UI).
    c.execute("SELECT COUNT(*) FROM areas")
    if c.fetchone()[0] == 0:
        import time
        for area_id, meta in AREAS.items():
            c.execute("INSERT INTO areas (area_id, name) VALUES (?, ?)", (area_id, meta["name"]))
            # one default street per seeded area, holding its original cameras
            street_id = f"{area_id}__main"
            c.execute("INSERT INTO streets (street_id, area_id, name) VALUES (?, ?, ?)",
                       (street_id, area_id, meta["name"]))
            for cam_id in meta["cameras"]:
                cam = CAMERAS[cam_id]
                c.execute("""INSERT INTO signals (camera_id, street_id, name, x, y, video_source, added_ts)
                             VALUES (?, ?, ?, ?, ?, ?, ?)""",
                           (cam_id, street_id, cam["name"], cam["x"], cam["y"], cam["video_source"], time.time()))
        conn.commit()

    conn.close()


# --------------------------------------------------------------------------
# Areas
# --------------------------------------------------------------------------

def add_area(name: str) -> str:
    area_id = _slugify(name)
    conn = get_conn()
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO areas (area_id, name) VALUES (?, ?)", (area_id, name))
    conn.commit()
    conn.close()

    # Provision the storage pool (local DB file) for this new area immediately.
    import storage
    storage.init_area_db(area_id)
    return area_id


def list_areas():
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT area_id, name FROM areas ORDER BY name")
    rows = c.fetchall()
    conn.close()
    return [{"area_id": r[0], "name": r[1]} for r in rows]


# --------------------------------------------------------------------------
# Streets
# --------------------------------------------------------------------------

def add_street(area_id: str, name: str) -> str:
    street_id = f"{area_id}__{_slugify(name)}"
    conn = get_conn()
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO streets (street_id, area_id, name) VALUES (?, ?, ?)",
               (street_id, area_id, name))
    conn.commit()
    conn.close()
    return street_id


def list_streets(area_id: str = None):
    conn = get_conn()
    c = conn.cursor()
    if area_id:
        c.execute("SELECT street_id, area_id, name FROM streets WHERE area_id=? ORDER BY name", (area_id,))
    else:
        c.execute("SELECT street_id, area_id, name FROM streets ORDER BY name")
    rows = c.fetchall()
    conn.close()
    return [{"street_id": r[0], "area_id": r[1], "name": r[2]} for r in rows]


# --------------------------------------------------------------------------
# Signals (cameras)
# --------------------------------------------------------------------------

def add_signal(street_id: str, name: str, x: float, y: float, video_source: str, lat: float = None, lon: float = None) -> str:
    """lat/lon are optional real-world GPS coordinates. When set, the
    routing_api integration uses them to fetch real road distance/duration
    between this signal and others via OSRM, instead of the hardcoded
    config.ROUTE_DISTANCE_M table."""
    import time
    # generate a stable camera_id
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM signals")
    n = c.fetchone()[0]
    camera_id = f"CAM{n + 1:02d}"
    c.execute("""INSERT INTO signals (camera_id, street_id, name, x, y, video_source, added_ts, lat, lon)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
               (camera_id, street_id, name, x, y, video_source, time.time(), lat, lon))
    conn.commit()
    conn.close()
    return camera_id


def list_signals(street_id: str = None):
    conn = get_conn()
    c = conn.cursor()
    if street_id:
        c.execute("SELECT camera_id, street_id, name, x, y, video_source, lat, lon FROM signals WHERE street_id=? ORDER BY name", (street_id,))
    else:
        c.execute("SELECT camera_id, street_id, name, x, y, video_source, lat, lon FROM signals ORDER BY name")
    rows = c.fetchall()
    conn.close()
    return [{"camera_id": r[0], "street_id": r[1], "name": r[2], "x": r[3], "y": r[4],
             "video_source": r[5], "lat": r[6], "lon": r[7]} for r in rows]


def get_signal_coords(camera_id: str):
    """Returns (lat, lon) for a camera, or None if not set. Used by
    violations.py to decide whether real routing (OSRM) is possible for a
    given camera pair."""
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT lat, lon FROM signals WHERE camera_id=?", (camera_id,))
    row = c.fetchone()
    conn.close()
    if row and row[0] is not None and row[1] is not None:
        return (row[0], row[1])
    return None


def get_full_catalog():
    """Nested Area -> Street -> Signal tree, for the dashboard's catalog view."""
    areas = list_areas()
    streets = list_streets()
    signals = list_signals()

    tree = []
    for area in areas:
        area_streets = [s for s in streets if s["area_id"] == area["area_id"]]
        street_nodes = []
        for st in area_streets:
            st_signals = [sig for sig in signals if sig["street_id"] == st["street_id"]]
            street_nodes.append({**st, "signals": st_signals})
        tree.append({**area, "streets": street_nodes})
    return tree


def get_area_for_camera(camera_id: str):
    """Catalog-backed replacement for config.get_area_for_camera -- looks up
    the live DB catalog (which reflects any cameras added via the dashboard),
    falling back to config.py's static map for cameras seeded before the
    catalog existed."""
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        SELECT streets.area_id FROM signals
        JOIN streets ON signals.street_id = streets.street_id
        WHERE signals.camera_id = ?
    """, (camera_id,))
    row = c.fetchone()
    conn.close()
    if row:
        return row[0]
    # fallback for safety
    from config import get_area_for_camera as static_lookup
    return static_lookup(camera_id)
