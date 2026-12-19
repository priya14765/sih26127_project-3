"""
config.py
Central configuration: camera registry, AREA (road/street) sharding map,
and the city adjacency graph.

In a real deployment this would be loaded from a DB / GIS system.

--------------------------------------------------------------------------
AREA-BASED STORAGE SHARDING
--------------------------------------------------------------------------
Instead of one giant database for every camera in the city, storage is
split by AREA (a road / street / neighborhood zone) -- e.g. Besant Nagar
Main Road, Kalakshetra Avenue, Elliot's Beach Road. Each area gets its own
local SQLite database under data/db/areas/<area_id>.db.

Why this is a good design:
  - A camera on Kalakshetra Avenue almost always only needs to check other
    Kalakshetra Avenue cameras for a match -- LOCAL queries stay fast and
    small even as the city grows to hundreds of cameras.
  - Areas can be deployed/scaled/maintained independently (e.g. one
    ward's DB can be backed up, migrated, or taken offline without
    touching others).
  - Cross-area trips (a vehicle leaving Besant Nagar and entering
    Kalakshetra Avenue) are still stitched correctly via a small shared
    GLOBAL INDEX (see storage.py) that only stores a lightweight
    fingerprint per sighting -- not the full detail -- so it stays cheap
    even at city scale.
--------------------------------------------------------------------------
"""

CAMERAS = {
    "CAM01": {"name": "Besant Nagar Main Rd - Junction 1", "x": 100, "y": 150, "video_source": "data/videos/cam01.mp4"},
    "CAM02": {"name": "Besant Nagar Main Rd - Junction 2", "x": 300, "y": 120, "video_source": "data/videos/cam02.mp4"},
    "CAM03": {"name": "Kalakshetra Avenue - Circle",       "x": 550, "y": 250, "video_source": "data/videos/cam03.mp4"},
    "CAM04": {"name": "Elliot's Beach Road - Junction",    "x": 500, "y": 480, "video_source": "data/videos/cam04.mp4"},
}

# ---- AREA (road/street) sharding map ----
# Each area = one independent local database. Group cameras that sit on
# the same road/street/neighborhood together.
AREAS = {
    "besant_nagar_main_rd": {
        "name": "Besant Nagar Main Road",
        "cameras": ["CAM01", "CAM02"],
    },
    "kalakshetra_avenue": {
        "name": "Kalakshetra Avenue",
        "cameras": ["CAM03"],
    },
    "elliots_beach_rd": {
        "name": "Elliot's Beach Road",
        "cameras": ["CAM04"],
    },
}


def get_area_for_camera(camera_id: str):
    """Look up which area/road a given camera belongs to."""
    for area_id, meta in AREAS.items():
        if camera_id in meta["cameras"]:
            return area_id
    raise ValueError(f"Camera {camera_id} is not assigned to any AREA in config.py")


# Camera adjacency graph: which camera pairs are physically "reachable" from
# one another (regardless of which area they belong to), and the plausible
# min/max travel time (seconds) between them. Used by the Fusion Engine to
# REJECT impossible matches -- this works the same whether the two cameras
# are in the same area's local DB or different areas' DBs.
CAMERA_ADJACENCY = {
    ("CAM01", "CAM02"): (5, 120),      # same area (Besant Nagar Main Rd)
    ("CAM02", "CAM03"): (5, 150),      # crosses into Kalakshetra Avenue
    ("CAM03", "CAM04"): (5, 130),      # crosses into Elliot's Beach Rd
    ("CAM01", "CAM04"): (10, 200),
    ("CAM02", "CAM04"): (10, 220),
    ("CAM01", "CAM03"): (10, 240),
}


def adjacency_lookup(cam_a: str, cam_b: str):
    """Return (min_sec, max_sec) plausible travel window between two cameras,
    or None if the pair has no direct adjacency defined."""
    if cam_a == cam_b:
        return (0, 0)
    key = (cam_a, cam_b) if (cam_a, cam_b) in CAMERA_ADJACENCY else (cam_b, cam_a)
    return CAMERA_ADJACENCY.get(key)

# ---- Pipeline tuning parameters ----
REID_SIMILARITY_THRESHOLD = 0.80   # cosine similarity above which we consider a Re-ID match
PLATE_CONFIDENCE_MIN_CHARS = 4     # min OCR chars required to trust a plate read

# ---- Vehicle detection backend ----
# "classical" -- forces MOG2 background subtraction. Use this for this
#     project's bundled synthetic cartoon-rectangle demo videos: a real
#     trained neural network correctly does NOT recognize hand-drawn
#     shapes as vehicles (that's the model working correctly), so the AI
#     backend produces zero detections on synthetic data by design.
# "ai" -- forces the real MobileNet-SSD deep learning detector
#     (see vehicle_detector.py). Use this for real camera footage.
# "auto" -- tries AI first, falls back to classical only if the model
#     files are missing.
DETECTION_BACKEND = "classical"

# ---- Storage locations ----
AREA_DB_DIR = "data/db/areas"                       # one .db file per AREA
GLOBAL_INDEX_DB = "data/db/global_index.db"         # lightweight cross-area index

# --------------------------------------------------------------------------
# AUTOMATIC VIOLATION DETECTION (overspeeding)
# --------------------------------------------------------------------------
# For each camera pair, the approximate real-world road distance (meters)
# between them. Combined with the travel time the fusion engine already
# measures between two sightings, this gives an estimated average speed --
# used by violations.py to auto-FLAG (not auto-issue) overspeeding.
#
# In production this distance would come from the GIS road-network graph,
# not a hardcoded table.
ROUTE_DISTANCE_M = {
    ("CAM01", "CAM02"): 90,
    ("CAM02", "CAM03"): 120,
    ("CAM03", "CAM04"): 90,
    ("CAM01", "CAM04"): 200,
    ("CAM02", "CAM04"): 170,
    ("CAM01", "CAM03"): 150,
}

SPEED_LIMIT_KMPH = 40   # posted urban speed limit used for the violation demo


def route_distance_lookup(cam_a: str, cam_b: str):
    key = (cam_a, cam_b) if (cam_a, cam_b) in ROUTE_DISTANCE_M else (cam_b, cam_a)
    return ROUTE_DISTANCE_M.get(key)
