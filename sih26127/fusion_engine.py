"""
fusion_engine.py

THE CORE NOVELTY OF THIS PROJECT.

Takes a new sighting (a vehicle detected at some camera, at some timestamp,
with a possibly-readable plate and an appearance embedding) and decides:
  (a) it's a vehicle we've already seen -> attach this sighting to that
      existing (global) vehicle identity, OR
  (b) it's a brand-new vehicle -> register a new one.

MATCHING STRATEGY (now area-aware):
  1. Check the LOCAL area DB first (fast path -- e.g. another camera on
     the same Besant Nagar Main Road). This covers the large majority of
     matches, since most consecutive sightings of a vehicle happen on the
     same road/street.
  2. Only if no local match is found, fall back to the GLOBAL INDEX to
     check whether the vehicle just crossed in from a DIFFERENT area
     (e.g. it left Besant Nagar Main Road and just appeared on
     Kalakshetra Avenue).
  3. Within each candidate pool, apply the same signal priority as before:
       a. Exact/near-exact PLATE match (primary signal)
       b. Appearance Re-ID embedding similarity (fallback)
       c. Camera-adjacency + travel-time plausibility filter (rejects
          impossible matches regardless of which area the candidate came
          from)
"""

import difflib
from config import adjacency_lookup, REID_SIMILARITY_THRESHOLD
from reid_embedding import cosine_similarity
import storage
import catalog


def plate_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def is_travel_plausible(cam_a, cam_b, dt_seconds):
    window = adjacency_lookup(cam_a, cam_b)
    if window is None:
        # No direct adjacency defined between these two cameras -- be
        # conservative and reject (in production you'd compute this via a
        # shortest-path over the full road graph rather than a hardcoded
        # lookup table).
        return False
    min_t, max_t = window
    return min_t <= dt_seconds <= max_t


def _best_match_in_pool(candidates, camera_id, timestamp, plate_text, plate_confident, embedding):
    """Shared matching logic applied to either the local-area candidate
    pool or the cross-area global-index candidate pool."""
    best_match, best_score, match_reason = None, 0.0, None

    latest_by_vehicle = {}
    for cand in candidates:
        vid = cand["vehicle_id"]
        if vid not in latest_by_vehicle or cand["timestamp"] > latest_by_vehicle[vid]["timestamp"]:
            latest_by_vehicle[vid] = cand

    for vid, cand in latest_by_vehicle.items():
        dt = timestamp - cand["timestamp"]
        if dt < 0:
            continue
        if not is_travel_plausible(cand["camera_id"], camera_id, dt):
            continue  # physically impossible -> reject regardless of plate/appearance match

        if plate_confident and cand["plate_confident"]:
            score = plate_similarity(plate_text, cand["plate_text"])
            if score > 0.85 and score > best_score:
                best_match, best_score, match_reason = vid, score, f"plate match ({score:.2f})"
                continue

        if embedding is not None and cand["embedding"] is not None:
            sim = cosine_similarity(embedding, cand["embedding"])
            if sim > REID_SIMILARITY_THRESHOLD and sim > best_score:
                best_match, best_score, match_reason = vid, sim, f"re-id match ({sim:.2f})"

    return best_match, match_reason


def resolve_sighting(camera_id, timestamp, plate_text, plate_confident, embedding, bbox,
                      lookback_seconds=300):
    """
    Main fusion entry point. Call this once per new detection.
    Returns (vehicle_id, reason_string).
    """
    area_id = catalog.get_area_for_camera(camera_id)

    # --- Step 1: fast path -- try to match within the SAME area first ---
    local_candidates = storage.get_recent_local_sightings(area_id, lookback_seconds, timestamp,
                                                           exclude_camera=camera_id)
    match, reason = _best_match_in_pool(local_candidates, camera_id, timestamp,
                                         plate_text, plate_confident, embedding)
    if match is not None:
        storage.update_vehicle_last_seen(match, timestamp, plate_text if plate_confident else None)
        storage.add_sighting(match, camera_id, plate_text, plate_confident, embedding, timestamp, bbox)
        return match, f"local match [{area_id}]: {reason}"

    # --- Step 2: fallback -- check the GLOBAL INDEX for a cross-area arrival ---
    global_candidates = storage.get_recent_global_sightings(lookback_seconds, timestamp,
                                                             exclude_area=area_id)
    match, reason = _best_match_in_pool(global_candidates, camera_id, timestamp,
                                         plate_text, plate_confident, embedding)
    if match is not None:
        storage.update_vehicle_last_seen(match, timestamp, plate_text if plate_confident else None)
        storage.add_sighting(match, camera_id, plate_text, plate_confident, embedding, timestamp, bbox)
        return match, f"cross-area match: {reason}"

    # --- Step 3: no match anywhere -> brand-new vehicle identity ---
    new_vid = storage.create_global_vehicle(plate_text if plate_confident else "UNKNOWN", timestamp, area_id)
    storage.add_sighting(new_vid, camera_id, plate_text, plate_confident, embedding, timestamp, bbox)
    return new_vid, f"new vehicle [{area_id}]"
