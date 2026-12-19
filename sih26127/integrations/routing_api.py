"""
integrations/routing_api.py

API #1: OSRM (Open Source Routing Machine) -- real road distance/duration
between two GPS points. Free, no API key required.

WHY THIS MATTERS FOR THE PROJECT:
  The AI violation detector (violations.py) needs to know the real road
  distance between two signals to estimate a vehicle's speed from travel
  time. Previously this came from a hardcoded table
  (config.ROUTE_DISTANCE_M) that someone has to fill in by hand for every
  camera pair -- doesn't scale, and isn't the ACTUAL road distance (which
  matters, since roads aren't straight lines).

  This module calls the public OSRM demo server to get the real
  driving-route distance between two lat/lon points. It requires each
  camera (Signal) in the catalog to have real-world latitude/longitude set
  -- see catalog.add_signal(..., lat=..., lon=...).

MOCK MODE (default, no setup required):
  If a camera pair doesn't have lat/lon set, OR the OSRM request fails
  (no internet, server down, etc.), this module transparently falls back
  to config.route_distance_lookup() -- the original hardcoded table. This
  means the whole pipeline keeps working offline with zero configuration;
  real routing is a pure upgrade when GPS coordinates are available.

TO USE THE REAL API:
  1. Add real lat/lon when registering a signal:
       catalog.add_signal(street_id, name, x, y, video_source, lat=13.0007, lon=80.2668)
  2. That's it -- no API key needed. OSRM's public demo server
     (router.project-osrm.org) is free for light/demo use.
  3. For production, self-host OSRM or use Google Maps Distance Matrix API
     (paid, needs an API key) -- swap the request in `_call_osrm()` only;
     everything else in this file stays the same.
"""

import requests
from config import route_distance_lookup

OSRM_BASE_URL = "http://router.project-osrm.org/route/v1/driving"
REQUEST_TIMEOUT_SEC = 4


def _call_osrm(lat1, lon1, lat2, lon2):
    """Calls the public OSRM server. Returns (distance_m, duration_s) or
    None on any failure (no internet, bad response, server error, etc.)."""
    url = f"{OSRM_BASE_URL}/{lon1},{lat1};{lon2},{lat2}?overview=false"
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT_SEC)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "Ok" or not data.get("routes"):
            return None
        route = data["routes"][0]
        return route["distance"], route["duration"]  # meters, seconds
    except (requests.RequestException, KeyError, ValueError, IndexError):
        return None


def get_route_distance_m(cam_a_id, cam_b_id, cam_a_coords=None, cam_b_coords=None):
    """
    Main entry point used by violations.py.

    cam_a_coords / cam_b_coords: optional (lat, lon) tuples. If both are
    provided, tries the real OSRM API first. Falls back to the static
    config table if coordinates are missing or the API call fails.

    Returns: distance in meters (float), or None if no distance could be
    determined at all (neither real API nor static table has this pair).
    """
    if cam_a_coords and cam_b_coords:
        result = _call_osrm(cam_a_coords[0], cam_a_coords[1], cam_b_coords[0], cam_b_coords[1])
        if result is not None:
            distance_m, _duration_s = result
            return distance_m
        # fall through to static table on API failure

    return route_distance_lookup(cam_a_id, cam_b_id)
