"""
dashboard/app.py

Flask backend for the full dashboard:
  - "/"           Welcome / intro page
  - "/dashboard"  Main dashboard: city map + trajectories + OD matrix
  - "/cameras"    Add-on Camera wizard (catalog: Area -> Street -> Signal)
  - "/storage"    Storage Pool view (one card per area's local DB)
  - "/fines"      AI-flagged violations list, filterable by day/month

Run with:  python dashboard/app.py
Then open: http://localhost:5000
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, render_template, jsonify, request
import storage
import analytics
import catalog
import violations

app = Flask(__name__)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/cameras")
def cameras_page():
    return render_template("cameras.html")


@app.route("/storage")
def storage_page():
    return render_template("storage.html")


@app.route("/fines")
def fines_page():
    return render_template("fines.html")


# --------------------------------------------------------------------------
# Dashboard data APIs
# --------------------------------------------------------------------------

@app.route("/api/cameras")
def api_cameras():
    signals = catalog.list_signals()
    return jsonify({s["camera_id"]: s for s in signals})


@app.route("/api/trajectories")
def api_trajectories():
    return jsonify(storage.get_all_trajectories())


@app.route("/api/od-matrix")
def api_od_matrix():
    return jsonify(analytics.build_od_summary())


@app.route("/api/summary")
def api_summary():
    return jsonify(analytics.fleet_summary())


@app.route("/api/camera-volume")
def api_camera_volume():
    return jsonify(analytics.per_camera_volume())


# --------------------------------------------------------------------------
# Catalog / Add-on Camera wizard APIs  (Area -> Street -> Signal)
# --------------------------------------------------------------------------

@app.route("/api/catalog")
def api_catalog():
    return jsonify(catalog.get_full_catalog())


@app.route("/api/catalog/areas", methods=["GET", "POST"])
def api_catalog_areas():
    if request.method == "POST":
        data = request.get_json()
        area_id = catalog.add_area(data["name"])
        return jsonify({"area_id": area_id})
    return jsonify(catalog.list_areas())


@app.route("/api/catalog/streets", methods=["GET", "POST"])
def api_catalog_streets():
    if request.method == "POST":
        data = request.get_json()
        street_id = catalog.add_street(data["area_id"], data["name"])
        return jsonify({"street_id": street_id})
    return jsonify(catalog.list_streets(request.args.get("area_id")))


@app.route("/api/catalog/signals", methods=["GET", "POST"])
def api_catalog_signals():
    if request.method == "POST":
        data = request.get_json()
        lat = data.get("lat")
        lon = data.get("lon")
        camera_id = catalog.add_signal(
            street_id=data["street_id"],
            name=data["name"],
            x=float(data.get("x", 400)),
            y=float(data.get("y", 300)),
            video_source=data.get("video_source", ""),
            lat=float(lat) if lat not in (None, "") else None,
            lon=float(lon) if lon not in (None, "") else None,
        )
        return jsonify({"camera_id": camera_id})
    return jsonify(catalog.list_signals(request.args.get("street_id")))


# --------------------------------------------------------------------------
# Storage Pool APIs
# --------------------------------------------------------------------------

@app.route("/api/storage-pools")
def api_storage_pools():
    return jsonify(storage.list_storage_pools())


# --------------------------------------------------------------------------
# Fines / AI Violation Detection APIs
# --------------------------------------------------------------------------

@app.route("/api/fines", methods=["GET"])
def api_fines():
    day = request.args.get("day")      # e.g. 2026-08-30
    month = request.args.get("month")  # e.g. 2026-08
    status = request.args.get("status")
    return jsonify(violations.list_violations(day=day, month=month, status=status))


@app.route("/api/fines/scan", methods=["POST"])
def api_fines_scan():
    """Triggers the AI violation-detection pass over current trajectory data."""
    new_flags = violations.detect_overspeeding_violations()
    return jsonify({"new_flags": new_flags})


@app.route("/api/fines/<int:violation_id>/status", methods=["POST"])
def api_fines_update_status(violation_id):
    data = request.get_json()
    violations.update_violation_status(violation_id, data["status"])
    return jsonify({"ok": True})


if __name__ == "__main__":
    storage.init_all_dbs()
    violations.init_violations_table()
    app.run(debug=True, host="0.0.0.0", port=5000)
