# SIH26127 — City-Wide AI Engine for Multi-Camera ANPR Trajectory Tracking & Urban Traffic Analytics

A working, end-to-end reference implementation:

**Multi-camera video ingestion → vehicle detection/tracking → ANPR (plate OCR)
→ appearance Re-ID → cross-camera fusion engine → area-sharded trajectory
store → analytics (OD matrix, travel time) → AI-flagged violation detection
→ full web dashboard (welcome page, live map, camera catalog wizard,
storage pool view, fines review queue).**

This build uses classical computer vision (OpenCV background subtraction +
Tesseract OCR + color/HOG Re-ID) so it runs **with zero GPU and zero
internet** — perfect for building/testing before your final demo. Every
module has a clearly marked upgrade path to deep-learning models
(YOLOv8/v10, PaddleOCR, OSNet) once you have GPU access — see
[Upgrading to production models](#6-upgrading-to-production-models).

---

## 1. What's in the dashboard

| Page              | URL          | What it does                                                                                                                                                                     |
| ----------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Welcome**       | `/`          | Intro/landing page                                                                                                                                                               |
| **Dashboard**     | `/dashboard` | Live city map, stitched vehicle trajectories, OD matrix, fleet stats                                                                                                             |
| **Add-on Camera** | `/cameras`   | Catalog wizard: create an **Area** → add a **Street** under it → add a **Signal (camera)** under that street. Creating a new Area automatically provisions its own storage pool. |
| **Storage Pool**  | `/storage`   | One card per Area showing its local database file, size on disk, and sighting count — plus a table explaining why sharded storage was chosen over one central DB                 |
| **Fines**         | `/fines`     | AI-flagged overspeeding violations, filterable by day/month, with Confirm/Dismiss human-review actions                                                                           |

---

## 2. Project structure

```
sih26127/
├── config.py                  # camera/area seed data, adjacency graph, speed-limit config
├── catalog.py                 # ⭐ Area -> Street -> Signal catalog (DB-backed, add cameras at runtime)
├── generate_synthetic_data.py # creates test multi-camera videos (no real footage needed)
├── vehicle_detector.py        # ⭐ REAL AI: MobileNet-SSD deep neural network (+ classical fallback)
├── plate_reader.py            # plate localization + Tesseract OCR
├── reid_embedding.py          # color/HOG appearance embedding for Re-ID fallback
├── fusion_engine.py           # ⭐ THE CORE: cross-camera trajectory stitching logic
├── storage.py                 # ⭐ AREA-SHARDED SQLite persistence layer (storage pools)
├── violations.py              # ⭐ AI-flagged violation detection (overspeeding)
├── analytics.py                # OD matrix, travel-time, fleet summary stats
├── integrations/
│   ├── routing_api.py           # ⭐ OSRM real road distance/duration (free, no API key)
│   └── notify_api.py            # ⭐ Telegram Bot alert on violation confirm (free)
├── main.py                    # orchestrator — runs the full pipeline end-to-end
├── dashboard/
│   ├── app.py                  # Flask web server (all 5 pages + APIs)
│   └── templates/
│       ├── base.html            # shared nav/layout
│       ├── welcome.html         # intro page
│       ├── dashboard.html       # map + trajectories + OD matrix
│       ├── cameras.html         # Add-on Camera catalog wizard
│       ├── storage.html         # Storage Pool view
│       └── fines.html           # Fines / violation review queue
├── data/
│   ├── videos/                  # camera footage (synthetic or real) lives here
│   └── db/
│       ├── areas/
│       │   ├── besant_nagar_main_rd.db   # storage pool for this area only
│       │   ├── kalakshetra_avenue.db     # storage pool for this area only
│       │   └── elliots_beach_rd.db       # storage pool for this area only
│       └── global_index.db               # catalog tables + cross-area index + violations
├── models/                     # ⭐ MobileNet-SSD weights (download step, see section 3a)
│   ├── MobileNetSSD_deploy.prototxt
│   └── MobileNetSSD_deploy.caffemodel
└── requirements.txt
```

---

## 3. Installation guide

### Step 1 — Prerequisites

- Python 3.9+ (tested on 3.12)
- Tesseract OCR engine installed at the OS level (separate from the Python
  package — `pytesseract` is just a wrapper around it):

  ```bash
  # Ubuntu / Debian
  sudo apt-get update && sudo apt-get install -y tesseract-ocr

  # macOS (Homebrew)
  brew install tesseract

  # Windows
  # Download & install from: https://github.com/UB-Mannheim/tesseract/wiki
  # then add the install folder to your PATH.
  ```

  Verify: `tesseract --version`

### Step 2 — Set up a virtual environment

```bash
cd sih26127
python3 -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Generate test data (synthetic multi-camera footage)

```bash
python generate_synthetic_data.py
```

This writes `data/videos/cam01.mp4` … `cam04.mp4` — 4 synthetic cameras
with vehicles crossing at staggered times, so you can test everything
without real hardware.

### Step 5 — Run the full pipeline

```bash
python main.py
```

This will:

1. Detect + track + OCR + embed every vehicle in every camera feed
2. Run the cross-camera fusion engine (prints live match log)
3. Print reconstructed trajectories (e.g. `CAM01 → CAM02 → CAM03 → CAM04`)
4. Print an analytics summary (OD matrix, travel times)
5. Run the AI violation scan and print any auto-flagged overspeeding events

### Step 6 — Launch the dashboard

```bash
python dashboard/app.py
```

Open **http://localhost:5000** — you'll land on the welcome page, then can
navigate to Dashboard / Add-on Camera / Storage Pool / Fines from the top
nav bar. All pages auto-refresh or can be manually filtered/actioned as
described in section 1.

**Try the Add-on Camera wizard right away:** go to `/cameras`, type a new
area name (e.g. "Adyar"), click _Create Area_ — you'll see a new pool
appear on `/storage` immediately, with its own `.db` file already created.

---

## 3a. Real AI: Vehicle Detection (MobileNet-SSD)

**This is the project's genuine deep-learning component.** `vehicle_detector.py`
runs a real pretrained convolutional neural network — MobileNet-SSD,
trained on the PASCAL VOC dataset — via OpenCV's `cv2.dnn` module. It
takes raw pixels and outputs a class label (car / bus / motorbike),
a confidence score, and a bounding box, based on visual features the
network learned from thousands of labeled training images. This is not
a pixel-difference heuristic — it's the same category of model as YOLO,
just an older/smaller architecture chosen so it runs on CPU with no
PyTorch and only a ~23MB weights file.

### One-time setup: download the model files

```bash
mkdir -p models
curl -sL -o models/MobileNetSSD_deploy.prototxt \
  "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
curl -sL -o models/MobileNetSSD_deploy.caffemodel \
  "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel"
```

(~23MB total, one-time download, no account/API key needed.)

### Choosing which detector runs — `DETECTION_BACKEND` in `config.py`

| Value                                | Behavior                                                                                                                                                                                                                                                 |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"classical"` (default in this repo) | Forces the old background-subtraction detector. **Use this for the bundled synthetic demo videos** — a correctly-trained neural network will NOT recognize hand-drawn cartoon rectangles as vehicles, and that's the model working correctly, not a bug. |
| `"ai"`                               | Forces the real MobileNet-SSD detector. **Use this for real camera footage.**                                                                                                                                                                            |
| `"auto"`                             | Tries AI first, falls back to classical only if the model files are missing.                                                                                                                                                                             |

To switch to real AI detection on your own footage, change one line in
`config.py`:

```python
DETECTION_BACKEND = "ai"
```

Everything downstream — `plate_reader.py`, `reid_embedding.py`,
`fusion_engine.py` — consumes the same `Detection` objects regardless of
which detector produced them, so nothing else needs to change.

### Proof it's genuinely working

Run this against any real photo containing a vehicle:

```python
import cv2
from vehicle_detector import VehicleDetector

vd = VehicleDetector(backend="ai")
img = cv2.imread("path/to/your/photo.jpg")
for d in vd.detect(img, 0):
    print(d.label, d.confidence, d.bbox)
```

On a real street photo with a bus, this correctly outputs
`bus 1.00 (42, 225, 804, 738)` — full confidence, tightly localized
bounding box, from a model that has never seen that specific photo before.

### What's AI vs. what's classical algorithmic logic elsewhere in this project

| Component                                   | Is it AI/ML?                                                                                                                              |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `DNNVehicleDetector` (this section)         | ✅ Yes — a trained convolutional neural network                                                                                           |
| Tesseract OCR (`plate_reader.py`)           | ✅ Yes — Tesseract's modern engine uses an internal LSTM neural network for character recognition                                         |
| `CentroidTracker` (frame-to-frame tracking) | ❌ No — deterministic nearest-neighbor matching logic                                                                                     |
| Re-ID embedding (`reid_embedding.py`)       | ❌ Not currently — classical color histogram + HOG descriptor (documented upgrade path to a real deep Re-ID network like OSNet)           |
| Fusion Engine matching logic                | ❌ No — rule-based (plate string match, cosine similarity threshold, travel-time plausibility) — algorithmic, not learned                 |
| "AI-flagged" violation detection            | ❌ No — a deterministic speed-threshold rule, despite the name. "AI-flagged" describes _automatic_ detection, not a machine-learned model |

Being able to state this distinction precisely — rather than calling
everything "AI" — is exactly the kind of technical clarity SIH judges
probe for.

---

## 4. Area-based storage pools (Area → Street → Signal)

Instead of one central database for the whole city, storage is split by
**Area** (a road/zone). `catalog.py` manages a DB-backed hierarchy:

```
Area (= one storage pool / one local SQLite DB)
  └── Street  (a road within that area)
        └── Signal  (a physical camera at a junction on that street)
```

Seeded example layout (Besant Nagar):

```python
# config.py
AREAS = {
    "besant_nagar_main_rd": {"name": "Besant Nagar Main Road", "cameras": ["CAM01", "CAM02"]},
    "kalakshetra_avenue":   {"name": "Kalakshetra Avenue",     "cameras": ["CAM03"]},
    "elliots_beach_rd":     {"name": "Elliot's Beach Road",    "cameras": ["CAM04"]},
}
```

This is just the **seed data** used the first time the catalog initializes.
After that, everything (new areas, streets, cameras) is added live through
the `/cameras` dashboard page and stored in the catalog tables — no code
changes needed.

Each area gets its own local SQLite file under `data/db/areas/` with full
sighting detail. A shared `global_index.db` holds the vehicle registry
(authoritative plate/timestamps) and a lightweight cross-area fingerprint
index, used only to detect a vehicle crossing from one area into another.

**How matching uses this (`fusion_engine.py`):**

1. **Local fast path** — check the same area's DB first. Common case, stays
   fast even with hundreds of cameras city-wide.
2. **Cross-area fallback** — only if no local match, check the shared
   global index for a vehicle that just arrived from a different area.
3. Both paths apply plate-match → Re-ID fallback → travel-time plausibility
   filter (below).

---

## 5. AI-flagged violation detection (Fines page)

`violations.py` scans stitched trajectories for camera-pair legs implying
a speed above the configured limit (`SPEED_LIMIT_KMPH` in `config.py`,
default 40 km/h), using the same travel-time data the fusion engine
already computes, divided by an approximate road distance
(`ROUTE_DISTANCE_M` in `config.py`).

**Important:** every flagged record is stored with status
`AUTO-DETECTED - PENDING REVIEW`, never auto-confirmed. This mirrors how
real deployed e-challan systems in India work — ANPR + AI detects a likely
violation, but a human reviewer confirms it before it becomes an actual
challan. Use the Confirm/Dismiss buttons on `/fines` to simulate that
review step.

To re-run detection on demand (e.g. after adding new footage), click
**"Run AI Scan Now"** on the Fines page, or call it directly:

```python
import violations
violations.detect_overspeeding_violations()
```

---

## 6. External API integrations

Two free, no-account-required (or nearly free) APIs are wired in, both with
automatic offline fallback so the project still runs with zero setup:

### 6a. OSRM (Open Source Routing Machine) — real road distance/travel-time

`integrations/routing_api.py` calls OSRM's free public server to get the
**real driving-route distance** between two signals, replacing the
hardcoded `ROUTE_DISTANCE_M` table used by the AI violation detector.

- **No API key needed.**
- Only activates when a signal has real GPS coordinates set. Add them via
  the dashboard's Add-on Camera page (optional Latitude/Longitude fields),
  or directly:
  ```python
  catalog.add_signal(street_id, name, x, y, video_source, lat=13.0007, lon=80.2668)
  ```
- If coordinates aren't set, or the API call fails (no internet, server
  down), it **automatically falls back** to `config.ROUTE_DISTANCE_M` —
  nothing breaks either way.

### 6b. Telegram Bot API — instant violation alerts

`integrations/notify_api.py` sends an instant message to a traffic
authority's Telegram chat the moment a reviewer clicks **Confirm** on a
flagged violation in the Fines page — closing the loop that previously
just updated a database status with no action.

- **Free, ~2 minutes to set up:**
  1. Message `@BotFather` on Telegram → `/newbot` → get a bot token.
  2. Add the bot to a group/DM it, send any message, then visit
     `https://api.telegram.org/bot<TOKEN>/getUpdates` to find your chat ID.
  3. Set both as environment variables before running the dashboard:
     ```bash
     export TELEGRAM_BOT_TOKEN="123456:ABC-DEF..."
     export TELEGRAM_CHAT_ID="-100123456789"
     ```
- **Without these set** (default), confirming a violation just prints the
  alert to the console instead of sending it — the Confirm button still
  works immediately with zero configuration.

---

## 7. Upgrading to production models

Every "swap point" is isolated to one file:

| File                                      | Current (offline/CPU)                                                      | Swap in for production                                                                                          |
| ----------------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `vehicle_detector.py`                     | MobileNet-SSD deep neural network (real AI, CPU-friendly) — see section 3a | YOLOv8/v10 (`ultralytics`) for higher accuracy on dense/cluttered scenes                                        |
| `vehicle_detector.py` (`CentroidTracker`) | Custom centroid tracker                                                    | ByteTrack / BoT-SORT                                                                                            |
| `plate_reader.py`                         | Haar cascade + Tesseract                                                   | YOLO plate-detector + PaddleOCR fine-tuned on Indian plates                                                     |
| `reid_embedding.py`                       | Color histogram + HOG                                                      | OSNet / ResNet50 fine-tuned with triplet loss                                                                   |
| `storage.py`                              | SQLite, sharded by area                                                    | PostgreSQL + PostGIS with area-based partitioning, or Neo4j for a native trajectory graph                       |
| `violations.py`                           | Simple speed-threshold rule                                                | Add red-light-jump, wrong-way, and stolen-vehicle-watchlist rules using the same detect → flag → review pattern |

Example YOLO swap once you have `ultralytics` + GPU:

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")

def detect(self, frame, frame_idx):
    results = model(frame, classes=[2, 3, 5, 7])  # car, motorcycle, bus, truck
    bboxes = [tuple(map(int, box.xyxy[0])) for box in results[0].boxes]
    tracked = self.tracker.update(bboxes)
    ...
```

---

## 8. Using your own footage instead of synthetic data

1. Record/obtain 2+ short clips representing different junctions.
2. Place them in `data/videos/`.
3. Add them through the dashboard: go to `/cameras`, pick/create an Area
   and Street, then add a Signal with the video path — no code edits needed.
4. Delete old data and re-run if starting fresh:
   ```bash
   rm -rf data/db
   python main.py
   ```

**Tip:** if plate OCR isn't reading real footage well, lower
`PLATE_CONFIDENCE_MIN_CHARS` in `config.py` for testing and rely on the
automatic Re-ID fallback while you tune the crop region in `plate_reader.py`.

---

## 8a. Troubleshooting

**`cv2.error: ... !empty() in function 'cv::CascadeClassifier::detectMultiScale'`**

This means OpenCV's `haarcascade_russian_plate_number.xml` failed to load
on your machine — some `opencv-python` wheels (this shows up more often on
Windows) don't reliably ship every bundled Haar cascade file. As of this
version, `plate_reader.py` detects this at startup, prints a warning to
the console, and automatically falls back to the bottom-strip heuristic for
plate localization instead of crashing — so this error should no longer
stop the pipeline. If you still see it:

```bash
pip install --force-reinstall opencv-contrib-python
```

Detection, tracking, Re-ID, and fusion are completely unaffected by this
either way — only plate OCR quality is impacted, and the system still
tracks vehicles correctly via the Re-ID fallback (see the OCR discussion
below).

**Is OCR mandatory for the system to work?**
No. Trajectory stitching only needs to tell "is this the same vehicle,"
which the Re-ID appearance embedding can do on its own. OCR failing just
means the vehicle's plate shows as `UNKNOWN` in the trajectory/fines
output — the trajectory itself is still built correctly. OCR effectively
_is_ required, though, for the Fines page to be useful in practice, since
a real fine needs a plate number to look up the vehicle owner.

---

## 9. Known limitations of this reference build (be upfront about these)

- Classical background subtraction produces some track fragmentation on
  synthetic footage — a YOLO detector removes most of this in production.
- The camera adjacency graph and route-distance table are hardcoded
  lookup tables for a small number of cameras; a real city-scale system
  computes these from the actual GIS road-network graph.
- SQLite is fine for a demo; production needs PostgreSQL/PostGIS or a
  graph DB, plus a message queue (Kafka) for real-time ingestion instead
  of the batch-style `main.py` loop used here.
- Violation detection currently implements one rule (overspeeding) as a
  proof of concept — extend `violations.py` for red-light/wrong-way/
  watchlist rules following the same pattern.

Being upfront about these — and showing you already know the upgrade
path — is exactly what SIH judges look for.
