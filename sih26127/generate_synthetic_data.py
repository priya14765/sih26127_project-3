"""
generate_synthetic_data.py

Generates synthetic "camera footage" for CAM01..CAM04 so the full pipeline
can be run and demoed WITHOUT real hardware or internet-downloaded datasets.

Simulates a small fleet of vehicles (colored rectangles with a printed plate
string) crossing each camera's field of view at staggered times -- exactly
like real vehicles passing different junctions across a city.

Swap this out later for real recorded/live camera feeds -- the rest of the
pipeline (detector, OCR, Re-ID, fusion) does not care where frames come from.
"""

import cv2
import numpy as np
import os
import random

random.seed(42)

OUT_DIR = "data/videos"
os.makedirs(OUT_DIR, exist_ok=True)

FRAME_W, FRAME_H = 640, 360
FPS = 20
DURATION_SEC = 25
TOTAL_FRAMES = FPS * DURATION_SEC

# A small "fleet" of vehicles with fixed plate text + color (so we can
# verify later that the fusion engine correctly re-identifies each one
# across cameras).
FLEET = [
    {"plate": "MH12AB1234", "color": (60, 60, 220)},   # red-ish car
    {"plate": "MH14CD5678", "color": (60, 200, 60)},    # green car
    {"plate": "MH20EF9012", "color": (220, 180, 40)},   # blue-ish car
    {"plate": "MH31GH3456", "color": (180, 60, 180)},   # purple car
]

# Define each vehicle's city journey as an ordered list of
# (camera_id, entry_frame) -- i.e. which cameras it passes and when.
# This simulates a real vehicle travelling CAM01 -> CAM02 -> CAM03 -> CAM04
# at different times, exactly like the multi-camera trajectory problem.
JOURNEYS = {
    "MH12AB1234": [("CAM01", 20), ("CAM02", 140), ("CAM03", 300), ("CAM04", 420)],
    "MH14CD5678": [("CAM01", 60), ("CAM02", 190), ("CAM04", 350)],
    "MH20EF9012": [("CAM02", 30), ("CAM03", 160), ("CAM04", 280)],
    "MH31GH3456": [("CAM01", 100), ("CAM03", 260)],
}

VEHICLE_CROSS_DURATION = 45  # frames a vehicle stays visible while crossing a camera


def draw_vehicle(frame, cx, cy, color, plate_text):
    """Draw a simple rectangle 'vehicle' with a plate label on top."""
    w, h = 70, 40
    x1, y1 = int(cx - w / 2), int(cy - h / 2)
    x2, y2 = int(cx + w / 2), int(cy + h / 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
    # plate strip
    plate_y1 = y2 - 12
    cv2.rectangle(frame, (x1 + 5, plate_y1), (x2 - 5, y2 - 2), (255, 255, 255), -1)
    cv2.putText(frame, plate_text, (x1 + 6, y2 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.32, (0, 0, 0), 1, cv2.LINE_AA)


def build_camera_frame_events(cam_id):
    """Collect which vehicles cross this camera and at what frame range."""
    events = []
    for plate, journey in JOURNEYS.items():
        for cam, entry_frame in journey:
            if cam == cam_id:
                vehicle = next(v for v in FLEET if v["plate"] == plate)
                events.append({
                    "plate": plate,
                    "color": vehicle["color"],
                    "start": entry_frame,
                    "end": entry_frame + VEHICLE_CROSS_DURATION,
                })
    return events


def generate_camera_video(cam_id):
    path = os.path.join(OUT_DIR, f"{cam_id.lower()}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, FPS, (FRAME_W, FRAME_H))

    events = build_camera_frame_events(cam_id)

    for frame_idx in range(TOTAL_FRAMES):
        frame = np.full((FRAME_H, FRAME_W, 3), (40, 40, 40), dtype=np.uint8)
        # static "road" markings so background subtraction has a stable background
        cv2.rectangle(frame, (0, FRAME_H // 2 - 60), (FRAME_W, FRAME_H // 2 + 60), (70, 70, 70), -1)
        cv2.putText(frame, cam_id, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        for ev in events:
            if ev["start"] <= frame_idx <= ev["end"]:
                progress = (frame_idx - ev["start"]) / VEHICLE_CROSS_DURATION
                cx = int(-50 + progress * (FRAME_W + 100))  # moves left -> right
                cy = FRAME_H // 2
                draw_vehicle(frame, cx, cy, ev["color"], ev["plate"])

        writer.write(frame)

    writer.release()
    print(f"[OK] wrote {path}  ({len(events)} vehicle crossings)")


if __name__ == "__main__":
    for cam_id in ["CAM01", "CAM02", "CAM03", "CAM04"]:
        generate_camera_video(cam_id)
    print("\nSynthetic multi-camera dataset ready in data/videos/")
