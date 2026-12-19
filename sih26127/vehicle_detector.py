"""
vehicle_detector.py

Per-camera vehicle detection + lightweight tracking.

THIS FILE CONTAINS THE PROJECT'S REAL AI COMPONENT.

`DNNVehicleDetector` runs a genuine pretrained deep neural network --
MobileNet-SSD (a convolutional neural network trained on the PASCAL VOC
dataset) -- via OpenCV's DNN module (`cv2.dnn`). This is NOT a classical
computer-vision technique like background subtraction or edge detection;
it is a real trained deep learning model that has learned visual features
of cars, buses, and motorbikes from thousands of labeled training images,
and outputs a class label + confidence score + bounding box per object it
recognizes -- exactly the same *category* of model YOLO is, just an
older/smaller architecture chosen here because it runs on CPU with no
GPU, no PyTorch, and a ~23MB weights file (see models/ folder), which
matters for a hackathon-friendly, zero-GPU dev environment.

WHY THIS MATTERS (read this if asked "where's the AI in this project?"):
  - Detecting "there is a car here, and here is exactly where its
    boundaries are" from raw pixels is a genuinely hard perception
    problem -- it requires the model to have learned what a car LOOKS
    like across lighting, angle, and occlusion variation. That is what
    DNNVehicleDetector does.
  - The previous version of this file used OpenCV background subtraction
    (MOG2) -- a classical technique that just finds "pixels that changed
    between frames" with no understanding of what a vehicle is. It works
    only against a static camera background and produces false positives
    for shadows, swaying trees, lighting changes, etc.
  - `VehicleDetector` below tries the real AI model FIRST, and only falls
    back to the classical MOG2 approach if the model files are missing or
    fail to load -- the same graceful-fallback pattern used elsewhere in
    this project (plate_reader.py's cascade check, the OSRM/Telegram API
    integrations).

PRODUCTION NOTE:
  MobileNet-SSD (2017) is deliberately small/fast/CPU-friendly. For
  production accuracy on dense, cluttered Indian traffic scenes, swap
  `DNNVehicleDetector` for YOLOv8/v10 (via the `ultralytics` package) --
  everything downstream (plate_reader, reid_embedding, fusion_engine)
  consumes the same `Detection` objects regardless of which detector
  produced them, so no other file needs to change.
"""

import os
import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class Detection:
    track_id: int
    bbox: tuple          # (x1, y1, x2, y2)
    frame: np.ndarray    # full frame (for cropping plate/appearance patches)
    frame_idx: int
    label: str = "vehicle"       # what the AI model thinks this object is
    confidence: float = 0.0      # the AI model's confidence score (0-1)


class CentroidTracker:
    """Minimal IOU/centroid-distance tracker -- assigns a stable track_id to
    each detected blob across consecutive frames within ONE camera.
    (Swap for ByteTrack/BoT-SORT in production for occlusion robustness.)
    NOTE: this part is classical algorithmic logic, not AI -- it just
    matches nearby boxes frame-to-frame. The AI is in what finds the boxes
    in the first place (DNNVehicleDetector below)."""

    def __init__(self, max_disappeared=15, max_distance=80):
        self.next_id = 1
        self.objects = {}          # track_id -> centroid
        self.disappeared = {}      # track_id -> frames since last seen
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    @staticmethod
    def _centroid(bbox):
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    def update(self, bboxes):
        """bboxes: list of (x1,y1,x2,y2). Returns dict track_id -> bbox."""
        if len(bboxes) == 0:
            for tid in list(self.disappeared.keys()):
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self.objects.pop(tid, None)
                    self.disappeared.pop(tid, None)
            return {}

        input_centroids = [self._centroid(b) for b in bboxes]

        if len(self.objects) == 0:
            result = {}
            for c, b in zip(input_centroids, bboxes):
                tid = self.next_id
                self.next_id += 1
                self.objects[tid] = c
                self.disappeared[tid] = 0
                result[tid] = b
            return result

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        D = np.zeros((len(object_centroids), len(input_centroids)))
        for i, oc in enumerate(object_centroids):
            for j, ic in enumerate(input_centroids):
                D[i, j] = np.linalg.norm(np.array(oc) - np.array(ic))

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        result = {}
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue
            tid = object_ids[row]
            self.objects[tid] = input_centroids[col]
            self.disappeared[tid] = 0
            result[tid] = bboxes[col]
            used_rows.add(row)
            used_cols.add(col)

        unused_cols = set(range(len(input_centroids))) - used_cols
        for col in unused_cols:
            tid = self.next_id
            self.next_id += 1
            self.objects[tid] = input_centroids[col]
            self.disappeared[tid] = 0
            result[tid] = bboxes[col]

        unused_rows = set(range(len(object_centroids))) - used_rows
        for row in unused_rows:
            tid = object_ids[row]
            self.disappeared[tid] += 1
            if self.disappeared[tid] > self.max_disappeared:
                self.objects.pop(tid, None)
                self.disappeared.pop(tid, None)

        return result


# MobileNet-SSD was trained on PASCAL VOC's 20 object classes + background.
# We only care about the vehicle-relevant ones for this project.
_VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
_VEHICLE_LABELS = {"car", "bus", "motorbike"}

_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
_PROTOTXT = os.path.join(_MODEL_DIR, "MobileNetSSD_deploy.prototxt")
_WEIGHTS = os.path.join(_MODEL_DIR, "MobileNetSSD_deploy.caffemodel")


class DNNVehicleDetector:
    """REAL AI: a pretrained MobileNet-SSD convolutional neural network,
    run via OpenCV's DNN module. Detects car/bus/motorbike with a
    confidence score and bounding box per detection -- genuine learned
    visual recognition, not a pixel-difference heuristic."""

    def __init__(self, confidence_threshold=0.4):
        self.net = cv2.dnn.readNetFromCaffe(_PROTOTXT, _WEIGHTS)
        self.confidence_threshold = confidence_threshold
        self.tracker = CentroidTracker()

    def detect(self, frame, frame_idx):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        raw_detections = self.net.forward()

        bboxes, meta = [], []
        for i in range(raw_detections.shape[2]):
            confidence = float(raw_detections[0, 0, i, 2])
            if confidence < self.confidence_threshold:
                continue
            class_id = int(raw_detections[0, 0, i, 1])
            label = _VOC_CLASSES[class_id] if class_id < len(_VOC_CLASSES) else "unknown"
            if label not in _VEHICLE_LABELS:
                continue  # AI correctly recognized it, but it's not a vehicle (e.g. a person) -- skip
            box = raw_detections[0, 0, i, 3:7] * [w, h, w, h]
            x1, y1, x2, y2 = box.astype(int)
            bboxes.append((x1, y1, x2, y2))
            meta.append((label, confidence))

        tracked = self.tracker.update(bboxes)

        # re-attach label/confidence to tracked boxes (tracker only knows positions)
        detections = []
        for track_id, bbox in tracked.items():
            label, confidence = "vehicle", 0.0
            if bbox in bboxes:
                idx = bboxes.index(bbox)
                label, confidence = meta[idx]
            detections.append(Detection(track_id=track_id, bbox=bbox, frame=frame,
                                         frame_idx=frame_idx, label=label, confidence=confidence))
        return detections


class BackgroundSubtractionDetector:
    """Classical fallback: OpenCV background subtraction (MOG2) + contour
    filtering. NOT AI -- just finds pixels that changed between frames.
    Used automatically if the DNN model files are missing/fail to load,
    so the pipeline never breaks."""

    def __init__(self, min_area=800):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=40, detectShadows=False
        )
        self.min_area = min_area
        self.tracker = CentroidTracker()

    def detect(self, frame, frame_idx):
        fg_mask = self.bg_subtractor.apply(frame)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg_mask = cv2.dilate(fg_mask, np.ones((7, 7), np.uint8), iterations=2)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            bboxes.append((x, y, x + w, y + h))

        tracked = self.tracker.update(bboxes)

        detections = []
        for track_id, bbox in tracked.items():
            detections.append(Detection(track_id=track_id, bbox=bbox, frame=frame,
                                         frame_idx=frame_idx, label="motion-blob", confidence=0.0))
        return detections


class VehicleDetector:
    """Public entry point used by main.py. `backend` controls which
    detector runs:
      - "ai"        : force the real MobileNet-SSD neural network
      - "classical" : force classical background subtraction (use this for
                      this project's synthetic cartoon test videos -- a
                      correctly-trained neural network will NOT recognize
                      hand-drawn colored rectangles as vehicles, which is
                      the model behaving correctly, not a bug)
      - "auto"      : try AI; fall back to classical only if the model
                      files are missing/fail to load (use this for real
                      camera footage)
    """

    def __init__(self, backend="auto", min_area=800, confidence_threshold=0.4):
        self.backend_name = "unknown"

        if backend == "classical":
            self._impl = BackgroundSubtractionDetector(min_area=min_area)
            self.backend_name = "classical (MOG2 background subtraction) -- forced"
            return

        try:
            if os.path.exists(_PROTOTXT) and os.path.exists(_WEIGHTS):
                self._impl = DNNVehicleDetector(confidence_threshold=confidence_threshold)
                self.backend_name = "AI (MobileNet-SSD deep neural network)"
            else:
                raise FileNotFoundError("model files not found in models/")
        except Exception as e:
            if backend == "ai":
                raise  # caller explicitly demanded AI -- don't silently swap behavior
            print(f"[vehicle_detector] AI model unavailable ({e}) -- "
                  f"falling back to classical background subtraction.")
            self._impl = BackgroundSubtractionDetector(min_area=min_area)
            self.backend_name = "classical (MOG2 background subtraction) -- fallback"

    def detect(self, frame, frame_idx):
        return self._impl.detect(frame, frame_idx)
