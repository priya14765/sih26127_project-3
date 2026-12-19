"""
plate_reader.py

Given a vehicle crop, locate the plate region and OCR the plate string.

PRODUCTION NOTE:
  Plate localization here uses OpenCV's bundled Haar cascade as a generic
  rectangle-in-vehicle detector, with a fallback heuristic (bottom strip of
  the vehicle bbox) tuned for this project's demo footage. OCR uses
  Tesseract via pytesseract.
  In production, replace `locate_plate()` with a YOLO plate-detector model
  and swap Tesseract for PaddleOCR/CRNN fine-tuned on Indian plates for far
  higher accuracy on real-world lighting/angle/font variation -- the output
  contract (a cropped plate image + a confidence-scored string) stays the
  same, so fusion_engine.py does not need to change.
"""

import cv2
import pytesseract
import re
import sys

PLATE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
_plate_cascade = cv2.CascadeClassifier(PLATE_CASCADE_PATH)

# Some opencv-python wheels (notably on Windows, and some 5.x releases) do
# NOT ship every Haar cascade file in cv2.data.haarcascades -- loading a
# missing/corrupt file returns an "empty" classifier rather than raising an
# error, and calling detectMultiScale() on it crashes with:
#   cv2.error: ... !empty() in function 'cv::CascadeClassifier::detectMultiScale'
# Guard against that here ONCE at import time, so locate_plate() can just
# skip straight to the fallback heuristic instead of crashing the whole
# pipeline on every single frame.
_CASCADE_OK = not _plate_cascade.empty()
if not _CASCADE_OK:
    print(
        f"[plate_reader] WARNING: Haar cascade failed to load from:\n"
        f"    {PLATE_CASCADE_PATH}\n"
        f"  This file is missing or unreadable in your OpenCV install "
        f"(common on some opencv-python wheels/versions).\n"
        f"  Falling back to the bottom-strip heuristic for plate "
        f"localization -- detection/tracking/fusion are unaffected.\n"
        f"  Fix (optional): pip install --force-reinstall opencv-contrib-python\n",
        file=sys.stderr,
    )

PLATE_CLEAN_RE = re.compile(r"[^A-Z0-9]")


def locate_plate(vehicle_crop):
    """Try Haar cascade first (if it loaded successfully); otherwise use the
    bottom strip of the crop (works for this project's synthetic/demo
    footage where the plate is always printed along the lower edge of the
    vehicle, similar to real rear-plate placement)."""
    if _CASCADE_OK:
        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
        plates = _plate_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(40, 12))
        if len(plates) > 0:
            x, y, w, h = max(plates, key=lambda p: p[2] * p[3])
            return vehicle_crop[y:y + h, x:x + w]

    # fallback: bottom 25% strip of the vehicle bbox
    h = vehicle_crop.shape[0]
    return vehicle_crop[int(h * 0.75):h, :]


def read_plate_text(vehicle_crop):
    """Returns (plate_text, confidence_ok: bool)."""
    if vehicle_crop is None or vehicle_crop.size == 0:
        return "", False

    plate_img = locate_plate(vehicle_crop)
    if plate_img is None or plate_img.size == 0:
        return "", False

    # upscale small crops for better OCR
    scale = 3
    plate_img = cv2.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    raw_text = pytesseract.image_to_string(
        thresh, config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )
    clean = PLATE_CLEAN_RE.sub("", raw_text.upper().strip())

    from config import PLATE_CONFIDENCE_MIN_CHARS
    confidence_ok = len(clean) >= PLATE_CONFIDENCE_MIN_CHARS
    return clean, confidence_ok
