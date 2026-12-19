"""
reid_embedding.py

Computes an appearance embedding for a vehicle crop, used as a FALLBACK
matching signal in the fusion engine when the plate can't be read cleanly
(occlusion, poor angle, glare -- common in dense Indian traffic).

PRODUCTION NOTE:
  This uses a classical color-histogram + HOG-shape descriptor (no GPU/
  internet needed). Replace `embed()` with a deep Re-ID network
  (OSNet / ResNet50 fine-tuned with triplet loss, as used in the AI City
  Challenge / CityFlow line of work) for far better robustness to lighting
  and viewpoint changes across cameras. The rest of the pipeline only
  needs `embed()` to return a fixed-length numpy vector and
  `cosine_similarity()` to compare two of them -- so this swap is isolated
  to this one file.
"""

import cv2
import numpy as np


def embed(vehicle_crop, size=(64, 64)) -> np.ndarray:
    """Fixed-length appearance descriptor: color histogram (captures vehicle
    color/paint) concatenated with a coarse HOG descriptor (captures rough
    shape/silhouette -- sedan vs SUV vs two-wheeler etc.)."""
    if vehicle_crop is None or vehicle_crop.size == 0:
        return np.zeros(512 + 16, dtype=np.float32)

    resized = cv2.resize(vehicle_crop, size)

    # Color histogram (HSV, more lighting-robust than BGR)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 32], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # Coarse HOG shape descriptor
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor(_winSize=(64, 64), _blockSize=(32, 32), _blockStride=(16, 16),
                             _cellSize=(16, 16), _nbins=9)
    hog_feat = hog.compute(gray).flatten()
    # keep it compact
    hog_feat = hog_feat[:16] if len(hog_feat) >= 16 else np.pad(hog_feat, (0, 16 - len(hog_feat)))

    vec = np.concatenate([hist, hog_feat]).astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if vec_a is None or vec_b is None:
        return 0.0
    denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)
