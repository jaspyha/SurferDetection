"""Shared helpers: image loading, horizon estimation and the water region."""
import cv2
import numpy as np


def load_bgr(path):
    """Load an image as BGR uint8 (cv2 applies EXIF orientation)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def find_horizon(img, band=(0.10, 0.80)):
    """Estimate the horizon row as the strongest change in row-mean brightness.

    The sky is usually brighter and smoother than the water, so the row-mean
    luminance profile has its largest step at the horizon.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    prof = gray.mean(axis=1)
    k = max(3, img.shape[0] // 100) | 1
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, k), 0).ravel()
    grad = np.abs(np.diff(prof))
    lo, hi = int(band[0] * len(grad)), int(band[1] * len(grad))
    return lo + int(np.argmax(grad[lo:hi]))


def water_mask(img, horizon):
    """Binary mask (uint8 0/1) of the region below the horizon."""
    m = np.zeros(img.shape[:2], np.uint8)
    m[horizon:] = 1
    return m
