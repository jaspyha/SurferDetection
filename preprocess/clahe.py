"""Low-contrast correction with CLAHE on the luminance channel, water region only."""
import cv2
import numpy as np


def _clahe_L(bgr, clip, tiles):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    # `tiles` columns, rows chosen so tiles are roughly square
    ty = max(1, round(tiles * h / w))
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, ty))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_clahe(img, clip=2.0, tiles=8, horizon=None, feather_frac=0.01):
    """CLAHE on L (LAB) only, so colours do not shift.

    If `horizon` is given, CLAHE histograms are computed from the water only
    (rows below the horizon) and the sky is left unchanged; a short linear
    blend just above the horizon hides the seam.
    """
    if horizon is None:
        return _clahe_L(img, clip, tiles)
    h = img.shape[0]
    feather = max(2, int(feather_frac * h))
    top = max(0, horizon - feather)
    out = img.copy()
    enhanced = _clahe_L(img[top:], clip, tiles)
    w = np.ones((h - top, 1, 1), np.float32)
    w[:horizon - top, 0, 0] = np.linspace(0, 1, horizon - top, endpoint=False)
    out[top:] = (w * enhanced + (1 - w) * img[top:]).round().astype(np.uint8)
    return out
