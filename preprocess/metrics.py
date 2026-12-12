"""Image-level measures used before detection labels exist."""
import cv2
import numpy as np

from .glare import raw_glare_mask


def glare_fraction(img, roi, tau_v=240, tau_s=40):
    """G: fraction of water pixels marked by Eq. (2)."""
    m = raw_glare_mask(img, tau_v, tau_s)
    return float(m[roi.astype(bool)].mean())


def _L(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)


def rms_contrast(img, roi=None):
    """Std of L (0-255) over the region: a global contrast stand-in."""
    L = _L(img)
    return float(L[roi.astype(bool)].std() if roi is not None else L.std())


def entropy(img, roi=None):
    """Shannon entropy (bits) of the L histogram over the region."""
    L = _L(img).astype(np.uint8)
    v = L[roi.astype(bool)] if roi is not None else L.ravel()
    p = np.bincount(v, minlength=256).astype(np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def local_C(img, box, ring=None):
    """Eq. (3) for one box (x0, y0, x1, y1):
    |mean inside - mean of surrounding ring| / std of ring, on L."""
    L = _L(img)
    x0, y0, x1, y1 = box
    r = ring if ring is not None else max(x1 - x0, y1 - y0)
    X0, Y0 = max(0, x0 - r), max(0, y0 - r)
    X1, Y1 = min(L.shape[1], x1 + r), min(L.shape[0], y1 + r)
    outer = np.zeros(L.shape, bool)
    outer[Y0:Y1, X0:X1] = True
    inner = np.zeros(L.shape, bool)
    inner[y0:y1, x0:x1] = True
    ringm = outer & ~inner
    return float(abs(L[inner].mean() - L[ringm].mean()) / (L[ringm].std() + 1e-6))
