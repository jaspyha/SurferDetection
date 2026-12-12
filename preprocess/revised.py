"""Revised classical methods from the update deck's "Classical corrections" column.

tophat        black top-hat sized to a surfer: darken small dark blobs only
              (swell troughs are wider than the structuring element and are ignored)
denoise_clahe Gaussian denoise, then CLAHE with a low clip limit
compress      glare handled by compressing highlights toward the local water level,
              not inpainting; dark pixels (surfers) are kept out of the mask
All act on the water below the horizon only, blended like CLAHE.
"""
import cv2
import numpy as np

from .clahe import _clahe_L
from .glare import glare_mask


def _water_blend(img, enhanced_fn, horizon, feather_frac=0.01):
    h = img.shape[0]
    feather = max(2, int(feather_frac * h))
    top = max(0, horizon - feather)
    enhanced = enhanced_fn(img[top:])
    w = np.ones((h - top, 1, 1), np.float32)
    w[:horizon - top, 0, 0] = np.linspace(0, 1, horizon - top, endpoint=False)
    out = img.copy()
    out[top:] = (w * enhanced + (1 - w) * img[top:]).round().astype(np.uint8)
    return out


def _odd(n):
    return int(n) | 1


def _tophat_L(bgr, se_frac, gain):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    s = _odd(max(5, round(se_frac * bgr.shape[1])))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    lab[..., 0] = np.clip(L.astype(np.float32) - gain * bh, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_tophat(img, horizon, se_frac=0.02, gain=1.0):
    return _water_blend(img, lambda x: _tophat_L(x, se_frac, gain), horizon)


def _denoise_clahe(bgr, clip, tiles, sigma_frac):
    sigma = max(0.5, sigma_frac * bgr.shape[1])
    den = cv2.GaussianBlur(bgr, (0, 0), sigma)
    return _clahe_L(den, clip, tiles)


def apply_denoise_clahe(img, horizon, clip=1.0, tiles=8, sigma_frac=0.001):
    return _water_blend(img, lambda x: _denoise_clahe(x, clip, tiles, sigma_frac), horizon)


def apply_compress(img, horizon, tau_v=220, tau_s=40, strength=0.7, bg_frac=0.04):
    """Pull glare pixels' V toward the local median V by `strength` (0 none, 1 flat)."""
    h, w = img.shape[:2]
    roi = np.zeros((h, w), np.uint8)
    roi[horizon:] = 1
    m = glare_mask(img, tau_v=tau_v, tau_s=tau_s, roi=roi, max_area_frac=1.0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2].astype(np.float32)
    # dilation pulls in neighbours; keep darker pixels (surfers) out of the mask
    m = m & (V > 0.8 * tau_v)
    if not m.any():
        return img.copy()
    sc = min(1.0, 1000 / max(h, w))
    small = cv2.resize(hsv[..., 2], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, _odd(max(5, bg_frac * small.shape[1])))
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 0.002 * w))
    soft = np.clip(soft, 0, 1) * strength
    newV = V - soft * np.maximum(V - bg, 0)
    hsv[..., 2] = np.clip(newV, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
