"""Sun-glare correction: HSV glare mask (Eq. 2) + mask clean-up + Telea inpainting."""
import cv2
import numpy as np


def raw_glare_mask(img, tau_v=240, tau_s=40):
    """Eq. (2): M = 1 where V > tau_V and S < tau_S (bright and nearly white)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] > tau_v) & (hsv[..., 1] < tau_s)).astype(np.uint8)


def glare_mask(img, tau_v=240, tau_s=40, roi=None, open_px=None, min_area=None,
               dilate_px=None, max_area_frac=0.01):
    """Cleaned glare mask (uint8 0/1).

    Steps (min_area / dilation grow mildly with image width relative to a
    640 px Surfline frame; the opening stays 3x3 so small glints survive on
    high-resolution phone images):
      1. Eq. (2) thresholds, restricted to `roi` (the water) if given.
      2. Morphological opening removes isolated glint pixels.
      3. Connected components smaller than `min_area` are dropped.
      4. Dilation covers the soft edges of the remaining patches.
      5. Patches larger than `max_area_frac` of the image are NOT inpainted,
         since filling them would invent water where a surfer might be.
    """
    s = img.shape[1] / 640.0
    open_px = open_px if open_px is not None else 1
    min_area = min_area if min_area is not None else max(4, round(4 * s))
    dilate_px = dilate_px if dilate_px is not None else max(1, round(2 * s ** 0.5))

    m = raw_glare_mask(img, tau_v, tau_s)
    if roi is not None:
        m &= roi
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1,) * 2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    m = keep[lab]

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    m = cv2.dilate(m, k)
    if roi is not None:
        m &= roi

    max_area = max_area_frac * m.size
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_area
    return keep[lab]


def remove_glare(img, work_long_side=2000, radius=None, **mask_kw):
    """Mask glare and fill it with Telea inpainting. Returns (out, mask).

    Large phone images are inpainted at `work_long_side` resolution and the
    result is pasted back only inside the full-resolution mask, so pixels
    outside the mask are untouched.
    """
    mask = glare_mask(img, **mask_kw)
    if not mask.any():
        return img.copy(), mask
    h, w = img.shape[:2]
    scale = min(1.0, work_long_side / max(h, w))
    if scale < 1.0:
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        msmall = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        msmall = cv2.dilate(msmall, np.ones((3, 3), np.uint8))
    else:
        small, msmall = img, mask
    r = radius if radius is not None else max(3, round(5 * small.shape[1] / 640))
    filled = cv2.inpaint(small, msmall * 255, r, cv2.INPAINT_TELEA)
    if scale < 1.0:
        filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
    out = img.copy()
    out[mask.astype(bool)] = filled[mask.astype(bool)]
    return out, mask
