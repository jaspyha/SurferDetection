"""Per-image settings found by inspecting the images.

HORIZON_OVERRIDE: horizon row as a fraction of image height, for images where
`find_horizon` locks onto a wave line or the beach instead.
CROPS: (x0, y0, x1, y1) as fractions of width/height, framing visible surfers,
used for the zoomed rows of the figures.
"""

HORIZON_OVERRIDE = {
    "IMG_6053_2": 0.50,
    "IMG_6095": 0.43,
    "LowerTrestles_2021_02_19_1151am_frame_11_left": 0.31,
    "PlesurePoint_2021_02_19_0137pm_frame_8_right": 0.42,
    "SteamerLane_2021_02_19_0116pm_frame_3_left": 0.42,
    "SteamerLane_2021_02_19_0146pm_frame_5_left": 0.425,
}

CROPS = {
    # Surfline (640x640)
    "Church_2021_02_19_1201pm_frame_23_right": (0.00, 0.40, 0.55, 0.56),
    "LowerTrestles_2021_02_19_1151am_frame_11_left": (0.25, 0.50, 0.90, 0.70),
    "PlesurePoint_2021_02_19_0137pm_frame_8_right": (0.00, 0.52, 0.60, 0.68),
    "SteamerLane_2021_02_19_0116pm_frame_3_left": (0.10, 0.62, 0.70, 0.78),
    "SteamerLane_2021_02_19_0146pm_frame_5_left": (0.00, 0.63, 0.65, 0.79),
    # iPhone 16 Pro, La Jolla
    "IMG_6037": (0.52, 0.64, 0.72, 0.74),
    "IMG_6040": (0.52, 0.58, 0.96, 0.69),
    "IMG_6044": (0.66, 0.62, 0.80, 0.70),
    "IMG_6050_2": (0.15, 0.58, 0.90, 0.67),
    "IMG_6051_2": (0.30, 0.66, 0.82, 0.75),
    "IMG_6053_2": (0.03, 0.52, 0.63, 0.67),
    "IMG_6095": (0.08, 0.55, 0.58, 0.72),
    "IMG_6111": (0.70, 0.69, 0.86, 0.75),
    "IMG_6129": (0.44, 0.745, 0.79, 0.79),
}

# Method parameters (hand-set; to be tuned on detection mAP once YOLO is trained)
CLAHE = dict(clip=2.0, tiles=8)
GLARE = dict(tau_v=220, tau_s=40, max_area_frac=0.01)
