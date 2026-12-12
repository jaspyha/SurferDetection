"""Run the classical fixes on Surfline and iPhone images and make figures.

Variants per image:
  orig   - input
  clahe  - contrast fix only (CLAHE on L, water only)
  glare  - glare fix only (HSV mask + Telea inpaint)
  both   - glare fix then contrast fix (proposed order)
  c2g    - contrast fix then glare fix (opposite order, for comparison)

Usage: .venv/bin/python scripts/run_classical.py
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess.common import load_bgr, find_horizon, water_mask  # noqa: E402
from preprocess.clahe import apply_clahe  # noqa: E402
from preprocess.glare import remove_glare, glare_mask  # noqa: E402
from preprocess import metrics as M  # noqa: E402
from config import HORIZON_OVERRIDE, CROPS, CLAHE, GLARE  # noqa: E402

DATASETS = {"surfline": ROOT / "SurflineData", "phone": ROOT / "PhoneData"}
OUT = ROOT / "results" / "classical"
FIG = OUT / "figures"
VARIANTS = ["orig", "clahe", "glare", "both"]
TITLES = {"orig": "Original", "clahe": "Contrast fix only (CLAHE)",
          "glare": "Glare fix only (mask + Telea)", "both": "Both (glare → CLAHE)",
          "c2g": "Both (CLAHE → glare)"}


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def shrink(img, long_side=1600):
    s = min(1.0, long_side / max(img.shape[:2]))
    return img if s == 1.0 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def crop(img, frac):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = frac
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def overlay(img, mask, horizon=None, color=(0, 0, 255)):
    o = img.copy()
    m = mask.astype(bool)
    o[m] = (0.4 * o[m] + 0.6 * np.array(color)).astype(np.uint8)
    if horizon is not None:
        t = max(1, img.shape[0] // 800)
        cv2.line(o, (0, horizon), (img.shape[1], horizon), (0, 255, 255), t)
    return o


def get_horizon(name, img):
    if name in HORIZON_OVERRIDE:
        return int(HORIZON_OVERRIDE[name] * img.shape[0]), "manual"
    return find_horizon(img), "auto"


def process(img, horizon):
    roi = water_mask(img, horizon)
    t0 = time.perf_counter()
    clahe = apply_clahe(img, horizon=horizon, **CLAHE)
    t_clahe = time.perf_counter() - t0
    t0 = time.perf_counter()
    glare, mask = remove_glare(img, roi=roi, **GLARE)
    t_glare = time.perf_counter() - t0
    both = apply_clahe(glare, horizon=horizon, **CLAHE)
    c2g, mask_c2g = remove_glare(clahe, roi=roi, **GLARE)
    return dict(orig=img, clahe=clahe, glare=glare, both=both, c2g=c2g), \
        dict(mask=mask, mask_c2g=mask_c2g, roi=roi, t_clahe=t_clahe, t_glare=t_glare)


def per_image_figure(name, ds, V, info, horizon, path):
    fr = CROPS.get(name)
    roi = info["roi"]
    ncols, cw = 4, 4.5
    a = V["orig"].shape[0] / V["orig"].shape[1]
    ac = crop(V["orig"], fr).shape[0] / crop(V["orig"], fr).shape[1] if fr else 0.01
    hr = [cw * a, cw * ac, max(cw * a, 3.2)]
    fig = plt.figure(figsize=(ncols * cw, sum(hr) + 1.6))
    gs = fig.add_gridspec(3, ncols, height_ratios=hr, hspace=0.18, wspace=0.03)
    for j, v in enumerate(VARIANTS):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(rgb(shrink(V[v])))
        ax.set_title(TITLES[v], fontsize=12)
        if fr:
            h, w = shrink(V[v]).shape[:2]
            ax.add_patch(plt.Rectangle((fr[0] * w, fr[1] * h), (fr[2] - fr[0]) * w, (fr[3] - fr[1]) * h,
                                       fill=False, ec="yellow", lw=1.2))
        ax.axis("off")
        if fr:
            ax = fig.add_subplot(gs[1, j])
            ax.imshow(rgb(crop(V[v], fr)))
            ax.axis("off")
    # third row: mask overlay (full + crop) and water luminance histograms
    ov = overlay(V["orig"], info["mask"], horizon)
    ax = fig.add_subplot(gs[2, 0])
    ax.imshow(rgb(shrink(ov)))
    ax.set_title(f"Glare mask (red), horizon (yellow)\nmasked: {100 * info['mask'].mean():.2f}% of image", fontsize=10)
    ax.axis("off")
    if fr:
        ax = fig.add_subplot(gs[2, 1])
        ax.imshow(rgb(crop(ov, fr)))
        ax.set_title("Glare mask, zoom", fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(gs[2, 2:])
    for v, c in [("orig", "#555555"), ("clahe", "#1f77b4"), ("glare", "#d62728"), ("both", "#2ca02c")]:
        L = cv2.cvtColor(V[v], cv2.COLOR_BGR2LAB)[..., 0][roi.astype(bool)]
        hist = np.convolve(np.bincount(L, minlength=256) / L.size, np.ones(5) / 5, mode="same")
        ax.plot(hist, color=c, lw=1.4, ls="--" if v == "glare" else "-",
                label=f"{TITLES[v]}  (RMS {L.std():.1f})")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Lightness L (water region)")
    ax.set_title("Lightness histogram of the water region (fraction of pixels)", fontsize=10)
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{ds}: {name}", fontsize=13)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def clahe_grid(name, img, horizon, path):
    clips, tiles = [1.0, 2.0, 4.0], [4, 8, 16]
    fr = CROPS[name]
    fig, axes = plt.subplots(len(clips), len(tiles) + 1, figsize=(4.2 * (len(tiles) + 1), 3.0 * len(clips)))
    for i, c in enumerate(clips):
        axes[i, 0].imshow(rgb(crop(img, fr)))
        axes[i, 0].set_title("Original", fontsize=10)
        for j, t in enumerate(tiles):
            e = apply_clahe(img, clip=c, tiles=t, horizon=horizon)
            axes[i, j + 1].imshow(rgb(crop(e, fr)))
            axes[i, j + 1].set_title(f"clip={c:g}, tiles={t}", fontsize=10)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(f"CLAHE parameter sweep (zoom on surfers): {name}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def full_vs_water(name, img, horizon, path):
    a = apply_clahe(img, horizon=None, **CLAHE)
    b = apply_clahe(img, horizon=horizon, **CLAHE)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, im, t in zip(axes, [img, a, b], ["Original", "CLAHE on whole image", "CLAHE on water only (ours)"]):
        ax.imshow(rgb(shrink(im)))
        ax.set_title(t)
        ax.axis("off")
    fig.suptitle(f"Restricting CLAHE to the water: {name}")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def glare_thresholds(name, img, horizon, path):
    roi = water_mask(img, horizon)
    settings = [(200, 40), (220, 40), (240, 40), (220, 20), (220, 60)]
    fig, axes = plt.subplots(1, len(settings) + 1, figsize=(4 * (len(settings) + 1), 4.2))
    axes[0].imshow(rgb(shrink(img, 1000)))
    axes[0].set_title("Original")
    for ax, (tv, ts) in zip(axes[1:], settings):
        m = glare_mask(img, tau_v=tv, tau_s=ts, roi=roi, max_area_frac=GLARE["max_area_frac"])
        ax.imshow(rgb(shrink(overlay(img, m, horizon), 1000)))
        ax.set_title(f"τV={tv}, τS={ts}\nmasked {100 * m.mean():.2f}%", fontsize=10)
    for a in axes:
        a.axis("off")
    fig.suptitle(f"Glare mask vs. thresholds: {name}")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def order_figure(name, V, info, horizon, path):
    fr = CROPS[name]
    roi = info["roi"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 8), height_ratios=[1, 0.6])
    for j, v in enumerate(["orig", "both", "c2g"]):
        axes[0, j].imshow(rgb(shrink(V[v])))
        G = M.glare_fraction(V[v], roi, GLARE["tau_v"], GLARE["tau_s"])
        axes[0, j].set_title(f"{TITLES[v]}\nG = {100 * G:.2f}% of water", fontsize=11)
        axes[1, j].imshow(rgb(crop(V[v], fr)))
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(f"Order of the two fixes: {name}   "
                 f"(mask: {100 * info['mask'].mean():.2f}% glare-first vs {100 * info['mask_c2g'].mean():.2f}% CLAHE-first)")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    cache = {}
    for ds, folder in DATASETS.items():
        (OUT / ds).mkdir(parents=True, exist_ok=True)
        for p in sorted(folder.glob("*.jpg")):
            name = p.stem
            img = load_bgr(p)
            horizon, hsrc = get_horizon(name, img)
            V, info = process(img, horizon)
            for v in ["clahe", "glare", "both", "c2g"]:
                cv2.imwrite(str(OUT / ds / f"{name}_{v}.jpg"), V[v], [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(OUT / ds / f"{name}_mask.png"), info["mask"] * 255)
            per_image_figure(name, ds, V, info, horizon, FIG / f"{ds}_{name}.jpg")
            roi = info["roi"]
            for v in ["orig", "clahe", "glare", "both", "c2g"]:
                rows.append(dict(
                    dataset=ds, image=name, variant=v, horizon_frac=round(horizon / img.shape[0], 3),
                    horizon_src=hsrc,
                    G_pct=round(100 * M.glare_fraction(V[v], roi, GLARE["tau_v"], GLARE["tau_s"]), 3),
                    rms_water=round(M.rms_contrast(V[v], roi), 2),
                    entropy_water=round(M.entropy(V[v], roi), 3),
                    rms_crop=round(M.rms_contrast(crop(V[v], CROPS[name])), 2) if name in CROPS else "",
                    mask_pct=round(100 * info["mask"].mean(), 3) if v in ("glare", "both") else "",
                    time_s=round(info["t_clahe"], 3) if v == "clahe" else
                           round(info["t_glare"], 3) if v == "glare" else "",
                    megapixels=round(img.shape[0] * img.shape[1] / 1e6, 1),
                ))
            cache[name] = (img, horizon, V, info)
            print(f"{ds:8s} {name:48s} horizon={horizon / img.shape[0]:.2f}({hsrc}) "
                  f"mask={100 * info['mask'].mean():.2f}%  t_clahe={info['t_clahe']:.2f}s t_glare={info['t_glare']:.2f}s")

    with open(OUT / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Summary figures on representative images
    for name in ["SteamerLane_2021_02_19_0146pm_frame_5_left", "IMG_6050_2"]:
        img, hz, _, _ = cache[name]
        clahe_grid(name, img, hz, FIG / f"clahe_grid_{name}.jpg")
    for name in ["IMG_6111", "PlesurePoint_2021_02_19_0137pm_frame_8_right"]:
        img, hz, _, _ = cache[name]
        full_vs_water(name, img, hz, FIG / f"clahe_full_vs_water_{name}.jpg")
    for name in ["IMG_6037", "LowerTrestles_2021_02_19_1151am_frame_11_left"]:
        img, hz, _, _ = cache[name]
        glare_thresholds(name, img, hz, FIG / f"glare_thresholds_{name}.jpg")
    for name in ["IMG_6037", "LowerTrestles_2021_02_19_1151am_frame_11_left"]:
        img, hz, V, info = cache[name]
        order_figure(name, V, info, hz, FIG / f"order_{name}.jpg")

    # Markdown summary table
    lines = ["| dataset | image | variant | G % | RMS water | entropy | RMS crop | mask % | time s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["variant"] == "c2g":
            continue
        lines.append(f"| {r['dataset']} | {r['image'][:24]} | {r['variant']} | {r['G_pct']} | {r['rms_water']} | "
                     f"{r['entropy_water']} | {r['rms_crop']} | {r['mask_pct']} | {r['time_s']} |")
    (OUT / "metrics.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {len(rows)} metric rows to {OUT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
