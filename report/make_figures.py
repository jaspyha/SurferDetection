"""Make the figures of the final report.  Run from the repo root:

    .venv/bin/python report/make_figures.py

Reads results/bootstrap_*.md and results/scores/*.json; the qualitative figure
also runs the frozen detector (needs the GPU weights in data/).
"""
import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})

# ---- method display names and colours -------------------------------------
LABEL = {"baseline": "Baseline", "clahe": "CLAHE", "zerodce_pre": "ZDCE++ (pre)",
         "zerodce_ft_e045": "ZDCE++ (FT)", "tophat": "Top-hat", "glare": "Mask+Telea",
         "m2net": "M2-Net", "glare_clahe": "Telea→CLAHE", "clahe_glare": "CLAHE→Telea",
         "m2net_zdce": "M2-Net→ZDCE", "zdce_m2net": "ZDCE→M2-Net"}
GROUP = {"baseline": "#555555", "clahe": "#1f77b4", "zerodce_pre": "#1f77b4",
         "zerodce_ft_e045": "#1f77b4", "tophat": "#1f77b4", "glare": "#d95f02",
         "m2net": "#d95f02", "glare_clahe": "#7b3294", "clahe_glare": "#7b3294",
         "m2net_zdce": "#7b3294", "zdce_m2net": "#7b3294"}
ORDER = ["baseline", "clahe", "zerodce_pre", "zerodce_ft_e045", "tophat", "glare", "m2net",
         "glare_clahe", "clahe_glare", "m2net_zdce", "zdce_m2net"]


def parse_boot(path):
    """-> {method: {metric: (est, lo, hi)}} from the bootstrap markdown table."""
    out = {}
    pat = re.compile(r"([\d.]+) \[([\d.]+), ([\d.]+)\]")
    for line in Path(path).read_text().splitlines():
        if not line.startswith("| ") or "(detector" in line:
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        if c[0] in ("method", "---") or len(c) < 7:
            continue
        m = [pat.search(c[i]) for i in (1, 3, 5)]
        if all(m):
            out[c[0]] = {k: tuple(float(g) for g in mm.groups())
                         for k, mm in zip(("count", "fp", "recall"), m)}
    return out


def bars(boot, title, fname):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    names = [n for n in ORDER if n in boot]
    for ax, key, lab in zip(axs, ("count", "fp", "recall"),
                            ("Count error (abs.)", "False detections / img", "Recall")):
        y = np.arange(len(names))[::-1]
        est = np.array([boot[n][key][0] for n in names])
        lo = np.array([boot[n][key][1] for n in names])
        hi = np.array([boot[n][key][2] for n in names])
        ax.barh(y, est, color=[GROUP[n] for n in names], height=0.7)
        ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="none", ecolor="k", lw=0.8, capsize=1.5)
        ax.axvline(est[0], color="k", lw=0.6, ls="--")
        ax.set_title(lab, fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[n] for n in names] if ax is axs[0] else [], fontsize=7)
        if key == "recall":
            ax.set_xlim(min(lo) - 0.03 if key == "recall" else 0, 1.0)
        else:
            ax.set_xlim(0, hi.max() * 1.08)
    fig.suptitle(title, fontsize=8, y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=300)
    plt.close(fig)


def group_fig(prefix, groups, title, fname):
    fig, axs = plt.subplots(1, len(groups), figsize=(3.4 * len(groups) / 1.0, 2.3), sharey=True)
    names = ["baseline", "clahe", "zerodce_ft_e045", "glare", "m2net", "glare_clahe", "m2net_zdce"]
    for ax, (g, gl) in zip(np.atleast_1d(axs), groups):
        vals = [json.load(open(ROOT / "results" / "scores" / f"{prefix}_{n}.json"))[g]["count_error"]
                for n in names]
        ax.bar(range(len(names)), vals, color=[GROUP[n] for n in names])
        ax.axhline(vals[0], color="k", lw=0.6, ls="--")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([LABEL[n] for n in names], rotation=55, ha="right", fontsize=6.5)
        ax.set_title(gl, fontsize=8)
    np.atleast_1d(axs)[0].set_ylabel("Count error")
    fig.suptitle(title, fontsize=8, y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=300)
    plt.close(fig)


def qualitative():
    from ultralytics import YOLO

    from preprocess.common import find_horizon, load_bgr
    from preprocess.methods import METHODS
    from scripts.score import label_path, read_labels

    rows = json.load(open(ROOT / "results/scores/test_b_baseline.json"))["rows"]
    # a glare image with many surfers that the baseline gets nearly right
    cand = [r for r in rows if r["glare"] and r["n_gt"] >= 6 and abs(r["n_pred"] - r["n_gt"]) <= 1]
    r = cand[0]
    path = ROOT / "data/surfline/test/images" / r["name"]
    img = load_bgr(path)
    h, w = img.shape[:2]
    gts = read_labels(label_path(path), w, h)
    x0 = int(max(0, min(g[0] for g in gts) - 40)); x1 = int(min(w, max(g[2] for g in gts) + 40))
    y0 = int(max(0, min(g[1] for g in gts) - 25)); y1 = int(min(h, max(g[3] for g in gts) + 25))
    model = YOLO(str(ROOT / "data/detector_best.pt"))
    cols = [("baseline", "Original"), ("clahe", "CLAHE"), ("zerodce_ft_e045", "Zero-DCE++ (FT)"),
            ("glare", "Mask + Telea"), ("m2net", "M2-Net")]
    fig, axs = plt.subplots(1, len(cols), figsize=(7.2, 1.7))
    for ax, (m, lab) in zip(axs, cols):
        out = METHODS[m](img)
        res = model.predict(out, imgsz=640, conf=0.25, verbose=False)[0]
        crop = cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        ax.imshow(crop)
        for b in res.boxes.xyxy.cpu().numpy():
            ax.add_patch(plt.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1],
                                       fill=False, ec="yellow", lw=0.8))
        ax.set_title(f"{lab}\n{len(res.boxes)} detected / {len(gts)} true", fontsize=7)
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "qualitative.png", dpi=300)
    plt.close(fig)
    print("qualitative:", r["name"])


if __name__ == "__main__":
    bars(parse_boot(ROOT / "results/bootstrap_test.md"),
         "Surfline test (370 images): mean with paired-bootstrap 95% CI; dashed = baseline",
         "bars_surfline.png")
    bars(parse_boot(ROOT / "results/bootstrap_phone.md"),
         "iPhone photos (96 images, 640 px detector input): mean with 95% CI", "bars_phone.png")
    group_fig("test_b", [("low_C", "Low surfer contrast (177)"), ("high_C", "High surfer contrast (193)"),
                         ("glare", "Glare (103)"), ("no_glare", "No glare (267)")],
              "Surfline test: count error by subgroup", "groups_surfline.png")
    if "--no-qual" not in sys.argv:
        qualitative()
