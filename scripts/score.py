"""Score a preprocessing method with the FROZEN detector.

    python scripts/score.py --method baseline
    python scripts/score.py --method clahe glare glare_clahe clahe_glare
    python scripts/score.py --method all --split test

For each method: preprocess every image of the split, run the detector, and
report mAP@0.5, count error, false detections per image and seconds per image,
overall and grouped by surfer contrast C and glare fraction G.

Groups are computed from the ORIGINAL images and ground-truth boxes, so they
are identical for every method:
    low-C  / high-C : image median C below / above the split's median
    glare  / no-glare : glare fraction G of the water >= G_MIN / below
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocess.common import find_horizon, load_bgr, water_mask  # noqa: E402
from preprocess.methods import METHODS  # noqa: E402
from preprocess.metrics import glare_fraction, local_C  # noqa: E402

CONF = 0.25      # threshold for counting
IOU_MATCH = 0.5
G_MIN = 0.01     # an image "has glare" if >= 1% of its water pixels are glare


def read_labels(path, w, h):
    """YOLO txt -> list of (x0, y0, x1, y1) pixel boxes (floats, no rounding)."""
    boxes = []
    if path.exists():
        for line in path.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h))
            elif len(p) >= 7:  # polygon (x y x y ...): use its bounding box
                v = [float(t) for t in p[1:]]
                xs, ys = v[0::2], v[1::2]
                boxes.append((min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h))
    return boxes


def label_path(img_path):
    return img_path.parent.parent / "labels" / (img_path.stem + ".txt")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(preds, gts):
    """Greedy match by confidence. Returns (true positives, false positives)."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda d: -d[4]):
        best, bj = IOU_MATCH, None
        for j, g in enumerate(gts):
            if j not in used and iou(p[:4], g) >= best:
                best, bj = iou(p[:4], g), j
        if bj is not None:
            used.add(bj)
            tp += 1
    return tp, len(preds) - tp


def image_groups(images):
    """Per-image median C and glare fraction G, from the original images."""
    info = {}
    for p in images:
        img = load_bgr(p)
        h, w = img.shape[:2]
        gts = read_labels(label_path(p), w, h)
        hz = find_horizon(img)
        cs = [local_C(img, tuple(int(round(v)) for v in b)) for b in gts
              if int(round(b[2])) > int(round(b[0])) and int(round(b[3])) > int(round(b[1]))]
        info[p.name] = dict(
            n_gt=len(gts),
            C=float(np.median(cs)) if cs else float("nan"),
            G=glare_fraction(img, water_mask(img, hz)),
        )
    med = np.nanmedian([v["C"] for v in info.values()])
    for v in info.values():
        v["lowC"] = bool(v["C"] < med)
        v["glare"] = bool(v["G"] >= G_MIN)
    return info, float(med)


def summarize(rows):
    n = len(rows)
    if n == 0:
        return None
    gt = sum(r["n_gt"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    return dict(
        images=n, gt_boxes=gt,
        recall=tp / gt if gt else float("nan"),
        count_error=float(np.mean([abs(r["n_pred"] - r["n_gt"]) for r in rows])),
        count_bias=float(np.mean([r["n_pred"] - r["n_gt"] for r in rows])),
        false_det_per_img=fp / n,
    )


def score_method(name, model, images, groups, split_dir, imgsz, out_dir, no_map=False):
    fn = METHODS[name]
    tmp = ROOT / "data" / "eval_tmp" / name
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "images").mkdir(parents=True)
    (tmp / "labels").mkdir(parents=True)

    rows, times = [], []
    for p in images:
        img = load_bgr(p)
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        out = fn(img)
        times.append(time.perf_counter() - t0)
        cv2.imwrite(str(tmp / "images" / (p.stem + ".png")), out,
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])  # lossless, fast
        gts = read_labels(label_path(p), w, h)
        (tmp / "labels" / (p.stem + ".txt")).write_text("".join(
            f"0 {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} {(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}\n"
            for b in gts))

        res = model.predict(out, imgsz=imgsz, conf=CONF, verbose=False)[0]
        preds = [(*b[:4], b[4]) for b in res.boxes.data.cpu().numpy().tolist()]
        tp, fp = match(preds, gts)
        g = groups[p.name]
        rows.append(dict(name=p.name, n_gt=len(gts), n_pred=len(preds), tp=tp, fp=fp,
                         lowC=g["lowC"], glare=g["glare"]))

    # mAP@0.5 over the preprocessed images (standard low-conf evaluation)
    v = None
    if not no_map:
        yaml = tmp / "data.yaml"
        yaml.write_text(f"path: {tmp}\ntrain: images\nval: images\nnames:\n  0: surfer\nnc: 1\n")
        v = model.val(data=str(yaml), split="val", imgsz=imgsz, batch=16, verbose=False,
                      plots=False, project=str(ROOT / "runs" / "score_val"), name=name,
                      exist_ok=True)

    result = dict(
        method=name, split=split_dir, imgsz=imgsz, conf=CONF,
        mAP50=float(v.box.map50) if v else None,
        mAP50_95=float(v.box.map) if v else None,
        rows=rows,
        sec_per_img=float(np.mean(times)),
        overall=summarize(rows),
        low_C=summarize([r for r in rows if r["lowC"]]),
        high_C=summarize([r for r in rows if not r["lowC"]]),
        glare=summarize([r for r in rows if r["glare"]]),
        no_glare=summarize([r for r in rows if not r["glare"]]),
    )
    (out_dir / f"{split_dir}_{name}.json").write_text(json.dumps(result, indent=2))
    shutil.rmtree(tmp)
    return result


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_summary(split_dir, out_dir):
    names = list(METHODS)
    rs = []
    for n in names:
        f = out_dir / f"{split_dir}_{n}.json"
        if f.exists():
            rs.append(json.loads(f.read_text()))
    lines = [f"Split: {split_dir}  (count threshold conf={CONF}, IoU={IOU_MATCH})\n",
             "| method | mAP50 | count err | bias | false det/img | recall | s/img |",
             "|---|---|---|---|---|---|---|"]
    for r in rs:
        o = r["overall"]
        lines.append(f"| {r['method']} | {fmt(r['mAP50'])} | {fmt(o['count_error'], 2)} | "
                     f"{fmt(o['count_bias'], 2)} | {fmt(o['false_det_per_img'], 2)} | "
                     f"{fmt(o['recall'])} | {fmt(r['sec_per_img'], 3)} |")
    for key, title in [("low_C", "low surfer contrast"), ("high_C", "high surfer contrast"),
                       ("glare", "glare images"), ("no_glare", "no-glare images")]:
        s0 = rs[0][key] if rs else None
        lines += [f"\n{title} ({s0['images'] if s0 else 0} images)\n",
                  "| method | count err | bias | false det/img | recall |", "|---|---|---|---|---|"]
        for r in rs:
            s = r[key]
            if s:
                lines.append(f"| {r['method']} | {fmt(s['count_error'], 2)} | {fmt(s['count_bias'], 2)} | "
                             f"{fmt(s['false_det_per_img'], 2)} | {fmt(s['recall'])} |")
    (out_dir / f"summary_{split_dir}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", nargs="+", default=["baseline"],
                    help="names from preprocess/methods.py, or 'all'")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test", "all"])
    ap.add_argument("--data", default=str(ROOT / "data" / "surfline"))
    ap.add_argument("--weights", default=str(ROOT / "data" / "detector_best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tag", default="", help="name for result files (default: split)")
    ap.add_argument("--no-map", action="store_true", help="skip the mAP pass (faster)")
    ap.add_argument("--limit", type=int, default=0, help="first N images (smoke test)")
    args = ap.parse_args()

    names = list(METHODS) if args.method == ["all"] else args.method
    for n in names:
        if n not in METHODS:
            sys.exit(f"unknown method {n}; choose from {list(METHODS)}")

    splits = ["train", "valid", "test"] if args.split == "all" else [args.split]
    images = sorted(f for sp in splits for f in (Path(args.data) / sp / "images").glob("*"))
    tag = args.tag or args.split
    if args.limit:
        images = images[: args.limit]
    out_dir = ROOT / "results" / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(args.weights)

    groups, med = image_groups(images)
    print(f"{len(images)} images; median surfer contrast C = {med:.2f}; "
          f"{sum(g['glare'] for g in groups.values())} images with glare (G >= {G_MIN:.0%})")
    for n in names:
        r = score_method(n, model, images, groups, tag, args.imgsz, out_dir, args.no_map)
        o = r["overall"]
        print(f"{n:12s} mAP50={fmt(r['mAP50'])} count_err={o['count_error']:.2f} "
              f"false/img={o['false_det_per_img']:.2f} s/img={r['sec_per_img']:.3f}")
    write_summary(tag, out_dir)


if __name__ == "__main__":
    main()
