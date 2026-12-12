"""Bootstrap 95% confidence intervals from the per-image rows saved by score.py.

    python scripts/bootstrap.py            # writes results/bootstrap_{test,phone}.md

Images are resampled with replacement (same draws for every method, so
differences against the baseline are paired). Metrics: count error, false
detections per image, recall. mAP is not resampled (it is not a per-image sum).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "scores"
B = 2000
RNG = np.random.default_rng(0)

SETS = {"test": "Surfline test", "phone": "Phone photos"}
FROZEN = ["baseline", "clahe", "glare", "glare_clahe", "clahe_glare", "tophat", "zerodce_pre",
          "zerodce_ft_e045", "m2net", "m2net_zdce", "zdce_m2net"]
RETRAINED = [("clahe", "clahe (detector retrained on CLAHE)"),
             ("zerodce_ft_e045", "zerodce_ft_e045 (detector retrained)")]
EXTRA = [("coloraug", "baseline (detector trained with colour aug)")]


def load(fname):
    f = S / fname
    return None if not f.exists() else json.loads(f.read_text())["rows"]


def arrays(rows):
    rows = sorted(rows, key=lambda r: r["name"])
    return (np.array([r["n_gt"] for r in rows]), np.array([r["n_pred"] for r in rows]),
            np.array([r["tp"] for r in rows]), np.array([r["fp"] for r in rows]),
            [r["name"] for r in rows])


def metrics(gt, pred, tp, fp, idx):
    g, p, t, f = gt[idx], pred[idx], tp[idx], fp[idx]
    return np.array([np.abs(p - g).mean(), f.mean(), t.sum() / max(g.sum(), 1)])


def ci(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def main():
    for key, title in SETS.items():
        entries = []
        for m in FROZEN:
            r = load(f"{key}_b_{m}.json")
            if r:
                entries.append((m, r))
        for m, label in RETRAINED:
            r = load(f"{key}_b_ft_{m}_{m}.json")
            if r:
                entries.append((label, r))
        for m, label in EXTRA:
            r = load(f"{key}_b_{m}_baseline.json")
            if r:
                entries.append((label, r))
        if not entries or entries[0][0] != "baseline":
            continue
        data = {n: arrays(r) for n, r in entries}
        names0 = data["baseline"][4]
        n = len(names0)
        draws = RNG.integers(0, n, size=(B, n))
        base = data["baseline"]
        pb = np.array([metrics(*base[:4], d) for d in draws])
        lines = [f"# {title}: bootstrap 95% CIs ({n} images, {B} resamples)\n",
                 "Point estimate [95% CI]. Diff = method minus baseline, paired; "
                 "**bold** = interval excludes 0.\n",
                 "| method | count error | diff | false det/img | diff | recall | diff |",
                 "|---|---|---|---|---|---|---|"]
        for name, _ in entries:
            d = data[name]
            if d[4] != names0:
                continue
            pt = metrics(*d[:4], np.arange(n))
            bs = np.array([metrics(*d[:4], i) for i in draws])
            lo, hi = ci(bs)
            row = [name]
            for j, nd in enumerate([2, 2, 3]):
                row.append(f"{pt[j]:.{nd}f} [{lo[j]:.{nd}f}, {hi[j]:.{nd}f}]")
                if name == "baseline":
                    row.append("-")
                else:
                    diff = bs[:, j] - pb[:, j]
                    dl, dh = ci(diff)
                    s = f"{pt[j] - metrics(*base[:4], np.arange(n))[j]:+.{nd}f} [{dl:+.{nd}f}, {dh:+.{nd}f}]"
                    row.append(f"**{s}**" if dl > 0 or dh < 0 else s)
            lines.append("| " + " | ".join(row) + " |")
        out = ROOT / "results" / f"bootstrap_{key}.md"
        out.write_text("\n".join(lines) + "\n")
        print("\n".join(lines), "\n")


if __name__ == "__main__":
    main()
