"""Apply one preprocessing method to every Surfline image (train/valid/test)
and write a YOLO dataset to data/surfline_<method>/ (labels copied unchanged).

    python scripts/build_processed.py clahe zerodce_ft_e045
"""
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess.common import load_bgr  # noqa: E402
from preprocess.methods import METHODS  # noqa: E402

SRC = ROOT / "data" / "surfline"
for name in sys.argv[1:]:
    dst = ROOT / "data" / f"surfline_{name}"
    for sp in ["train", "valid", "test"]:
        (dst / sp / "images").mkdir(parents=True, exist_ok=True)
        (dst / sp / "labels").mkdir(parents=True, exist_ok=True)
        imgs = sorted((SRC / sp / "images").glob("*"))
        for i, p in enumerate(imgs):
            cv2.imwrite(str(dst / sp / "images" / (p.stem + ".png")), METHODS[name](load_bgr(p)),
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
            lab = SRC / sp / "labels" / (p.stem + ".txt")
            if lab.exists():
                shutil.copy(lab, dst / sp / "labels" / lab.name)
        print(name, sp, len(imgs), flush=True)
    (dst / "data.yaml").write_text(
        f"path: {dst}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: surfer\n")
