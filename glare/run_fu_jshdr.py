"""Run Fu et al.'s JSHDR model and create mask-constrained outputs.

The official SHIQ repository ships a Python 3.6/Linux compiled extension.
Run this script inside the compatible WSL environment after installing the
official dependencies and downloading ``jshdr.zip`` into the official
``network/checkpoints`` directory.

Example:
    python glare/run_fu_jshdr.py \
        --input-dir data/surfer_labels_result/images \
        --output-dir results/fu_jshdr

JSHDR predicts a highlight-intensity image (the official code commonly calls
this ``S``) and a highlight-removal image (``D``). The script thresholds S to
obtain a binary mask and uses D only inside that mask; pixels outside the mask
remain exactly equal to the original input.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/surfer_labels_result/images"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/fu_jshdr"))
    parser.add_argument(
        "--official-root",
        type=Path,
        default=Path("third_party/SHIQ/network"),
        help="Official SHIQ/network directory containing infer.py.",
    )
    parser.add_argument(
        "--python",
        default="python",
        help="Python executable from the compatible JSHDR environment.",
    )
    parser.add_argument("--checkpoint", default="jshdr")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="Normalized highlight-intensity threshold for the binary mask.",
    )
    parser.add_argument(
        "--keep-official-output",
        action="store_true",
        help="Keep raw official outputs under output-dir/official.",
    )
    return parser.parse_args()


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def choose_output(files: Iterable[Path], keywords: tuple[str, ...], kind: str) -> Path:
    candidates = [
        path for path in files
        if any(keyword in path.stem.lower() for keyword in keywords)
    ]
    if len(candidates) == 1:
        return candidates[0]
    names = ", ".join(path.name for path in files) or "<none>"
    raise RuntimeError(
        f"Could not uniquely identify JSHDR {kind} output. "
        f"Candidates in the official output directory: {names}. "
        f"Inspect that directory and adjust choose_output() if the upstream "
        f"version uses different names."
    )


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image: {path}")
    return image


def make_mask(highlight: np.ndarray, threshold: float) -> np.ndarray:
    if highlight.ndim == 3:
        highlight = cv2.cvtColor(highlight, cv2.COLOR_BGR2GRAY)
    values = highlight.astype(np.float32)
    if values.max() > 1.0:
        values /= 255.0
    return (values >= threshold).astype(np.uint8) * 255


def save_mask_composite(
    original_path: Path,
    restored_path: Path,
    mask_path: Path,
    output_dir: Path,
    threshold: float,
) -> float:
    original = read_bgr(original_path)
    restored = read_bgr(restored_path)
    highlight = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if highlight is None:
        raise RuntimeError(f"Unable to read JSHDR highlight output: {mask_path}")

    height, width = original.shape[:2]
    restored = cv2.resize(restored, (width, height), interpolation=cv2.INTER_CUBIC)
    highlight = cv2.resize(highlight, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = make_mask(highlight, threshold)

    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    composite = (
        original.astype(np.float32) * (1.0 - alpha)
        + restored.astype(np.float32) * alpha
    ).clip(0, 255).astype(np.uint8)

    overlay = original.copy()
    red = np.zeros_like(overlay)
    red[:, :] = (0, 0, 255)
    selected = mask > 0
    overlay[selected] = (
        0.5 * overlay[selected] + 0.5 * red[selected]
    ).astype(np.uint8)

    stem = original_path.stem
    cv2.imwrite(str(output_dir / "original" / original_path.name), original)
    cv2.imwrite(str(output_dir / "restored" / f"{stem}.png"), restored)
    cv2.imwrite(str(output_dir / "mask" / f"{stem}.png"), mask)
    cv2.imwrite(str(output_dir / "composite" / f"{stem}.png"), composite)
    cv2.imwrite(str(output_dir / "overlay" / f"{stem}.jpg"), overlay)
    return float(np.count_nonzero(mask) / mask.size)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    official_root = args.official_root.resolve()
    output_dir = args.output_dir.resolve()
    infer_script = official_root / "infer.py"

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not infer_script.is_file():
        raise FileNotFoundError(f"Official inference script not found: {infer_script}")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")

    inputs = image_files(input_dir)
    if not inputs:
        raise FileNotFoundError(f"No images found in {input_dir}")

    for name in ("original", "restored", "mask", "composite", "overlay"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    raw_root = output_dir / "official"
    if args.keep_official_output:
        raw_root.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    for index, input_path in enumerate(inputs, start=1):
        raw_dir = raw_root / input_path.stem
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{index}/{len(inputs)}] {input_path.name}")
        subprocess.run(
            [
                args.python,
                str(infer_script),
                "--checkpoint",
                args.checkpoint,
                "--image_path",
                str(input_path),
                "--results_path",
                str(raw_dir),
            ],
            cwd=official_root,
            check=True,
        )

        outputs = image_files(raw_dir)
        restored = choose_output(
            outputs,
            ("_d", "_diffuse", "restore", "remov", "output"),
            "removal",
        )
        highlight = choose_output(
            outputs,
            ("_s", "highlight", "specular", "intensity", "mask"),
            "highlight-intensity/mask",
        )
        coverage = save_mask_composite(
            input_path,
            restored,
            highlight,
            output_dir,
            args.threshold,
        )
        records.append(
            {
                "image": input_path.name,
                "restored_output": str(restored),
                "highlight_output": str(highlight),
                "mask_threshold": args.threshold,
                "mask_coverage": coverage,
            }
        )
        if not args.keep_official_output:
            shutil.rmtree(raw_dir)

    manifest = output_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    print(f"Saved {len(records)} images under {output_dir}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()

