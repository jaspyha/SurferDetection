"""Train the frozen Surfline surfer detector.

Example:
    python scripts/train_yolo.py --data data/Surfline/data.yaml

The defaults are intentionally conservative for a WSL machine with limited
system RAM. The script uses Ultralytics' built-in train/val/test handling and
does not modify the dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/Surfline/data.yaml"),
        help="Roboflow YOLOv8 data.yaml (default: data/Surfline/data.yaml)",
    )
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Ultralytics checkpoint or model name (default: yolov8s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Keep small on WSL; lower to 2 or 1 if GPU memory is insufficient.",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0", help="CUDA device, cpu, or auto")
    parser.add_argument("--project", type=Path, default=Path("runs/surfline"))
    parser.add_argument("--name", default="yolov8s-640")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def validate_dataset(data_file: Path) -> None:
    if not data_file.is_file():
        raise FileNotFoundError(
            f"Dataset config not found: {data_file}. "
            "Unzip the Roboflow YOLOv8 export under data/Surfline/."
        )

    import yaml

    config: dict[str, Any] = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    names = config.get("names")
    valid_names = names in ({0: "surfer"}, {"0": "surfer"}, ["surfer"])
    if not valid_names:
        raise ValueError(
            f"Expected one class named 'surfer' in {data_file}, found: {names!r}"
        )


def main() -> None:
    args = parse_args()
    validate_dataset(args.data)

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(args.project),
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        pretrained=True,
        deterministic=True,
        plots=True,
    )


if __name__ == "__main__":
    main()

