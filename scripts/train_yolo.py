"""Fine-tune a COCO-pretrained YOLO on Surfline. Run ONCE; the weights are then
frozen and every preprocessing method is scored with them.

    python scripts/train_yolo.py                 # defaults
    python scripts/train_yolo.py --epochs 1 --fraction 0.05   # smoke test

Settings are conservative for an 8 GB GPU and 7 GB of WSL RAM. Ultralytics'
built-in colour augmentation (hsv_h/s/v) is turned OFF so the detector is not
taught to ignore brightness/contrast changes, which would hide the effect of
our preprocessing. Geometric augmentation stays on.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "surfline" / "data.yaml"))
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--color-aug", action="store_true", help="keep ultralytics colour/brightness augmentation")
    ap.add_argument("--name", default="surfline_yolo11s")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        fraction=args.fraction,
        patience=20,
        seed=0,
        **({} if args.color_aug else dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)),  # default: no colour aug
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        cache=False,  # 7 GB RAM in WSL
    )
    print("Frozen weights:", ROOT / "runs" / args.name / "weights" / "best.pt")


if __name__ == "__main__":
    main()
