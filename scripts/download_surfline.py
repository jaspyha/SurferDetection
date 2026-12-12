"""Download the Surfline Surfer Spotting dataset from Roboflow in YOLOv8 format.

    export ROBOFLOW_API_KEY=...        # Roboflow > Settings > API Keys
    python scripts/download_surfline.py --list           # show versions
    python scripts/download_surfline.py --version 2      # download one

Pick the version WITHOUT Roboflow's brightness augmentation (check the
version's Preprocessing/Augmentation summary on the dataset page). Augmentation
only applies to the train split, but brightness jitter would blur the very
low-contrast effect we are measuring.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env(path=ROOT / ".env"):
    """Read KEY=VALUE lines from .env into os.environ (without overriding)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def main():
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="surfline")
    ap.add_argument("--project", default="surfer-spotting")
    ap.add_argument("--version", type=int)
    ap.add_argument("--list", action="store_true", help="list versions and exit")
    ap.add_argument("--out", default=str(ROOT / "data" / "surfline"))
    args = ap.parse_args()

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Set ROBOFLOW_API_KEY first (never commit it).")

    from roboflow import Roboflow

    project = Roboflow(api_key=key).workspace(args.workspace).project(args.project)
    if args.list or args.version is None:
        for v in project.versions():
            print(v.version, v.id)
        return
    ds = project.version(args.version).download("yolov8", location=args.out)
    print("Downloaded to", ds.location)


if __name__ == "__main__":
    main()
