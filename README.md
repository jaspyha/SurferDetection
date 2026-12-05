# SurferDetection
Preprocessing and Detection Pipeline for Surfers.

## YOLO training

Download the Surfline Surfer Spotting dataset from Roboflow in YOLOv8 format,
with brightness augmentation disabled, and unzip it to
`data/Surfline/`. Preserve the Roboflow `train`/`valid`/`test` split and make
sure the single class is named `surfer`.

Install Ultralytics and PyYAML in the training environment, then run:

```bash
python -m pip install ultralytics pyyaml
python scripts/train_yolo.py --data data/Surfline/data.yaml
```

The default run uses `yolov8s.pt`, 640px images, batch size 4, and 2 dataloader
workers. Outputs are written to `runs/surfline/yolov8s-640/`; the detector
checkpoint to share is usually `weights/best.pt` in that directory.

Phone photos belong in `data/PhoneData/` and should remain separate from the
Surfline detector dataset while annotation is being completed.
