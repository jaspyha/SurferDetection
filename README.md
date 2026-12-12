# SurferDetection
Improving surfer counting in surf-camera images with low contrast and sun glare
(ECE 253 final project, Jasper Ha and Ying Gao). A YOLO11s detector is trained once on
the Surfline Surfer Spotting dataset and frozen; each preprocessing method is inserted
in front of it and scored on count error, false detections, recall and mAP.
The final report is in `report/report.pdf` (source: `report/report.tex`).

## Setup
```
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```
`.env` must contain `ROBOFLOW_API_KEY` for the Surfline download.

## Data
- **Surfline Surfer Spotting** (train/valid/test, 640x640): `python scripts/download_surfline.py`
  (version without brightness augmentation), unzipped to `data/surfline/`.
- **La Jolla iPhone test set** (96 photos, 422 surfer boxes, test only):
  `data/surfer_labels_result/` (images via Git LFS, YOLO labels). The same set is in the
  Roboflow project `lajollashores`. `PhoneData/` and `SurflineData/` hold a few sample frames.

## Pipeline
1. `python scripts/train_yolo.py` - fine-tune YOLO11s on Surfline (colour augmentation off), then freeze.
   (`scripts/train_yolo_v8.py` is an earlier YOLOv8 draft kept for reference.)
2. Preprocessing methods, all registered in `preprocess/methods.py`:
   - Low contrast: `clahe.py` (CLAHE on LAB lightness, water only), `zerodce.py` (Zero-DCE++),
     `scripts/finetune_zerodce.py` (fine-tune on Surfline water crops), `revised.py` (top-hat).
   - Sun glare: `glare.py` (HSV mask + Telea inpainting), `m2net.py` (M2-Net highlight removal),
     `glare/` (Fu et al. JSHDR pipeline, see `glare/FU_JSHDR.md`).
3. `python scripts/score.py --method all --split test` - score with the frozen detector
   (`--imgsz`, `--tag` for the phone runs); `scripts/build_processed.py` builds processed
   datasets for the retrained-detector experiment.
4. `python scripts/bootstrap.py` - paired bootstrap 95% CIs.
5. `python scripts/run_classical.py` - qualitative classical-method figures.

## Results
- `results/scores/summary_*.md`, `results/bootstrap_*.md`: tables used in the report.
- `results/classical/`: per-image outputs and figures of the classical corrections.
- `report/make_figures.py`: regenerates the report figures.

Headline: no preprocessing method lowers the baseline count error (0.86 on Surfline test);
see the report for the analysis.
