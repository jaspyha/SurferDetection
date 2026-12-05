# Fu et al. JSHDR pipeline

The vendored code in `third_party/SHIQ/` is the official implementation of
Fu et al.'s CVPR 2021 JSHDR method. The repository contains a Linux x86-64
Python 3.6 compiled extension, so run it in the WSL/legacy environment rather
than the macOS project environment.

## Option A: run locally on Apple Silicon with Docker

Your Mac is Apple Silicon, while the official repository ships an x86-64
Linux/Python 3.6 extension. Install Docker Desktop, download the pretrained
weights, and then run from the repository root:

```bash
bash glare/run_fu_docker.sh
```

The Docker image uses `linux/amd64` emulation. It may be slower than native
execution, but it keeps the official method and does not require WSL.

## Option B: run in WSL/Linux

The official README specifies Python 3.6, PyTorch 1.5, and Pillow. Download
the pretrained `jshdr.zip` from the official SHIQ README and unzip it under:

```text
third_party/SHIQ/network/checkpoints/
```

The weights must be available as the checkpoint name `jshdr`, matching the
default in the official `infer.py`.

## Run on the phone test set

From the repository root:

```bash
python glare/run_fu_jshdr.py \
  --input-dir data/surfer_labels_result/images \
  --output-dir results/fu_jshdr
```

The script saves:

```text
results/fu_jshdr/
├── original/
├── restored/    # raw JSHDR removal output
├── mask/        # thresholded JSHDR highlight-intensity output
├── composite/   # original outside mask, JSHDR inside mask
├── overlay/     # visual QA
└── manifest.jsonl
```

The `composite/` directory is the image set to pass to the common YOLO
scoring script. The default mask threshold is `0.15`; record any changed
threshold in the experiment results because it changes the effective method.

