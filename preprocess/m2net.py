"""M2-Net specular-highlight detection + removal (Zhu et al., 2022), glare only.

Official code: github.com/kjzju/specular-removal (non-commercial use only),
cloned to third_party/specular-removal. Pretrained weights ("Nature" model,
trained on SHIQ-style natural scenes) are in data/m2net/savedmodel/.

The network works on a fixed 448x448 square. To keep a phone photo at full
resolution, we run the network on a downscaled copy to get (a) a highlight map
HF in [0, 1] and (b) a highlight-free image, then paste the highlight-free
pixels back ONLY where HF > `tau`, so everything outside the predicted glare
is untouched. It is a learned alternative to HSV mask + Telea.
"""
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party" / "specular-removal"
WEIGHTS = ROOT / "data" / "m2net" / "savedmodel" / "Nature.mdl"
SIZE = 448

_NET = {}


def _load(weights=WEIGHTS, device="cuda"):
    key = (str(weights), device)
    if key in _NET:
        return _NET[key]
    sys.path.insert(0, str(REPO))
    try:
        import network  # official M2-Net code
    finally:
        sys.path.remove(str(REPO))
    # The backbone asks for ImageNet weights from the internet; the M2-Net
    # checkpoint overwrites them anyway, so build it without downloading.
    network.resnet34 = lambda **kw: torchvision.models.resnet34(weights=None)
    opt = Namespace(in_channels=6, out_channels=3, latent_channels=48,
                    pad_type="zero", activation="lrelu", norm="in",
                    init_type="xavier", init_gain=0.02, n_class=3)
    net = network.GateGenerator(opt)
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(sd["model"])
    _NET[key] = net.to(device).eval()
    return _NET[key]


@torch.no_grad()
def highlight_map(img, weights=WEIGHTS, device="cuda"):
    """Return (HF, clean) at the image's size: HF float [0,1] (h, w); clean BGR uint8."""
    net = _load(weights, device)
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).float().div(255).permute(2, 0, 1).unsqueeze(0).to(device)
    xs = F.interpolate(x, size=[SIZE, SIZE], mode="bicubic", align_corners=True).clamp(0, 1)
    _, second, hf = net(xs)
    clean = xs * (1 - hf) + second * hf
    clean = F.interpolate(clean, size=[h, w], mode="bicubic", align_corners=True)
    hf = F.interpolate(hf, size=[h, w], mode="bicubic", align_corners=True)
    clean = (clean.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    hf = hf.clamp(0, 1)[0, 0].cpu().numpy()
    return hf, cv2.cvtColor(clean, cv2.COLOR_RGB2BGR)


def apply_m2net(img, tau=0.3, roi=None, weights=WEIGHTS):
    """Glare removal: replace pixels where the predicted highlight map > tau.

    `roi` (uint8 0/1, e.g. the water below the horizon) restricts the change.
    Returns (out, mask).
    """
    hf, clean = highlight_map(img, weights)
    mask = (hf > tau)
    if roi is not None:
        mask &= roi.astype(bool)
    out = img.copy()
    out[mask] = clean[mask]
    return out, mask.astype(np.uint8)
