"""Zero-DCE++ low-light enhancement (Li et al., TPAMI 2021), water region only.

Network architecture copied from the official implementation
(github.com/Li-Chongyi/Zero-DCE_extension, academic/non-commercial licence).
It predicts a per-pixel curve parameter map A and applies the quadratic curve
x <- x + A x (1 - x) eight times. No reference images are needed to train it.

Weights: third_party/Zero-DCE_extension/Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth
(pretrained, official) or data/zerodce_surfline.pth (our fine-tune).
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = (ROOT / "third_party" / "Zero-DCE_extension" / "Zero-DCE++"
              / "snapshots_Zero_DCE++" / "Epoch99.pth")
FINETUNED = ROOT / "data" / "zerodce_surfline.pth"


class CSDN_Tem(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depth_conv = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch)
        self.point_conv = nn.Conv2d(in_ch, out_ch, 1, 1, 0)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class EnhanceNet(nn.Module):
    def __init__(self, scale_factor=1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor
        n = 32
        self.e_conv1 = CSDN_Tem(3, n)
        self.e_conv2 = CSDN_Tem(n, n)
        self.e_conv3 = CSDN_Tem(n, n)
        self.e_conv4 = CSDN_Tem(n, n)
        self.e_conv5 = CSDN_Tem(n * 2, n)
        self.e_conv6 = CSDN_Tem(n * 2, n)
        self.e_conv7 = CSDN_Tem(n * 2, 3)

    @staticmethod
    def enhance(x, a):
        for _ in range(8):
            x = x + a * (x * x - x)
        return x

    def forward(self, x):
        xd = x if self.scale_factor == 1 else F.interpolate(
            x, scale_factor=1 / self.scale_factor, mode="bilinear")
        x1 = self.relu(self.e_conv1(xd))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        a = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        if self.scale_factor != 1:
            a = F.interpolate(a, size=x.shape[2:], mode="bilinear", align_corners=True)
        return self.enhance(x, a), a


_NETS = {}


def load_net(weights, scale_factor=1, device="cuda"):
    key = (str(weights), scale_factor, device)
    if key not in _NETS:
        net = EnhanceNet(scale_factor).to(device)
        net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        _NETS[key] = net.eval()
    return _NETS[key]


@torch.no_grad()
def enhance_bgr(img, weights=PRETRAINED, scale_factor=None, device="cuda"):
    """Run Zero-DCE++ on a whole BGR uint8 image.

    scale_factor=None picks one so the curve map is estimated from a copy of
    about 640 px on the long side (1 for Surfline frames, ~9 for 5712 px
    phone photos), as in the official test script; the curve is then applied
    at full resolution.
    """
    h, w = img.shape[:2]
    if scale_factor is None:
        scale_factor = max(1, round(max(h, w) / 640))
    net = load_net(weights, scale_factor, device)
    ph, pw = (-h) % scale_factor, (-w) % scale_factor
    src = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT) if (ph or pw) else img
    rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).float().div(255).permute(2, 0, 1).unsqueeze(0).to(device)
    y, _ = net(x)
    y = (y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(y, cv2.COLOR_RGB2BGR)[:h, :w]


def apply_zerodce(img, horizon=None, weights=PRETRAINED, scale_factor=None,
                  feather_frac=0.01):
    """Zero-DCE++ below the horizon; the sky is left unchanged (same blend as CLAHE)."""
    if horizon is None:
        return enhance_bgr(img, weights, scale_factor)
    h = img.shape[0]
    feather = max(2, int(feather_frac * h))
    top = max(0, horizon - feather)
    enhanced = enhance_bgr(img[top:], weights, scale_factor)
    w = np.ones((h - top, 1, 1), np.float32)
    w[:horizon - top, 0, 0] = np.linspace(0, 1, horizon - top, endpoint=False)
    out = img.copy()
    out[top:] = (w * enhanced + (1 - w) * img[top:]).round().astype(np.uint8)
    return out
