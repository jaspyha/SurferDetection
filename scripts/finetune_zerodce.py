"""Fine-tune Zero-DCE++ on Surfline TRAIN frames (water region only).

    python scripts/finetune_zerodce.py                 # defaults
    python scripts/finetune_zerodce.py --exposure 0.5 --name e05

No reference images are used: the losses are the original unsupervised ones
(spatial consistency, exposure, colour constancy, curve smoothness) from the
official repo's Myloss.py. Only the train split is used, never valid or test.
`--exposure` is the target mean brightness E (0.6 in the paper); lower values
brighten less, which suits already-mid-tone water.
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "Zero-DCE_extension" / "Zero-DCE++"))

from preprocess.common import find_horizon, load_bgr  # noqa: E402
from preprocess.zerodce import PRETRAINED, EnhanceNet  # noqa: E402
import Myloss  # noqa: E402  (official losses)


class WaterCrops(torch.utils.data.Dataset):
    """Random square crops from the area below the estimated horizon."""

    def __init__(self, files, size):
        self.size = size
        self.items = []
        for f in files:
            img = load_bgr(f)
            hz = find_horizon(img)
            water = img[hz:]
            if water.shape[0] >= 64:
                self.items.append(water)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        w = self.items[i]
        h, ww = w.shape[:2]
        s = min(self.size, h, ww)
        y, x = random.randint(0, h - s), random.randint(0, ww - s)
        c = w[y:y + s, x:x + s]
        if s != self.size:
            c = cv2.resize(c, (self.size, self.size))
        if random.random() < 0.5:
            c = c[:, ::-1]
        rgb = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).float().div(255).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "surfline" / "train" / "images"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--exposure", type=float, default=0.6)
    ap.add_argument("--out", default=str(ROOT / "data" / "zerodce_surfline.pth"))
    args = ap.parse_args()

    random.seed(0); torch.manual_seed(0)
    files = sorted(Path(args.data).glob("*"))
    ds = WaterCrops(files, args.size)
    print(f"{len(ds)} train frames with water")
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                     num_workers=2, drop_last=True)

    net = EnhanceNet(1).cuda()
    net.load_state_dict(torch.load(PRETRAINED, weights_only=True))
    net.train()
    L_color, L_spa, L_exp, L_TV = Myloss.L_color(), Myloss.L_spa(), Myloss.L_exp(16), Myloss.L_TV()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(args.epochs):
        tot = 0.0
        for x in dl:
            x = x.cuda()
            y, a = net(x)
            loss = (1600 * L_TV(a) + torch.mean(L_spa(y, x))
                    + 5 * torch.mean(L_color(y)) + 10 * torch.mean(L_exp(y, args.exposure)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            opt.step()
            tot += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs}  loss {tot / len(dl):.4f}", flush=True)

    torch.save(net.state_dict(), args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
