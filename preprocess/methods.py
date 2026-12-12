"""Registry of preprocessing methods scored by scripts/score.py.

Each method is `f(bgr_uint8) -> bgr_uint8` of the same size. Add new methods
(Zero-DCE++, Fu et al., top-hat, ...) here and they are scored the same way.
Parameters come from scripts/config.py so they stay in one place.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from config import CLAHE, GLARE  # noqa: E402

from .clahe import apply_clahe  # noqa: E402
from .common import find_horizon  # noqa: E402
from .glare import remove_glare  # noqa: E402


def baseline(img):
    return img


def clahe(img):
    return apply_clahe(img, clip=CLAHE["clip"], tiles=CLAHE["tiles"],
                       horizon=find_horizon(img))


def glare(img):
    h = find_horizon(img)
    roi = (img[..., 0] * 0).astype("uint8")
    roi[h:] = 1
    out, _ = remove_glare(img, roi=roi, tau_v=GLARE["tau_v"], tau_s=GLARE["tau_s"],
                          max_area_frac=GLARE["max_area_frac"])
    return out


def glare_then_clahe(img):
    return clahe(glare(img))


def clahe_then_glare(img):
    return glare(clahe(img))


def zerodce_pretrained(img):
    from .zerodce import PRETRAINED, apply_zerodce
    return apply_zerodce(img, horizon=find_horizon(img), weights=PRETRAINED)


def zerodce_finetuned(img):
    from .zerodce import FINETUNED, apply_zerodce
    return apply_zerodce(img, horizon=find_horizon(img), weights=FINETUNED)


def _zdce(path):
    def f(img):
        from .zerodce import ROOT, apply_zerodce
        return apply_zerodce(img, horizon=find_horizon(img), weights=ROOT / "data" / path)
    return f


def m2net(img):
    """M2-Net highlight removal, only where its highlight map > 0.5, water only."""
    from .m2net import apply_m2net
    h = find_horizon(img)
    roi = (img[..., 0] * 0).astype("uint8")
    roi[h:] = 1
    out, _ = apply_m2net(img, tau=0.5, roi=roi)
    return out


def m2net_then_zdce(img):
    """Deep learning, glare first then contrast (same order as glare_clahe)."""
    return _zdce("zerodce_surfline_e045.pth")(m2net(img))


def zdce_then_m2net(img):
    """Deep learning, contrast first then glare (same order as clahe_glare)."""
    return m2net(_zdce("zerodce_surfline_e045.pth")(img))


def tophat(img):
    from .revised import apply_tophat
    return apply_tophat(img, find_horizon(img))


def denoise_clahe(img):
    from .revised import apply_denoise_clahe
    return apply_denoise_clahe(img, find_horizon(img))


def compress(img):
    from .revised import apply_compress
    return apply_compress(img, find_horizon(img), tau_v=GLARE["tau_v"], tau_s=GLARE["tau_s"])


def compress_then_tophat(img):
    return tophat(compress(img))


def compress_then_dnclahe(img):
    return denoise_clahe(compress(img))


METHODS = {
    "m2net_zdce": m2net_then_zdce,
    "zdce_m2net": zdce_then_m2net,
    "m2net": m2net,
    "zerodce_ft_e060": _zdce("zerodce_surfline_e060.pth"),
    "zerodce_ft_e045": _zdce("zerodce_surfline_e045.pth"),
    "zerodce_pre": zerodce_pretrained,
    "zerodce_ft": zerodce_finetuned,
    "baseline": baseline,
    "clahe": clahe,
    "glare": glare,
    "glare_clahe": glare_then_clahe,  # preferred order from the update deck
    "clahe_glare": clahe_then_glare,
    "tophat": tophat,
    "dn_clahe": denoise_clahe,
    "compress": compress,
    "compress_tophat": compress_then_tophat,
    "compress_dnclahe": compress_then_dnclahe,
}
