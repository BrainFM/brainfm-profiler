"""Axial crops of one IXI PD scan before and after skull stripping, for panel 3 of fig_teaser_review.

python make_ixi_crops.py <IXI164-Guys-0844-PD.nii.gz> <brain mask .nii.gz> [slice=70]
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

raw = nib.as_closest_canonical(nib.load(sys.argv[1]))
mask = nib.as_closest_canonical(nib.load(sys.argv[2]))
z = int(sys.argv[3]) if len(sys.argv) > 3 else 70
out = Path(__file__).parent

d = raw.get_fdata()
m = mask.get_fdata() > 0
lo, hi = np.percentile(d[d > 0], [0.5, 99.5])


def norm(s):
    return np.rot90(np.clip((s - lo) / (hi - lo), 0, 1))


before, after = norm(d[:, :, z]), norm((d * m)[:, :, z])
ys, xs = np.where(before > 0.08)
cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
h = (ys.max() - ys.min()) * 1.06
w = h * 210 / 220
box = tuple(int(round(v)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

for arr, name in [(before, "ixi_before.png"), (after, "ixi_after.png")]:
    im = Image.fromarray((arr * 255).astype(np.uint8)).crop(box)
    im = im.resize((im.width * 4, im.height * 4), Image.LANCZOS)
    im.save(out / name, dpi=(1200, 1200))
