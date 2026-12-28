"""Every labelled letter of the seven PHerc0846A sheets as a point set (the 28-tile benchmark of ToukoUrsin/ink3d uses 4 small tiles per sheet).

    PYTHONPATH=TOUKO_REPO python build_letters846.py TOUKO_REPO OUT_DIR CACHE

Labels and meshes: github.com/jeff-j-chen/HercUeNet (MIT), read with the helpers of ToukoUrsin/ink3d bench/clean/common.py (MIT), so the
mapping from label pixels to the scan and the orientation of the normals are exactly those of that benchmark.
A letter = one connected group of ink pixels (>= 200), groups closer than 12 px joined, groups under 800 px dropped.
Its window = bounding box + 64 px, widened to at least 320 px a side; points on the even pixels inside the papyrus mask where the label is 0 or >= 200.
Per sheet: OUT_DIR/PHerc0846A_<name>.npz with zyx, n (+n = the side facing the scroll axis, as in that benchmark), ink, grid_yx, and boxes (L, 4) = y0, y1, x0, x1.
"""
import sys
from pathlib import Path

import os
import numpy as np
from scipy import ndimage as ndi

TOUKO, OUT, CACHE = sys.argv[1:4]
sys.path.insert(0, str(Path(TOUKO) / "bench" / "clean"))
from common import HERC_RAW, SHEETS846, VOL846, bilinear, fetch, mesh846, orient_to_axis  # noqa: E402
from ink3d import tifxyz  # noqa: E402
from PIL import Image  # noqa: E402

# The six fiber_only label images of HercUeNet that are not in Touko's table: mesh folder in the archive, no mask in the repository, quarter turns
# (0 for the two abf2 renders, 2 for the four 20261029d ones; confirmed by render size and label footprint). EXTRA=1 adds them, ONLY=a,b restricts.
EXTRA846 = {n: (n, None, t) for n, t in (("fiber_only_abf2_20261029c_flatboi", 0), ("fiber_only_abf2_20261029c_flatboi_p28", 0), ("fiber_only_20261029d_flatboi_in_1", 2),
                                         ("fiber_only_20261029d_flatboi_in_2", 2), ("fiber_only_20261029d_flatboi_out_1", 2), ("fiber_only_20261029d_flatboi_out_2", 2))}
# The fourteenth labelled sheet: its mesh is not in the encrypted archive but in HercUeNet's tifxyz/quick_patches_from_D.zip
# (PHerc0846A/auto_grown_20260927134928530_abf); unpack that folder into CACHE/mesh846/tifxyz/ first.
EXTRA846["20260927134928"] = ("auto_grown_20260927134928530_abf", "20260927134928", 0)
if os.environ.get("EXTRA"): SHEETS846.update(EXTRA846)
Image.MAX_IMAGE_PIXELS = None; MARGIN, STRIDE, MIN = 64, 2, 320
Path(OUT).mkdir(parents=True, exist_ok=True)
ONLY = [v for v in os.environ.get("ONLY", "").split(",") if v]
for name in sorted(SHEETS846):
    if ONLY and name not in ONLY: continue
    mesh, rid, turns = SHEETS846[name]; xyz, valid, (H, W), to_grid = mesh846(name, CACHE)
    lab = np.asarray(Image.open(fetch(f"{HERC_RAW}/dilated_inklabels/0846a_inklabels/{name}.png", Path(CACHE) / "herc" / f"lab_{name}.png")).convert("L"))
    msk = np.asarray(Image.open(fetch(f"{HERC_RAW}/masks/{rid}.png", Path(CACHE) / "herc" / f"mask_{rid}.png")).convert("L")) if rid else np.full(lab.shape, 255, np.uint8)
    assert lab.shape == (H, W) == msk.shape
    ink = lab >= 200; sup = (msk > 0) & ((lab == 0) | ink)
    n, sign, agree = orient_to_axis(xyz, -tifxyz.normals_xyz(xyz), VOL846)
    cc, k = ndi.label(ndi.binary_dilation(ink, iterations=6)); boxes = []
    for i, sl in enumerate(ndi.find_objects(cc)):
        if (ink[sl] & (cc[sl] == i + 1)).sum() < 800: continue
        y0, y1, x0, x1 = max(sl[0].start - MARGIN, 0), min(sl[0].stop + MARGIN, H), max(sl[1].start - MARGIN, 0), min(sl[1].stop + MARGIN, W)
        gy, gx = max(0, MIN - (y1 - y0)), max(0, MIN - (x1 - x0))       # at least MIN px a side, so a 256 px tile fits
        boxes.append([max(0, y0 - gy // 2), min(H, y1 + (gy + 1) // 2), max(0, x0 - gx // 2), min(W, x1 + (gx + 1) // 2)])
    want = np.zeros((H, W), bool)
    for y0, y1, x0, x1 in boxes: want[y0:y1, x0:x1] = True
    want[1::2] = False; want[:, 1::2] = False                         # one common grid of even pixels
    ys, xs = np.nonzero(want & sup)
    P = bilinear(xyz, *to_grid(ys, xs))[..., ::-1]; N = bilinear(n, *to_grid(ys, xs))[..., ::-1]; N = N / np.linalg.norm(N, axis=-1, keepdims=True)
    ok = np.isfinite(P).all(-1) & np.isfinite(N).all(-1); ys, xs, P, N = ys[ok], xs[ok], P[ok], N[ok]
    np.savez_compressed(Path(OUT) / f"PHerc0846A_{name}.npz", zyx=P.astype(np.float32), n=N.astype(np.float32), ink=ink[ys, xs], grid_yx=np.stack([ys, xs], -1).astype(np.int32),
                        boxes=np.array(boxes, np.int32), agree=agree, sign=sign)
    crops = {tuple((q - np.array(f)) * 128) for q in np.unique(np.floor(P / 128).astype(int), axis=0) for f in np.ndindex(2, 2, 2)}
    print(name, "letters", len(boxes), "points", len(ys), "ink", round(float(ink[ys, xs].mean()), 3), "crops", len(crops), "normal agreement", round(agree, 3), flush=True)
