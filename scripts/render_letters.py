"""Surface stacks (DEPTH layers along the mesh normal, default 21, 1 px = 1 voxel) around every window of label ink on the PHerc0846A sheets,
for the reader-on-the-mesh tests.

    PYTHONPATH=TOUKO_REPO python render_letters.py TOUKO_REPO POINTS_DIR CROP_CACHE CACHE OUT_DIR

Reads the CT only from the cached 256^3 crops (fetch_cells.py or fetch_crops.py). Layer k = surface + (k - DEPTH // 2) * n with +n = the side that faces the scroll axis (the side usually
taken as the written one), so layer 0 is on the outer side: the usual order. Reverse the layers to read from the other face. One .npz per letter: vol (21, h, w) uint8, ink (h, w) bool, sup (h, w) bool (label 0 or >= 200, inside the mask and the mesh),
box (y0, y1, x0, x1) in label pixels, missing = share of samples that fell outside the cached crops.
"""
import os, sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

TOUKO, PD, CROPS, CACHE, OUT = sys.argv[1:6]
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
Image.MAX_IMAGE_PIXELS = None; DEPTH, MIN = int(os.environ.get("DEPTH", 21)), 320; ONLY = [v for v in os.environ.get("ONLY", "").split(",") if v]      # DEPTH=33 ONLY=sheet,sheet for the shift test
os.makedirs(OUT, exist_ok=True)
have = {tuple(int(v) for v in f[:-4].split("_")) for f in os.listdir(CROPS) if f.endswith(".npy") and "tmp" not in f}


def block(lo, hi):
    """CT of the cells [lo, hi) (in units of 128 voxels) from the cached crops; cells that are not cached stay 0 and are counted."""
    out = np.zeros(tuple((hi - lo) * 128), np.uint8); miss = 0; used = {}
    for q in np.ndindex(*(hi - lo)):
        q = np.array(q) + lo; src = next((s for f in np.ndindex(2, 2, 2) if (s := tuple(int(v) for v in (q - f) * 128)) in have), None)
        if src is None: miss += 1; continue
        if src not in used:
            if len(used) > 24: used.pop(next(iter(used)))
            used[src] = np.load(os.path.join(CROPS, "_".join(map(str, src)) + ".npy"), mmap_mode="r")
        o = q * 128 - np.array(src); d = (q - lo) * 128
        out[d[0]:d[0] + 128, d[1]:d[1] + 128, d[2]:d[2] + 128] = used[src][o[0]:o[0] + 128, o[1]:o[1] + 128, o[2]:o[2] + 128]
    return out, miss


for name in sorted(SHEETS846):
    if (ONLY and name not in ONLY) or not os.path.exists(os.path.join(PD, f"PHerc0846A_{name}.npz")): continue      # only the sheets that have points in POINTS_DIR
    mesh, rid, turns = SHEETS846[name]; xyz, valid, (H, W), to_grid = mesh846(name, CACHE)
    lab = np.asarray(Image.open(fetch(f"{HERC_RAW}/dilated_inklabels/0846a_inklabels/{name}.png", Path(CACHE) / "herc" / f"lab_{name}.png")).convert("L"))
    msk = np.asarray(Image.open(fetch(f"{HERC_RAW}/masks/{rid}.png", Path(CACHE) / "herc" / f"mask_{rid}.png")).convert("L")) if rid else np.full(lab.shape, 255, np.uint8)
    n, sign, agree = orient_to_axis(xyz, -tifxyz.normals_xyz(xyz), VOL846)
    boxes = np.load(os.path.join(PD, f"PHerc0846A_{name}.npz"))["boxes"]
    for li, (y0, y1, x0, x1) in enumerate(boxes):
        fn = os.path.join(OUT, f"{name}_{li:02d}.npz")
        if os.path.exists(fn): continue
        gy, gx = max(0, MIN - (y1 - y0)), max(0, MIN - (x1 - x0)); y0, y1 = max(0, y0 - gy // 2), min(H, y1 + (gy + 1) // 2); x0, x1 = max(0, x0 - gx // 2), min(W, x1 + (gx + 1) // 2)
        ys, xs = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
        P = bilinear(xyz, *to_grid(ys.ravel(), xs.ravel()))[..., ::-1]; N = bilinear(n, *to_grid(ys.ravel(), xs.ravel()))[..., ::-1]
        ok = np.isfinite(P).all(-1) & np.isfinite(N).all(-1); N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
        if ok.mean() < 0.5: print(name, li, "mostly off the mesh, skipped"); continue
        lo = np.floor((P[ok].min(0) - DEPTH // 2 - 2) / 128).astype(int); hi = np.floor((P[ok].max(0) + DEPTH // 2 + 2) / 128).astype(int) + 1
        ct, miss = block(lo, hi); vol = np.zeros((DEPTH, len(P)), np.uint8)
        for k in range(DEPTH):
            q = P[ok] + (k - DEPTH // 2) * N[ok] - lo * 128
            vol[k, ok] = np.clip(np.rint(ndi.map_coordinates(ct, q.T, order=1, mode="constant", cval=0)), 0, 255)
        ink = lab[y0:y1, x0:x1] >= 200; sup = (msk[y0:y1, x0:x1] > 0) & ((lab[y0:y1, x0:x1] == 0) | ink) & ok.reshape(ys.shape)
        np.savez_compressed(fn, vol=vol.reshape(DEPTH, *ys.shape), ink=ink, sup=sup, box=np.array([y0, y1, x0, x1]), missing=miss / np.prod(hi - lo))
    print(name, "letters", len(boxes), "normal agreement", round(agree, 3), flush=True)
