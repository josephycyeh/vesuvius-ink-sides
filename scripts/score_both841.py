"""Scores of the both-sides lift on the PHerc0841 surface benchmark (both841.py).   python score_both841.py OUT_DIR [PICTURE.png]

umb = released rule, other = opposite side, mean / max = average / larger of the two reads. AUC at the surface (offset 0), per segment, and their mean
(the benchmark's number), plus the same per tile.
"""
import glob, os, sys

import numpy as np
from scipy.stats import rankdata

OUT = sys.argv[1]; T = 104
TILES = [[[312, 624], [416, 624], [520, 520]], [[520, 312], [156, 416]], [[208, 468]]]


def auc(a, b):
    r = rankdata(np.concatenate([a, b]).astype(np.float64)); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


pts = np.load(os.path.join(OUT, "_points.npz")); files = [f for f in sorted(glob.glob(OUT + "/*.npz")) if not f.endswith("_points.npz")]; segs = []; tiles = []; pics = []
for i in range(3):
    y = pts[f"ink_{i}"]; n = len(y); acc = np.zeros((2, n)); ws = np.zeros((2, n)); agree = []
    for f in files:
        z = np.load(f)
        if f"idx_{i}" not in z.files: continue
        sm = z[f"sm_{i}"].astype(np.float64)[:, :, 4]; idx = z[f"idx_{i}"]; acc[:, idx] += sm[:, 0] * sm[:, 1]; ws[:, idx] += sm[:, 2] * sm[:, 1]; agree.append(float(z["w"] @ z[f"nbar_{i}"]))
    ok = (ws > 1e-6).all(0); pr = acc / np.maximum(ws, 1e-9); V = dict(umb=pr[0], other=pr[1], mean=pr.mean(0), max=pr.max(0))
    segs.append([auc(v[ok & y], v[ok & ~y]) for v in V.values()])
    print(f"segment {i}: {int(ok.sum())}/{n} points | " + " ".join(f"{k} {a:.4f}" for k, a in zip(V, segs[-1])) + f" | sign of (sheet normal used . label normal): {np.mean(np.array(agree) > 0):.2f} positive")
    fy, fx = pts[f"fy_{i}"], pts[f"fx_{i}"]; H = round(float(np.median(np.diff(np.unique(fy))) ** -1)); W = round(float(np.median(np.diff(np.unique(fx))) ** -1)); iy = np.rint(fy * H - .5).astype(int); ix = np.rint(fx * W - .5).astype(int)
    for ty, tx in TILES[i]:
        m = ok & (iy >= ty) & (iy < ty + T) & (ix >= tx) & (ix < tx + T)
        if (m & y).sum() < 50 or (m & ~y).sum() < 50: continue
        tiles.append([auc(v[m & y], v[m & ~y]) for v in V.values()]); print(f"   tile {ty},{tx}: {int(m.sum())} points | " + " ".join(f"{k} {a:.3f}" for k, a in zip(V, tiles[-1])))
        im = np.full((4, T, T), np.nan); im[0, iy[m] - ty, ix[m] - tx] = y[m]
        for j, k in enumerate(("umb", "other", "mean")): im[j + 1, iy[m] - ty, ix[m] - tx] = V[k][m]
        pics.append(im)
S = np.array(segs); print("MEAN OF SEGMENTS | " + " ".join(f"{k} {a:.4f}" for k, a in zip(("umb", "other", "mean", "max"), S.mean(0))))
if tiles: print("mean of tiles    | " + " ".join(f"{k} {a:.4f}" for k, a in zip(("umb", "other", "mean", "max"), np.array(tiles).mean(0))))
if len(sys.argv) > 2 and pics:
    from PIL import Image
    rows = []
    for im in pics:
        cells = []
        for j, a in enumerate(im):
            v = a.copy(); f = np.isfinite(v)
            if j and f.any(): lo, hi = np.percentile(v[f], [2, 99.5]); v = (v - lo) / max(hi - lo, 1e-6)
            v = np.where(f, np.clip(v, 0, 1), 0.25); cells.append(np.kron(v, np.ones((3, 3))))
        rows.append(np.concatenate([np.pad(c, 4, constant_values=1) for c in cells], 1))
    Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).save(sys.argv[2]); print("picture: label | umbilicus side | other side | mean of both ->", sys.argv[2])
