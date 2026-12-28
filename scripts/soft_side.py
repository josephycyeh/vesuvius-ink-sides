"""Label-free soft choice of the side: weight each side's read of a crop by (contrast of that read)^k.  k = 0 is the plain mean of both sides.
    python soft_side.py 841 OUT_DIR        |      python soft_side.py 846 POINTS_DIR BOTH_DIR
contrast = standard deviation (or 99th percentile minus median) of the side's prediction over the crop's points at the surface.
"""
import glob, os, sys
import numpy as np
from scipy.stats import rankdata

KS = (0, 1, 2, 4, 8, 32)
def auc(a, b):
    r = rankdata(np.concatenate([a, b]).astype(np.float64)); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def contrast(sm, kind):                                   # sm (2, 3, n) at the surface
    out = []
    for s in range(2):
        ok = (sm[s, 2] > 0.5) & (sm[s, 1] > 0); v = sm[s, 0][ok] / sm[s, 2][ok]
        out.append(1e-6 if ok.sum() < 20 else (v.std() if kind == "std" else np.percentile(v, 99) - np.median(v)) + 1e-6)
    return np.array(out)
def blend(n, items, kind):                                 # items: (idx, sm (2,3,n_i)); returns dict name -> prediction (n,), ok
    acc = {("umb", 0): np.zeros(n)}; ws = {("umb", 0): np.zeros(n)}; pick = []
    for k in KS: acc[(kind, k)] = np.zeros(n); ws[(kind, k)] = np.zeros(n)
    for idx, sm in items:
        acc[("umb", 0)][idx] += sm[0, 0] * sm[0, 1]; ws[("umb", 0)][idx] += sm[0, 2] * sm[0, 1]; c = contrast(sm, kind); pick.append(c[0] >= c[1])
        for k in KS:
            a = (c / c.max()) ** k
            for s in range(2): acc[(kind, k)][idx] += a[s] * sm[s, 0] * sm[s, 1]; ws[(kind, k)][idx] += a[s] * sm[s, 2] * sm[s, 1]
    ok = np.all([w > 1e-6 for w in ws.values()], 0); return {k: acc[k] / np.maximum(ws[k], 1e-9) for k in acc}, ok, float(np.mean(pick))
for kind in ("std", "p99"):
    if sys.argv[1] == "841":
        OUT = sys.argv[2]; pts = np.load(os.path.join(OUT, "_points.npz")); files = [f for f in sorted(glob.glob(OUT + "/*.npz")) if not f.endswith("_points.npz")]; rows = []; picks = []
        for i in range(3):
            y = pts[f"ink_{i}"]; items = []
            for f in files:
                z = np.load(f)
                if f"idx_{i}" in z.files: items.append((z[f"idx_{i}"], z[f"sm_{i}"].astype(np.float64)[:, :, 4]))
            V, ok, pk = blend(len(y), items, kind); rows.append([auc(v[ok & y], v[ok & ~y]) for v in V.values()]); picks.append(pk)
        print(f"PHerc0841 [{kind}] crops where the umbilicus side has the higher contrast: {np.mean(picks):.2f} | mean of 3 segments: " + " ".join(f"{k[0]}^{k[1]} {a:.4f}" for k, a in zip(V, np.mean(rows, 0))))
    else:
        PD, BD = sys.argv[2:4]; rows = []; picks = []; per = {}
        for f in sorted(glob.glob(PD + "/PHerc0846A_*.npz")):
            sh = os.path.basename(f)[11:-4]; b = np.load(f); g, y, boxes = b["grid_yx"], b["ink"], b["boxes"]; items = []
            for c in sorted(glob.glob(BD + "/*.npz")):
                z = np.load(c)
                if "idx_" + sh in z.files: items.append((z["idx_" + sh], z["sm_" + sh].astype(np.float64)[:, :, 1]))
            V, ok, pk = blend(len(y), items, kind); picks.append(pk); r = []
            for (y0, y1, x0, x1) in boxes:
                m = ok & (g[:, 0] >= y0) & (g[:, 0] < y1) & (g[:, 1] >= x0) & (g[:, 1] < x1)
                if (m & y).sum() >= 50 and (m & ~y).sum() >= 50: r.append([auc(v[m & y], v[m & ~y]) for v in V.values()])
            rows += r; per[sh[-6:]] = np.mean(r, 0).round(3)
        print(f"PHerc0846A [{kind}] {len(rows)} letters | crops where the umbilicus side has the higher contrast, per sheet: {np.round(picks, 2)} | " + " ".join(f"{k[0]}^{k[1]} {a:.4f}" for k, a in zip(V, np.mean(rows, 0))))
        for k, v in per.items(): print("   ", k, v)
