"""Per-letter scores of both_gt.py.   python score_gt.py OUT_DIR [UPSTREAM_RESULTS.json KEY]
umb = released rule, other = opposite side, mean = average of both reads. AUC at the surface per letter; 95 % interval by resampling letters."""
import glob, json, os, sys
import numpy as np
from scipy.stats import rankdata
OUT = sys.argv[1]
def auc(a, b):
    r = rankdata(np.concatenate([a, b]).astype(np.float64)); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
pt = np.load(os.path.join(OUT, "_points.npz")); y, let = pt["ink"], pt["letter"]; n = len(y); acc = np.zeros((2, n)); ws = np.zeros((2, n)); nf = 0
for f in sorted(glob.glob(OUT + "/*.npz")):
    if f.endswith("_points.npz"): continue
    z = np.load(f)
    if "idx" not in z.files: continue
    sm = z["sm"].astype(np.float64); i = z["idx"]; acc[:, i] += sm[:, 0] * sm[:, 1]; ws[:, i] += sm[:, 2] * sm[:, 1]; nf += 1
ok = (ws > 1e-6).all(0); pr = acc / np.maximum(ws, 1e-9); V = dict(umb=pr[0], other=pr[1], mean=pr.mean(0)); R = []
for l in np.unique(let):
    m = ok & (let == l)
    if (m & y).sum() < 50 or (m & ~y).sum() < 50: R.append([np.nan] * 3); continue
    R.append([auc(v[m & y], v[m & ~y]) for v in V.values()])
R = np.array(R); g = np.isfinite(R).all(1); rng = np.random.default_rng(0)
def ci(d): b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]; return f"{d.mean():+.4f} ({np.percentile(b, 2.5):+.4f} to {np.percentile(b, 97.5):+.4f})"
print(f"{OUT}: {nf} crops, {int(g.sum())}/{len(R)} letters, points with a value {ok.mean():.3f}")
print("mean of letters | " + " ".join(f"{k} {a:.4f}" for k, a in zip(V, R[g].mean(0))) + f" | pooled pixels umb {auc(V['umb'][ok & y], V['umb'][ok & ~y]):.4f} other {auc(V['other'][ok & y], V['other'][ok & ~y]):.4f} mean {auc(V['mean'][ok & y], V['mean'][ok & ~y]):.4f}")
print(f"umb - other {ci(R[g, 0] - R[g, 1])} | mean - umb {ci(R[g, 2] - R[g, 0])} | letters better from the umbilicus side {int((R[g, 0] > R[g, 1]).sum())}/{int(g.sum())}")
if len(sys.argv) > 3:
    u = json.load(open(sys.argv[2]))[sys.argv[3]]["per_letter"]; print("upstream per-letter entries:", len(u), "first:", str(u[0])[:200]); print("mine, first letters (umb):", R[:5, 0].round(4))
np.save(os.path.join(OUT, "_scores.npy"), R)
