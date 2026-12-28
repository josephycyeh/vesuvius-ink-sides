"""Bootstrap over groups of overlapping windows instead of single windows (a stricter interval than the one in summarize_mesh.py).
    python grouped_bootstrap.py MESH_READER_14_SHEETS.json OUT.json RENDER_DIR [RENDER_DIR ...]
Windows of a sheet whose boxes (the `box` of each render .npz, label pixels) overlap are joined into one group (connected components);
groups are resampled with replacement, 10,000 times, seed 0. Statistic: mean over windows of reversed minus usual order."""
import glob, json, os, sys
import numpy as np
res = json.load(open(sys.argv[1])); W = res["windows"]; box = {}
for d in sys.argv[3:]:
    for f in glob.glob(d + "/*.npz"):
        k = os.path.basename(f)[:-4]
        if k in W: box[k] = np.load(f)["box"]
assert set(box) == set(W), (len(box), len(W)); rng = np.random.default_rng(0); out = []
for sh in sorted({k.rsplit("_", 1)[0] for k in W}):
    ks = sorted(k for k in W if k.rsplit("_", 1)[0] == sh); n = len(ks); g = list(range(n))
    def root(i):
        while g[i] != i: g[i] = g[g[i]]; i = g[i]
        return i
    for i in range(n):
        for j in range(i):
            a, b = box[ks[i]], box[ks[j]]
            if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]: g[root(i)] = root(j)
    lab = np.array([root(i) for i in range(n)]); d = np.array([W[k][1] - W[k][0] for k in ks]); G = [d[lab == u] for u in np.unique(lab)]
    bs = []
    for _ in range(10000):
        pick = rng.integers(0, len(G), len(G)); bs.append(np.concatenate([G[i] for i in pick]).mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); out.append(dict(sheet=sh, windows=n, groups=len(G), diff=round(float(d.mean()), 4), ci95_grouped=[round(float(lo), 4), round(float(hi), 4)]))
    print(f"{sh[-36:]:>36} windows {n:3d} groups {len(G):3d} diff {d.mean():+.3f} grouped interval [{lo:+.3f}, {hi:+.3f}]")
json.dump(dict(note="reversed minus usual order, argus-v3 on the mesh; percentile bootstrap over groups of overlapping windows", sheets=out), open(sys.argv[2], "w"), indent=1)
