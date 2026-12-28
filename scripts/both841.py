"""Both-sides lift on the public PHerc0841 surface benchmark (villa PR #2877, points from upstream's surface_benchmark_0841.py).

    python both841.py UPSTREAM CACHE CROP_DIR OUT_DIR READER.pth

The check: on a scroll that the released method already reads well, does averaging the reads of both sides of the sheet cost anything?
One .npz per crop in OUT_DIR (resumable): per segment idx_<i>, sm_<i> (2, 3, 9, n) = prediction, window, validity at offsets -4..+4;
index 0 = the side the umbilicus picks (the released method), 1 = the other side. Then prints the scores.
"""
import contextlib, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import zarr

UP, CACHE, CROPS, OUT, READER = sys.argv[1:6]
sys.path.insert(0, UP); sys.path.insert(0, os.path.join(UP, "benchmark")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink3d_lift as L, lift_compat, surface_benchmark_0841 as SB  # noqa: E401,E402

lift_compat.patch(L)
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"); p = 256
KW = {"flip_w": True, "mirror": False, "rot180": True, "step": 4, "tile": 256, "anch": 0.03, "weigh": True, "smax": 96, "cg": 30, "fmad": True}
for d_ in (CACHE, CROPS, OUT): os.makedirs(d_, exist_ok=True)
B = SB.points(CACHE); FR = list(SB.FR)
np.savez(os.path.join(OUT, "_points.npz"), **{f"{k}_{i}": v for i, ((seg, P, n, y), (fy, fx)) in enumerate(zip(B, FR)) for k, v in (("zyx", P), ("n", n), ("ink", y), ("fy", fy), ("fx", fx))})
cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(os.path.join(UP, "umbilicus", "umb_PHerc0841.json")))["control_points"]))
job = [{tuple(int(t) for t in (q - np.array(f)) * 128) for q in np.unique(np.floor(P / 128).astype(int), axis=0) for f in np.ndindex(2, 2, 2)} for _, P, _, _ in B]
allc = sorted(s for s in set().union(*job) if min(s) >= 0); print(len(allc), "crops", flush=True)
vol = zarr.open_array(f"{SB.S3}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0", mode="r", storage_options={"anon": True}); sh = vol.shape


def fetch(st):
    fn = os.path.join(CROPS, "_".join(map(str, st)) + ".npy")
    if os.path.exists(fn): return
    sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8)
    c[tuple(slice(s.start - v, s.stop - v) for s, v in zip(sl, st))] = vol[tuple(sl)]; np.save(fn + ".tmp.npy", c); os.replace(fn + ".tmp.npy", fn)


t0 = time.time(); list(ThreadPoolExecutor(8).map(fetch, allc)); print(f"crops cached, {time.time() - t0:.0f} s", flush=True)
g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * 0.1875)) ** 2); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)
OT = torch.arange(-4, 5, device=dev).float(); PN = [tuple(torch.as_tensor(v.copy(), dtype=torch.float32, device=dev) for v in (P, n)) for _, P, n, _ in B]
with contextlib.redirect_stdout(io.StringIO()): lift = L.Lift(READER, device=dev, amp=False, m7="", **KW)
t0 = time.time()
with torch.inference_mode():
    for k, s in enumerate(allc):
        fn = os.path.join(OUT, "_".join(map(str, s)) + ".npz")
        if os.path.exists(fn): continue
        c = np.load(os.path.join(CROPS, "_".join(map(str, s)) + ".npy"))
        if (c > 0).mean() < 0.05:
            np.savez(fn, skipped=1); continue
        z = s[0] + p / 2; d = np.array([0, s[1] + p / 2 - np.interp(z, cp[:, 0], cp[:, 2]), s[2] + p / 2 - np.interp(z, cp[:, 0], cp[:, 1])]); d = d / np.linalg.norm(d)
        st = torch.tensor(s, device=dev).float(); vs = []; w0 = None
        for sign in (1, -1):
            v, e = lift.one(c, d, want=True) if sign > 0 else lift.one(c, -w0, want=True)
            if sign > 0: w0 = e["w"].cpu().numpy()
            vs.append(torch.stack([v, win, lift.valid])); del v, e
        out = dict(w=w0, d=d, start=np.array(s))
        for i, (P, N) in enumerate(PN):
            if s not in job[i]: continue
            idx = (((P - st) >= 0) & ((P - st) <= p - 1)).all(-1).nonzero()[:, 0]
            if not len(idx): continue
            rel = P[idx][None] + OT[:, None, None] * N[idx][None] - st; q = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]; ins = ((rel >= 0) & (rel <= p - 1)).all(-1).float()
            a = F.grid_sample(torch.stack(vs), q.expand(2, -1, -1, -1, -1), mode="bilinear", align_corners=False)[:, :, 0]; a[:, 1] = a[:, 1] * ins
            out[f"idx_{i}"] = idx.cpu().numpy(); out[f"sm_{i}"] = a.cpu().numpy().astype(np.float16); out[f"nbar_{i}"] = N[idx].mean(0).cpu().numpy()
        np.savez(fn, **out); del vs
        if dev == "mps": torch.mps.empty_cache()
        if (k + 1) % 20 == 0: print(f"{k + 1}/{len(allc)} crops, {time.time() - t0:.0f} s", flush=True)
print("ALL DONE", flush=True)
