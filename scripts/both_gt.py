"""Both-sides lift on letters of another scroll (points from prep_gt.py).
    python both_gt.py UPSTREAM POINTS_DIR SCROLL VOLUME_URL UMB.json CROP_DIR OUT_DIR READER.pth
One .npz per crop (resumable): idx into the concatenated points of all letters, sm (2, 3, n) = prediction, window, validity at the surface;
index 0 = the side the umbilicus picks (released method), 1 = the other side."""
import contextlib, glob, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, zarr
import torch.nn.functional as F
UP, PD, S, VOL, UMB, CROPS, OUT, READER = sys.argv[1:9]
sys.path.insert(0, UP); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink3d_lift as L, lift_compat  # noqa: E401,E402
lift_compat.patch(L)
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"); p = 256
KW = {"flip_w": True, "mirror": False, "rot180": True, "step": 4, "tile": 256, "anch": 0.03, "weigh": True, "smax": 96, "cg": 30, "fmad": True}
for d_ in (CROPS, OUT): os.makedirs(d_, exist_ok=True)
files = sorted(glob.glob(f"{PD}/{S}_*.npz")); Z = [np.load(f) for f in files]; P = np.concatenate([z["zyx"] for z in Z]).astype(np.float32)
np.savez(os.path.join(OUT, "_points.npz"), ink=np.concatenate([z["ink"] for z in Z]), letter=np.concatenate([np.full(len(z["ink"]), i) for i, z in enumerate(Z)]), files=np.array([os.path.basename(f) for f in files]))
cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(UMB))["control_points"]))
allc = sorted(s for s in {tuple(int(t) for t in (q - np.array(f)) * 128) for q in np.unique(np.floor(P / 128).astype(int), axis=0) for f in np.ndindex(2, 2, 2)} if min(s) >= 0)
print(S, len(Z), "letters", len(P), "points", len(allc), "crops", flush=True)
vol = zarr.open_array(VOL, mode="r", storage_options={"anon": True}); sh = vol.shape
def fetch(st):
    fn = os.path.join(CROPS, "_".join(map(str, st)) + ".npy")
    if os.path.exists(fn): return
    sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8)
    c[tuple(slice(s.start - v, s.stop - v) for s, v in zip(sl, st))] = vol[tuple(sl)]; np.save(fn + ".tmp.npy", c); os.replace(fn + ".tmp.npy", fn)
t0 = time.time(); list(ThreadPoolExecutor(8).map(fetch, allc)); print(f"crops cached, {time.time() - t0:.0f} s", flush=True)
g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * 0.1875)) ** 2); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3); Pt = torch.as_tensor(P, device=dev)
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
        st = torch.tensor(s, device=dev).float(); rel = Pt - st; idx = ((rel >= 0) & (rel <= p - 1)).all(-1).nonzero()[:, 0]; q = ((rel[idx] + 0.5) / (p / 2) - 1).flip(-1)[None, None, None]; sm = []; w0 = None
        for sign in (1, -1):
            v, e = lift.one(c, d, want=True) if sign > 0 else lift.one(c, -w0, want=True)
            if sign > 0: w0 = e["w"].cpu().numpy()
            sm.append(F.grid_sample(torch.stack([v, win, lift.valid])[None], q, mode="bilinear", align_corners=False)[0, :, 0, 0].cpu().numpy().astype(np.float16)); del v, e
        np.savez(fn, idx=idx.cpu().numpy(), sm=np.stack(sm), w=w0, d=d, start=np.array(s))
        if dev == "mps": torch.mps.empty_cache()
        if (k + 1) % 20 == 0: print(f"{k + 1}/{len(allc)} crops, {time.time() - t0:.0f} s", flush=True)
print("ALL DONE", flush=True)
