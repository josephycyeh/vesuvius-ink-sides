"""Lift every crop that holds labelled letters of PHerc0846A from BOTH sides of the sheet; keep what offline scoring needs.

    python both_letters.py UPSTREAM POINTS_DIR CROP_CACHE OUT_DIR READER.pth [tta]

One .npz per crop in OUT_DIR (resumable). Index 0 = the side the umbilicus picks (the released method), 1 = the other side.
    sheets            names of the sheets with points in the crop
    idx_<sheet>       indices into that sheet's points
    sm_<sheet>        (2, 3, 3, n) float16: prediction, blending window, validity at offsets -4, 0, +4 along the label normal
    nbar_<sheet>      mean label normal of those points (+ = the side of the mesh that faces the scroll axis)
    hist (2, 64), surf (2, 3, S), w, d   per side: histogram of the read, the fitted surfaces, the frame normal and the outward direction (diagnostics)
tta = 0 switches the 180 degree averaging off (twice as fast; not the released setting).
"""
import contextlib, glob, io, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

UP, PD, CACHE, OUT, READER = sys.argv[1:6]; TTA = (sys.argv[6] != "0") if len(sys.argv) > 6 else True
sys.path.insert(0, UP); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink3d_lift as L, lift_compat  # noqa: E401,E402

lift_compat.patch(L)
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"); p = 256
KW = {"flip_w": True, "mirror": False, "rot180": TTA, "step": 4, "tile": 256, "anch": 0.03, "weigh": True, "smax": 96, "cg": 30, "fmad": True}
cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(os.path.join(UP, "benchmark", "umb_PHerc0846A.json")))["control_points"]))
os.makedirs(OUT, exist_ok=True); t0 = time.time()
B = {os.path.basename(f)[11:-4]: np.load(f) for f in sorted(glob.glob(PD + "/PHerc0846A_*.npz"))}
PT = {k: (torch.as_tensor(b["zyx"], dtype=torch.float32, device=dev), torch.as_tensor(b["n"], dtype=torch.float32, device=dev)) for k, b in B.items()}
cell = {k: {tuple(q) for q in np.unique(np.floor(b["zyx"] / 128).astype(int), axis=0)} for k, b in B.items()}
order = []
for k in sorted(B, key=lambda k: (k not in ("20260921094413", "20261012073244"), k)):   # the two independent meshes first, then sheet by sheet
    for s in sorted({tuple(int(t) for t in (np.array(q) - np.array(f)) * 128) for q in cell[k] for f in np.ndindex(2, 2, 2)}):
        if min(s) >= 0 and s not in order: order.append(s)
print(len(order), "crops; device", dev, "tta", TTA, flush=True)
g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * 0.1875)) ** 2); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)
OT = torch.tensor([-4.0, 0.0, 4.0], device=dev); seen = set(order); order_i = {s: i for i, s in enumerate(order)}
with contextlib.redirect_stdout(io.StringIO()): lift = L.Lift(READER, device=dev, amp=False, m7="", **KW)
with torch.inference_mode():
    for i, s in enumerate(order):
        fn = os.path.join(OUT, "_".join(map(str, s)) + ".npz"); src = os.path.join(CACHE, "_".join(map(str, s)) + ".npy")
        if os.path.exists(fn): continue
        while not os.path.exists(src): time.sleep(20)                 # waits for a crop that fetch_crops.py (possibly still running) has not written yet
        c = np.load(src)
        if (c > 0).mean() < 0.05:
            np.savez(fn, skipped=1); continue
        z = s[0] + p / 2; d = np.array([0, s[1] + p / 2 - np.interp(z, cp[:, 0], cp[:, 2]), s[2] + p / 2 - np.interp(z, cp[:, 0], cp[:, 1])]); d = d / np.linalg.norm(d)
        st = torch.tensor(s, device=dev).float(); q0 = tuple(int(v) // 128 for v in s); here = {}
        for k in B:
            if not any(tuple(np.array(q0) + f) in cell[k] for f in np.ndindex(2, 2, 2)): continue
            P, N = PT[k]; rel0 = P - st; idx = ((rel0 >= 0) & (rel0 <= p - 1)).all(-1).nonzero()[:, 0]
            if len(idx): here[k] = idx
        out = dict(sheets=np.array(sorted(here)), d=d, start=np.array(s)); sm = {k: [] for k in here}; hist, surf, ws = [], [], []
        for side in (0, 1):
            v, e = lift.one(c, d if side == 0 else -ws[0], want=True); ws.append(e["w"].cpu().numpy()); Pm = e["P"]; S = Pm.shape[0]
            vols = torch.stack([v, win, lift.valid])[None]
            for k, idx in here.items():
                P, N = PT[k]; rel = P[idx][None] + OT[:, None, None] * N[idx][None] - st; qq = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]
                a = F.grid_sample(vols, qq, mode="bilinear", align_corners=False)[0, :, 0]; a[1] = a[1] * ((rel >= 0) & (rel <= p - 1)).all(-1).float()
                sm[k].append(a.cpu().numpy().astype(np.float16))
            val = Pm > 0; hist.append(torch.histc(Pm[val], 64, 0, 1).cpu().numpy() if val.any() else np.zeros(64, np.float32))
            pm = Pm.reshape(S, -1).cpu().numpy(); vm = pm > 0
            surf.append(np.stack([pm.sum(1) / np.maximum(vm.sum(1), 1), np.array([np.quantile(r[m], 0.99) if m.any() else 0 for r, m in zip(pm, vm)]), vm.mean(1)]))
            del v, e, Pm, vols
        for k, idx in here.items():
            out["idx_" + k] = idx.cpu().numpy(); out["sm_" + k] = np.stack(sm[k]); out["nbar_" + k] = PT[k][1][idx].mean(0).cpu().numpy()
        np.savez(fn, hist=np.stack(hist), surf=np.stack(surf), w=ws[0], **out)
        if dev == "mps": torch.mps.empty_cache()
        if i % 25 == 24: print(f"{i + 1}/{len(order)} crops, {time.time() - t0:.0f} s", flush=True)
print("ALL DONE", flush=True)
