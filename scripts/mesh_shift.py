"""Reader on the mesh with the stack centre shifted along the normal, both layer orders (33-layer stacks of render_letters.py, DEPTH=33).
    python mesh_shift.py UPSTREAM RENDER_DIR OUT.json READER.pth
Stack = 17 layers centred at surface + c * n (+n = the side facing the scroll axis, which the benchmark takes as the written one), c = -6..+6; s+1 = the benchmark's order, s-1 = reversed.
Answers: is "reversed reads better" on a sheet just a mesh that sits a few voxels off the ink?"""
import contextlib, glob, io, json, os, sys
import numpy as np, torch
from scipy.stats import rankdata
UP, RD, OUT, READER = sys.argv[1:5]
sys.path.insert(0, UP); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink3d_lift as L, lift_compat  # noqa: E401,E402
from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, load_model_state, select_inference_weights  # noqa: E402
from vesuvius.ink_detection.models.model import make_model  # noqa: E402
lift_compat.patch(L); dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"); T = 256; SH = (-6, -4, -2, 0, 2, 4, 6)
def auc(p, n):
    r = rankdata(np.concatenate([p, n]).astype(np.float64)); return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
ck = torch.load(READER, map_location="cpu", weights_only=True); _, st = select_inference_weights(ck)
with contextlib.redirect_stdout(io.StringIO()): net = make_model(config_from_checkpoint(ck))
load_model_state(net, st); net = net.to(dev).eval(); res = {}
def fwd(x):
    o = net(x); o = o["ink"] if isinstance(o, dict) else o; o = o[0] if isinstance(o, (list, tuple)) else o; return torch.sigmoid(o.float().reshape(x.shape[-2], x.shape[-1]))
with torch.inference_mode():
    for f in sorted(glob.glob(RD + "/*.npz")):
        z = np.load(f); vol = z["vol"]; c0 = vol.shape[0] // 2; sup = z["sup"] & (vol[c0] > 0); ink = z["ink"]
        if sup.mean() < 0.3 or (sup & ink).sum() < 200: continue
        r = {}
        for sg in (1, -1):
            for c in SH:
                a = vol[c0 + c - 8:c0 + c + 9]; v = torch.as_tensor(np.ascontiguousarray(a[::-1] if sg < 0 else a), device=dev).float(); H, W = v.shape[1:]; acc = torch.zeros((H, W), device=dev); cnt = torch.zeros_like(acc)
                for y in sorted(set(list(range(0, H - T, 128)) + [H - T])):
                    for x in sorted(set(list(range(0, W - T, 128)) + [W - T])):
                        t = v[None, :, y:y + T, x:x + T]; inp = L.fast_mad(t, t > 0)[:, None]; acc[y:y + T, x:x + T] += (fwd(inp) + torch.flip(fwd(torch.flip(inp, (3, 4))), (0, 1))) / 2; cnt[y:y + T, x:x + T] += 1
                p = (acc / cnt).cpu().numpy(); r[f"s{sg:+d}|c{c:+d}"] = auc(p[sup & ink], p[sup & ~ink])
        res[os.path.basename(f)[:-4]] = r
        if dev == "mps": torch.mps.empty_cache()
json.dump(res, open(OUT, "w"), indent=1)
for sh in sorted({k.rsplit("_", 1)[0] for k in res}):
    R = [v for k, v in res.items() if k.rsplit("_", 1)[0] == sh]; print(sh, len(R), "windows")
    for sg in ("s+1", "s-1"): print("  ", sg, " ".join(f"c{c:+d} {np.mean([r[f'{sg}|c{c:+d}'] for r in R]):.3f}" for c in SH))
    b = [(max(r[f"s+1|c{c:+d}"] for c in SH), max(r[f"s-1|c{c:+d}"] for c in SH)) for r in R]; print("   best shift per window: s+1 %.3f, s-1 %.3f, windows where s-1 is better %d/%d" % (np.mean([x[0] for x in b]), np.mean([x[1] for x in b]), sum(x[1] > x[0] for x in b), len(b)))
