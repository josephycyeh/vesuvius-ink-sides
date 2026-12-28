"""A reader on the mesh for the labelled letters of PHerc0846A (render_letters.py stacks): per-letter AUC, read from the labelled side and with the
layer order reversed (= from the other side of the sheet).

    python mesh_eval.py UPSTREAM RENDER_DIR OUT.json NAME=READER.pth [NAME=READER.pth ...]

256 px tiles every 128, plain average, 180 degree averaging, the lift's input normalisation.
"""
import contextlib, glob, io, json, os, sys

import numpy as np
import torch

UP, RD, OUT = sys.argv[1:4]; RUNS = [a.split("=", 1) for a in sys.argv[4:]]
sys.path.insert(0, UP); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink3d_lift as L, lift_compat  # noqa: E401,E402
from scipy.stats import rankdata  # noqa: E402
from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, load_model_state, select_inference_weights  # noqa: E402
from vesuvius.ink_detection.models.model import make_model  # noqa: E402

lift_compat.patch(L); dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"); T = 256; MAPS = os.environ.get("MAPS", "")


def auc(p, n):
    r = rankdata(np.concatenate([p, n]).astype(np.float64)); return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


W = []
for f in sorted(glob.glob(RD + "/*.npz")):
    z = np.load(f); sup = z["sup"] & (z["vol"][10] > 0)
    if sup.mean() < 0.3 or (sup & z["ink"]).sum() < 200: continue
    W.append(dict(name=os.path.basename(f)[:-4], vol=z["vol"], ink=z["ink"], sup=sup))
res = {}
for name, path in RUNS:
    ck = torch.load(path, map_location="cpu", weights_only=True); _, st = select_inference_weights(ck)
    with contextlib.redirect_stdout(io.StringIO()): net = make_model(config_from_checkpoint(ck))
    load_model_state(net, st); net = net.to(dev).eval(); res[name] = {}

    def fwd(x):
        o = net(x); o = o["ink"] if isinstance(o, dict) else o; o = o[0] if isinstance(o, (list, tuple)) else o
        return torch.sigmoid(o.float().reshape(x.shape[-2], x.shape[-1]))
    with torch.inference_mode():
        for w in W:
            out = []
            for rev in (False, True):
                v = torch.as_tensor(np.ascontiguousarray(w["vol"][2:19][::-1] if rev else w["vol"][2:19]), device=dev).float(); H, Wd = v.shape[1:]
                acc = torch.zeros((H, Wd), device=dev); cnt = torch.zeros_like(acc)
                for y in sorted(set(list(range(0, H - T, 128)) + [H - T])):
                    for x in sorted(set(list(range(0, Wd - T, 128)) + [Wd - T])):
                        t = v[None, :, y:y + T, x:x + T]; inp = L.fast_mad(t, t > 0)[:, None]
                        acc[y:y + T, x:x + T] += (fwd(inp) + torch.flip(fwd(torch.flip(inp, (3, 4))), (0, 1))) / 2; cnt[y:y + T, x:x + T] += 1
                p = (acc / cnt).cpu().numpy(); s, i = w["sup"], w["ink"]; out.append(auc(p[s & i], p[s & ~i]))
                if MAPS: os.makedirs(os.path.join(MAPS, name), exist_ok=True); np.save(os.path.join(MAPS, name, w["name"] + ("_rev" if rev else "_fwd") + ".npy"), p.astype(np.float16))
            res[name][w["name"]] = out
        if dev == "mps": torch.mps.empty_cache()
    del net
    by = {}
    for k, v in res[name].items(): by.setdefault(k[:14], []).append(v)
    print(name, "| all letters: labelled side %.4f, reversed %.4f" % tuple(np.mean(list(res[name].values()), 0)), "|", " ".join(f"{k[-6:]}: {np.mean(v, 0)[0]:.3f}/{np.mean(v, 0)[1]:.3f} (n={len(v)})" for k, v in by.items()), flush=True)
    json.dump(res, open(OUT, "w"))
