"""The Apple-GPU change proposed for upstream gives the same output as my run-time patch (lift_compat) on one crop.  python test_mps_patch.py UPSTREAM PATCHED_UPSTREAM CROP.npy READER"""
import contextlib, importlib, io, os, sys
import numpy as np, torch
UP, NEW, CROP, READER = sys.argv[1:5]; KW = {"flip_w": True, "mirror": False, "rot180": True, "step": 4, "tile": 256, "anch": 0.03, "weigh": True, "smax": 96, "cg": 30, "fmad": True}
c = np.load(CROP); d = np.array([0, 0.6, 0.8]); out = []
for path, compat in ((UP, True), (NEW, False)):
    sys.path.insert(0, path); sys.modules.pop("ink3d_lift", None); L = importlib.import_module("ink3d_lift"); assert os.path.dirname(L.__file__) == os.path.abspath(path)
    if compat:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lift_compat; lift_compat.patch(L)
    with contextlib.redirect_stdout(io.StringIO()): lift = L.Lift(READER, device="mps", amp=False, m7="", **KW)
    with torch.inference_mode(): out.append(lift.one(c, d).cpu().numpy())
    sys.path.remove(path); del lift; torch.mps.empty_cache()
a, b = out; print("shape", a.shape, "max", a.max().round(4), b.max().round(4), "| max abs difference", float(np.abs(a - b).max()), "| correlation", float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
