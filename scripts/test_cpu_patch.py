"""On the CPU the patched ink3d_lift.py must give the same output as the unpatched one.  python test_cpu_patch.py UPSTREAM PATCHED CROP.npy READER"""
import contextlib, importlib, io, os, sys, time
import numpy as np, torch
UP, NEW, CROP, READER = sys.argv[1:5]; KW = {"flip_w": True, "mirror": False, "rot180": True, "step": 4, "tile": 256, "anch": 0.03, "weigh": True, "smax": 96, "cg": 30, "fmad": True}
c = np.load(CROP); d = np.array([0, 0.6, 0.8]); out = []
for path in (UP, NEW):
    sys.path.insert(0, path); sys.modules.pop("ink3d_lift", None); L = importlib.import_module("ink3d_lift"); assert os.path.dirname(L.__file__) == os.path.abspath(path)
    with contextlib.redirect_stdout(io.StringIO()): lift = L.Lift(READER, device="cpu", amp=False, m7="", **KW)
    t = time.time()
    with torch.inference_mode(): out.append(lift.one(c, d).cpu().numpy())
    print(path, f"{time.time() - t:.0f} s", flush=True); sys.path.remove(path); del lift
a, b = out; print("device cpu | shape", a.shape, "max", a.max().round(4), b.max().round(4), "| max abs difference", float(np.abs(a - b).max()), "| identical", bool(np.array_equal(a, b)))
