"""Cache the CT needed to render stacks around points (not for the lift): one 256^3 crop per 2x2x2 block of 128-voxel cells that the points touch.
    python fetch_cells.py POINTS_DIR CROP_DIR [count]"""
import glob, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zarr
PD, CROPS = sys.argv[1:3]; p = 256; os.makedirs(CROPS, exist_ok=True)
have = {tuple(int(v) for v in f[:-4].split("_")) for f in os.listdir(CROPS) if f.endswith(".npy") and "tmp" not in f}; need = set()
for f in sorted(glob.glob(PD + "/*.npz")):
    b = np.load(f); P, N = b["zyx"].astype(np.float64), b["n"].astype(np.float64)
    for k in (-18, -9, 0, 9, 18):
        for q in np.unique(np.floor((P + k * N) / 128).astype(int), axis=0):
            if not any(tuple(int(v) for v in (q - np.array(o)) * 128) in have for o in np.ndindex(2, 2, 2)): need.add(tuple(int(v) for v in (q // 2) * 256))
need = sorted(s for s in need if min(s) >= 0); print(len(need), "crops to fetch", flush=True)
if len(sys.argv) > 3: sys.exit()
vol = zarr.open_array("s3://vesuvius-challenge-open-data/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr/0", mode="r", storage_options={"anon": True}); sh = vol.shape
def fetch(st):
    fn = os.path.join(CROPS, "_".join(map(str, st)) + ".npy"); sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8)
    c[tuple(slice(s.start - v, s.stop - v) for s, v in zip(sl, st))] = vol[tuple(sl)]; np.save(fn + ".tmp.npy", c); os.replace(fn + ".tmp.npy", fn)
list(ThreadPoolExecutor(8).map(fetch, need)); print("FETCH DONE", flush=True)
