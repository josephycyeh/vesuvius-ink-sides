"""Cache the 256^3 CT crops (128 lattice) that contain the points of POINTS_DIR/*.npz.   python fetch_crops.py POINTS_DIR CROP_CACHE"""
import glob, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zarr
PD, CACHE = sys.argv[1:3]; p = 256; os.makedirs(CACHE, exist_ok=True)
vol = zarr.open_array("s3://vesuvius-challenge-open-data/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr/0", mode="r", storage_options={"anon": True}); sh = vol.shape
job = set()
for f in sorted(glob.glob(PD + "/*.npz")):
    P = np.load(f)["zyx"]; job |= {tuple(int(t) for t in (q - np.array(g)) * 128) for q in np.unique(np.floor(P / 128).astype(int), axis=0) for g in np.ndindex(2, 2, 2)}
job = sorted(s for s in job if min(s) >= 0 and not os.path.exists(os.path.join(CACHE, "_".join(map(str, s)) + ".npy")))
print(len(job), "crops to fetch", flush=True); t0 = time.time()
def read(st):
    sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8)
    c[tuple(slice(s.start - v, s.stop - v) for s, v in zip(sl, st))] = vol[tuple(sl)]
    f = os.path.join(CACHE, "_".join(map(str, st))); np.save(f + ".tmp.npy", c); os.replace(f + ".tmp.npy", f + ".npy")
with ThreadPoolExecutor(6) as ex:
    for i, _ in enumerate(ex.map(read, job)):
        if i % 200 == 199: print(i + 1, f"{time.time() - t0:.0f} s", flush=True)
print("done", f"{time.time() - t0:.0f} s", flush=True)
