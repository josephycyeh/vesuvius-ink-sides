"""Label, reader output in the usual order, reader output in the reversed order, for every window of one sheet (nothing is selected).
    python fig_before_after.py RENDER_DIR MAPS_DIR MESH_READER_14_SHEETS.json SHEET OUT.png
MAPS_DIR holds <window>_fwd.npy / <window>_rev.npy as written by mesh_eval.py with MAPS=dir (argus-v3 on the mesh)."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
RD, MD, RES, SHEET, OUT = sys.argv[1:6]; W = json.load(open(RES))["windows"]; ks = sorted(k for k in W if k.rsplit("_", 1)[0] == SHEET); per = 4
rows = -(-len(ks) // per); fig, ax = plt.subplots(rows, per * 3, figsize=(per * 3 * 1.45, rows * 1.75), dpi=150)
for a in ax.ravel(): a.axis("off")
for i, k in enumerate(ks):
    z = np.load(os.path.join(RD, k + ".npz")); r, c = divmod(i, per); u, v = W[k]
    for j, (im, t) in enumerate(((z["ink"].astype(float), "label"), (np.load(os.path.join(MD, k + "_fwd.npy")).astype(float), f"usual {u:.2f}"), (np.load(os.path.join(MD, k + "_rev.npy")).astype(float), f"reversed {v:.2f}"))):
        a = ax[r, c * 3 + j]; a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); a.set_title(t, fontsize=7, color="#191919" if j < 2 or v <= u else "#257de0", pad=2)
m = np.array([W[k] for k in ks]).mean(0)
fig.suptitle(f"Sheet {SHEET}, all {len(ks)} windows: label, argus-v3 in the usual depth order, argus-v3 in the reversed order (AUC per window; mean {m[0]:.3f} against {m[1]:.3f})", fontsize=9, y=0.995)
fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.005, wspace=0.04, hspace=0.22); fig.savefig(OUT, facecolor="white"); print("saved", OUT)
