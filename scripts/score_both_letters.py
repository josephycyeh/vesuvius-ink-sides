"""Per-letter scores of the both-sides lift (both_letters.py): which side of the sheet reads better, mesh-free.

    python score_both_letters.py POINTS_DIR BOTH_DIR [SHEET ...]

umb = the released rule (side 0), other = always the opposite side, label = per crop the side of the label normals of the points in it,
mean = average of the two reads. Per letter window: AUC at the label surface, ink against the other labelled pixels of the window.
A sheet is scored only when all its crops are present.
"""
import glob, os, sys

import numpy as np
from scipy.stats import rankdata

PD, BD = sys.argv[1:3]; ONLY = sys.argv[3:]


def auc(a, b):
    r = rankdata(np.concatenate([a, b]).astype(np.float64)); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


have = {os.path.basename(f)[:-4] for f in glob.glob(BD + "/*.npz")}; allrows = []
for f in sorted(glob.glob(PD + "/PHerc0846A_*.npz")):
    sh = os.path.basename(f)[11:-4]
    if ONLY and sh not in ONLY: continue
    b = np.load(f); g, y, boxes = b["grid_yx"], b["ink"], b["boxes"]; n = len(y)
    need = {"_".join(str(int(t)) for t in (q - np.array(o)) * 128) for q in np.unique(np.floor(b["zyx"] / 128).astype(int), axis=0) for o in np.ndindex(2, 2, 2) if min((q - np.array(o)) * 128) >= 0}
    if not need <= have: print(sh, f"incomplete ({len(need & have)}/{len(need)})"); continue
    acc = {k: np.zeros(n) for k in ("umb", "other", "label", "mean")}; ws = {k: np.zeros(n) for k in acc}; agree = []
    for c in sorted(need):
        z = np.load(os.path.join(BD, c + ".npz"))
        if "idx_" + sh not in z.files: continue
        i = z["idx_" + sh]; sm = z["sm_" + sh].astype(np.float64)[:, :, 1]; lab = 0 if float(z["w"] @ -z["nbar_" + sh]) >= 0 else 1; agree.append(lab == 0)
        for k, sides in (("umb", (0,)), ("other", (1,)), ("label", (lab,)), ("mean", (0, 1))):
            for s in sides: acc[k][i] += sm[s, 0] * sm[s, 1]; ws[k][i] += sm[s, 2] * sm[s, 1]
    pred = {k: np.where(ws[k] > 1e-6, acc[k] / np.maximum(ws[k], 1e-9), np.nan) for k in acc}; ok = np.all([np.isfinite(v) for v in pred.values()], 0); rows = []
    for li, (y0, y1, x0, x1) in enumerate(boxes):
        m = ok & (g[:, 0] >= y0) & (g[:, 0] < y1) & (g[:, 1] >= x0) & (g[:, 1] < x1)
        if (m & y).sum() < 50 or (m & ~y).sum() < 50: continue
        rows.append([auc(v[m & y], v[m & ~y]) for v in pred.values()] + [auc(np.maximum(pred["umb"], pred["other"])[m & y], np.maximum(pred["umb"], pred["other"])[m & ~y])])
    R = np.array(rows); allrows.append(R); sheets_of = globals().setdefault("sheets_of", []); sheets_of += [sh] * len(R)
    print(sh, f"{len(R)} letters | umbilicus side = label side in {np.mean(agree):.2f} of crops | " + " ".join(f"{k} {a:.3f}" for k, a in zip(list(pred) + ["max"], R.mean(0))),
          f"| best of umb/other (uses labels) {R[:, :2].max(1).mean():.3f} | letters better from the other side {int((R[:, 1] > R[:, 0]).sum())}/{len(R)}, by > 0.1: {int((R[:, 1] > R[:, 0] + 0.1).sum())}, umb by > 0.1: {int((R[:, 0] > R[:, 1] + 0.1).sum())}")
    if ONLY: print("  per letter umb/other:", [(round(a, 2), round(c, 2)) for a, c in R[:, :2]])
if allrows:
    R = np.concatenate(allrows); print(f"ALL {len(R)} letters | umb {R[:, 0].mean():.4f} other {R[:, 1].mean():.4f} label {R[:, 2].mean():.4f} mean {R[:, 3].mean():.4f} best-of {R[:, :2].max(1).mean():.4f}")
    if os.environ.get("SAVE"): np.savez(os.environ["SAVE"], R=R, sheet=np.array(sheets_of), cols=np.array(["umb", "other", "label", "mean", "max"]))
