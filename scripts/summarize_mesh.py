"""Per-sheet table of the reader on the mesh in the two depth orders, with paired bootstrap intervals over the windows of a sheet.
    python summarize_mesh.py OUT.json MESH_SHIFT.json [MESH_SHIFT.json ...] [--eval MESH_EVAL.json]
MESH_SHIFT.json: output of mesh_shift.py (shift 0 is used). --eval adds windows that only mesh_eval.py covered (key "argus" or "argus-v3", [usual, reversed]).
10,000 resamples, seed 0. Windows overlap, so the intervals are nominal."""
import json, sys
import numpy as np
a = sys.argv[1:]; ev = a[a.index("--eval") + 1] if "--eval" in a else None; files = [f for f in a[1:] if f not in ("--eval", ev)]
OUTSIDE = {"20260921094413", "fiber_only_abf2_20261029c_flatboi", "fiber_only_abf2_20261029c_flatboi_p28"}      # from tools/sheet_side.py and the letters
E = json.load(open(ev)) if ev else {}; rows = dict(E.get("argus") or E.get("argus-v3") or {})
for f in files:
    for k, v in json.load(open(f)).items(): rows[k] = [v["s+1|c+0"], v["s-1|c+0"]]
rng = np.random.default_rng(0); tab = []
for sh in sorted({k.rsplit("_", 1)[0] for k in rows}):
    R = np.array([v for k, v in rows.items() if k.rsplit("_", 1)[0] == sh]); d = R[:, 1] - R[:, 0]; b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    tab.append(dict(sheet=sh, windows=len(R), read_from="outside" if sh in OUTSIDE else "axis side", axis_order=round(R[:, 0].mean(), 4), reversed=round(R[:, 1].mean(), 4), diff=round(d.mean(), 4),
                    ci95=[round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)], windows_better_reversed=int((d > 0).sum())))
    t = tab[-1]; print(f"{sh[-34:]:>34} {t['windows']:3d} {t['read_from']:>9} usual {t['axis_order']:.3f} reversed {t['reversed']:.3f} diff {t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] {t['windows_better_reversed']}/{t['windows']}")
json.dump(dict(reader="argus-v3, 17 layers on the label mesh, 256 px tiles every 128, 180 degree averaging; AUC of ink against labelled background per window", sheets=tab,
               windows={k: [round(x, 4) for x in v] for k, v in sorted(rows.items())}), open(a[0], "w"), indent=1)
