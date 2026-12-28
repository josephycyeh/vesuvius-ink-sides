"""Figure: reader score per sheet in the two depth orders.   python fig_sheets.py results/mesh_reader_14_sheets.json figures/order_14_sheets.png"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open(sys.argv[1])); T = D["sheets"]; BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
short = lambda s: s.replace("fiber_only_", "").replace("_flatboi", "").replace("20261029", "1029").replace("202610120", "1012-0").replace("20260921094413", "0921-094413").replace("20260927134928", "0927-134928")
groups = [("Letters read the right way round from OUTSIDE", [t for t in T if t["read_from"] == "outside"]), ("Letters read the right way round from the AXIS side", [t for t in T if t["read_from"] != "outside"])]
fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=160); y = 0; ticks = []
for title, rows in groups:
    ax.text(0.505, y - 0.75, title, fontsize=9.5, color=INK, fontweight="bold", va="center"); 
    for t in sorted(rows, key=lambda t: -abs(t["diff"])):
        a, r = t["axis_order"], t["reversed"]; ax.plot([a, r], [y, y], color="#bdbdbd", lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([a], [y], s=70, color=BLUE, zorder=3, edgecolors="white", linewidths=1.5); ax.scatter([r], [y], s=70, color=ORANGE, zorder=3, edgecolors="white", linewidths=1.5)
        hi, lo = max(a, r), min(a, r); ax.text(hi + 0.008, y, f"{hi:.2f}", fontsize=8.5, color=INK, va="center"); ax.text(lo - 0.008, y, f"{lo:.2f}", fontsize=8.5, color=INK, va="center", ha="right")
        ticks.append((y, f"{short(t['sheet'])}  ({t['windows']})")); y += 1
    y += 1.4
ax.set_yticks([p for p, _ in ticks]); ax.set_yticklabels([l for _, l in ticks], fontsize=8.5, color=MUTED); ax.invert_yaxis(); ax.set_ylim(y - 1.6, -1.5); ax.set_xlim(0.5, 0.84)
ax.set_xlabel("Mean AUC of ink against labelled background, argus-v3 on the mesh (0.5 = chance)", fontsize=8.5, color=MUTED); ax.tick_params(axis="x", labelsize=8.5, colors=MUTED, length=0); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8, markeredgecolor="white") for c in (BLUE, ORANGE)]
fig.legend(h, ["layers end on the axis side (the usual assumption)", "layers end on the outer side"], loc="upper left", bbox_to_anchor=(0.02, 0.94), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK, handletextpad=0.2, columnspacing=1.5)
fig.suptitle(f"The better depth order follows the side the letters face: {len(T)} of {len(T)} sheets of PHerc0846A", x=0.02, y=0.975, ha="left", fontsize=11, color=INK, fontweight="bold")
fig.text(0.02, 0.012, f"Sheet (number of label windows). {len(D['windows'])} windows; labels and meshes: jeff-j-chen/HercUeNet.", fontsize=7.5, color=MUTED)
fig.subplots_adjust(left=0.2, right=0.97, top=0.868, bottom=0.095); fig.savefig(sys.argv[2], facecolor="white"); print("saved", sys.argv[2])
