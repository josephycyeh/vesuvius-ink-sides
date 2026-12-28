"""Figure: the label images that show which face carries the writing.   python fig_letters.py HERCUENET_DIR figures/letters_side.png"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; H = sys.argv[1] + "/dilated_inklabels/"
P = [("0846a_inklabels/20260921094413.png", (2900, 1560, 5650, 2300), "PHerc0846A 0921-094413", "viewed from OUTSIDE, letters the right way round (N, N, Γ)", "writing on the OUTER face"),
     ("0846a_inklabels/fiber_only_abf2_20261029c_flatboi.png", (500, 350, 3350, 1650), "PHerc0846A abf2_1029c", "viewed from OUTSIDE, letters the right way round (N, N)", "writing on the OUTER face"),
     ("0846a_inklabels/fiber_only_abf2_20261029c_flatboi_p28.png", (200, 50, 3650, 1950), "PHerc0846A abf2_1029c_p28", "viewed from OUTSIDE, letters the right way round (N, Є)", "writing on the OUTER face"),
     ("PRIZESHEET_B_11_18_abf_flatboi_flatboi.png", (60, 150, 2310, 590), "PHerc0846B prize sheet (control)", "viewed from OUTSIDE, letters MIRRORED (Ρ, Γ)", "writing on the axis side, as usual"),
     ("0846a_inklabels/20261012065817.png", (600, 450, 4200, 1650), "PHerc0846A 1012-065817 (control)", "viewed from the AXIS side, letters the right way round (Ρ, Γ)", "writing on the axis side, as usual")]
fig, axs = plt.subplots(len(P), 1, figsize=(7.6, 10.2), dpi=150)
for ax, (f, box, name, what, so) in zip(axs, P):
    a = np.asarray(Image.open(H + f).convert("L").crop(box)); ax.imshow(a >= 200, cmap="gray", interpolation="bilinear", aspect="equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#cccccc")
    ax.set_anchor("W"); ax.set_title(f"{name}\n{what}  →  {so}", fontsize=8.8, loc="left", color="#191919", pad=5, linespacing=1.5)
fig.suptitle("Writing reads the right way round only from the face it is on", x=0.03, y=0.985, ha="left", fontsize=11.5, fontweight="bold", color="#191919")
fig.text(0.03, 0.008, "Hand-drawn ink labels of jeff-j-chen/HercUeNet (MIT), cropped. 'Viewed from' comes from the mesh and the scroll's centre line.", fontsize=7.2, color="#666666")
fig.subplots_adjust(left=0.03, right=0.97, top=0.915, bottom=0.03, hspace=0.42); fig.savefig(sys.argv[2], facecolor="white"); print("saved")
