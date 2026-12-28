# Which face is the writing on?

Three of the 14 hand-labelled training sheets of PHerc0846A appear to carry their writing on the **outer** face of the papyrus, not on the face that looks at the scroll's centre. The public training set they come from (HercUeNet) reverses the depth order of all three. One of them is also in the public PHerc0846A benchmark (ToukoUrsin/ink3d), where reading it in the opposite order to the usual one raises reader scores from 0.57 to 0.71.

This repository has:

- the evidence (no model needed, then confirmed with the released ink readers on all 14 labelled sheets),
- `tools/sheet_side.py`, a small script that tells you from which side a flattened sheet is viewed,
- a larger benchmark for PHerc0846A: 269 windows around groups of label ink on 14 sheets, next to the 28 small tiles in use,
- a both-sides test of the mesh-free reader on four scrolls,
- a patch that runs the mesh-free reader on an Apple GPU.

It does not contain a new ink model, and it does not make any unread scroll legible.

## The finding

Writing can only be read the right way round from the face it is written on. Seen from the back, through the sheet, it is mirrored.

A render of a mesh is always looked at from one side of the surface, and the mesh and the scroll's centre line tell you which: `tools/sheet_side.py` reports whether that side faces the centre line or faces away from it. Combined with a look at the letters, that points to the written face without any model. The script only describes the dominant orientation of the mesh; it does not locate ink.

![Label images that show which face carries the writing](figures/letters_side.png)

| Sheets of PHerc0846A (HercUeNet labels) | Render is viewed from | Letters | Written face |
|---|---|---|---|
| `20260921094413` | outside (+0.64) | right way round | **outer** |
| `fiber_only_abf2_20261029c_flatboi` | outside (+0.54) | right way round | **outer** |
| `fiber_only_abf2_20261029c_flatboi_p28` | outside (+0.55) | right way round | **outer** |
| the other 11 | centre side (-0.38 to -0.56) | right way round | centre side |
| control: PHerc0846B `PRIZESHEET_B_11_18_abf_flatboi_flatboi` | outside (+0.63, against the centre of the scan) | **mirrored** | centre side |

The number is the mean of (unit mesh normal `dP/dx × dP/dy`) · (unit direction to the centre line); the viewer stands on the negative side of that normal.

The 0846B control matters: its render is also viewed from outside, and there the letters are mirrored, as they should be when writing is seen from the back. On the three 0846A sheets they are not. No step between the meshes and the label images mirrors anything (rotations by quarter turns only).

## The readers agree on 14 of 14 sheets

I ran argus-v3 on 17 layers along each mesh, once with the layers ending on the centre side (what everyone assumes) and once ending on the outer side, and scored 269 windows around connected groups of label ink on the 14 sheets, which are all the labelled PHerc0846A sheets of HercUeNet.

![Reader score per sheet in the two depth orders](figures/order_14_sheets.png)

On the three sheets that read the right way round from outside, the outer order is better (+0.146, +0.065 and +0.067 AUC, each nominal 95 % interval above zero). On the eleven that read the right way round from the centre side, the usual order is better on every sheet (ten of the eleven intervals exclude zero). Reader v3 gives the same direction of the mean difference on all seven sheets I ran it on; on `20260921094413`, 13 of 16 windows are better in the outer order with argus-v3 and 12 of 16 with Reader v3.

![Sheet 20260921094413: label, reader in the usual order, reader in the reversed order, all 16 windows](figures/sheet_094413_before_after.png)

All 16 windows of `20260921094413`, none left out: label, argus-v3 in the usual order, argus-v3 in the reversed order, with the AUC of each. Neither order gives letters; the reversed order puts more of its signal where the label ink is, in 13 of the 16 windows.

The intervals are paired percentile bootstraps over the windows of a sheet (10,000 resamples). Windows can overlap (about 15 % of the sampled ink points lie in more than one window, up to about 39 % on `_p28`), `_p28` is an offset of the `abf2` mesh, and neighbouring sheets share structure, so the nominal intervals understate the uncertainty and the 14 comparisons are not 14 independent trials. A stricter version that resamples groups of overlapping windows instead of single windows (4 to 12 groups per sheet, so rough) keeps the three outward-facing intervals above zero: +0.062 to +0.221, +0.012 to +0.132 and +0.006 to +0.127 (`results/mesh_reader_grouped_bootstrap.json`).

A mesh that sits a few voxels off the ink does not explain it. I shifted the stack centre from -6 to +6 voxels in steps of two on ten of the sheets. On all three outward-facing sheets the outer order is better at every one of the seven shifts (best values 0.714 against 0.576, 0.741 against 0.670 and 0.712 against 0.648). On all seven centre-facing sheets I ran this on, the usual order is better at every shift. Values for every window are in `results/mesh_reader_14_sheets.json` and `results/mesh_shift_10_sheets.json`.

## What it affects

1. **Training data.** [HercUeNet](https://github.com/jeff-j-chen/HercUeNet) keeps a list of ids that are rendered in reversed depth order (`utils/depth_reversed.json`); `utils/render_sheet.py` documents the test as the mesh normal pointing away from the scroll axis. That fits PHerc0846B. Among the 14 labelled PHerc0846A training sheets, the list holds exactly these three. In space that gives all 14 the same layer order (from the outside towards the axis). Relative to the written face it gives these three the opposite order from the other eleven: their stacks run from the written face to the back, the others from the back to the written face. I have not measured what that does to training.
2. **Benchmark.** The PHerc0846A benchmark of [ToukoUrsin/ink3d](https://github.com/ToukoUrsin/ink3d) orients every mesh so that most of its normals `+n` face the axis through the centre of the volume, and treats that as the written side. One of its seven sheets is `20260921094413`.
3. **Reading without a mesh.** [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) orients the frame of each crop with the umbilicus. On `20260921094413` that scores 0.539 and the opposite frame 0.688 (16 windows, 14 better from the other side). Reversing the frame also turns the in-plane direction and re-fits the surfaces, so this is a related test, not the same one as reversing the layers on a mesh. On the two `abf2` sheets the mesh-free read shows no clear difference between the two sides (0.623 against 0.650, and 0.644 against 0.623), although the reader on the mesh prefers the outer order on both.

Reported to the two projects: [jeff-j-chen/HercUeNet#3](https://github.com/jeff-j-chen/HercUeNet/issues/3) and [ToukoUrsin/ink3d#1](https://github.com/ToukoUrsin/ink3d/issues/1).

## How much does the side matter? A both-sides test on four scrolls

I ran the mesh-free reader of yupengtang/vesuvius-3d-ink (argus-v3, released settings) on every crop twice, once from the side its umbilicus rule picks and once from the opposite side.

| Scroll | Scored on | Umbilicus side | Opposite side | Average of both |
|---|---|---|---|---|
| PHerc0841 | 60,213 points, villa PR #2877 benchmark | **0.875** | 0.571 | 0.863 |
| PHerc0139 | 22 letters | **0.842** | 0.506 | 0.825 |
| PHerc0814 | 28 letters | **0.868** | 0.507 | 0.828 |
| PHerc0846A, six centre-facing sheets | 116 windows | 0.699 | 0.663 | 0.705 |
| PHerc0846A, `20260921094413` (outer face) | 16 windows | 0.539 | **0.688** | 0.663 |
| PHerc0846A, `…abf2_20261029c_flatboi` (outer face) | 15 windows | 0.623 | 0.650 | 0.645 |
| PHerc0846A, `…abf2_20261029c_flatboi_p28` (outer face) | 13 windows | 0.644 | 0.623 | 0.646 |

(AUC of ink against labelled background at the surface; 0.5 is chance. "Average" is the mean of the two reads; on PHerc0846A the two are blended with their validity weights, which changes the seven-sheet mean by less than 0.0001.)

- On the three scrolls that read well, the umbilicus side scores higher on all 22 and all 28 tested letters and on all three PHerc0841 segments. The opposite side is near chance on PHerc0139 and PHerc0814 and at 0.571 on PHerc0841. My numbers match the ones published with the method: 0.875 on PHerc0841, and all 50 per-letter scores on PHerc0139 and PHerc0814 within 0.002 of the published ones (largest difference 0.0015).
- Averaging the two sides is not a free fix. It gains 0.12 on `20260921094413` and costs 0.01 to 0.04 on the three scrolls where the rule is already right.
- Without a mesh the effect of the side is clear on one of the three outward-facing sheets only. The two `abf2` comparisons are inconclusive. Across the six centre-facing sheets the umbilicus side has a smaller average advantage of 0.036 AUC (nominal interval 0.020 to 0.053), with large differences between sheets.
- I found no reliable label-free way to pick the side from the reader's own output. Weighting each side by the contrast of its read did not improve the PHerc0846A result; on PHerc0841 it raised the average from 0.863 to 0.867, still below the 0.875 of the umbilicus rule (`scripts/soft_side.py`).

![PHerc0841: label, umbilicus side, opposite side, average](figures/pherc0841_both_sides.png)

The six tiles of the PHerc0841 benchmark: label, umbilicus side, opposite side, average of both.

## Tools

### `tools/sheet_side.py`

```
python tools/sheet_side.py path/to/mesh.tifxyz umbilicus.json
```

Example, on the sheet this is about:

```
$ python tools/sheet_side.py auto_grown_20260921094413486_flatboi umb_PHerc0846A.json
auto_grown_20260921094413486_flatboi: z 1384 to 5731 | the render is looked at from OUTSIDE (the side facing away from the centre line) | mean +0.644, 93 % of the sampled mesh nodes agree
  if the letters are not mirrored in this render, the written face is that side; a depth order that ends on the centre side reads it from the back
```

Prints whether a render of the mesh is looked at from the centre side or from outside, with the share of the sampled mesh nodes that agree. If your letters are not mirrored, that side is the written face. The script alone cannot tell an outward-facing sheet from a mesh whose normal is merely flipped: both are "looked at from outside", and only the letters decide (mirrored on PHerc0846B, not mirrored on the three sheets here). It assumes that the render does not mirror the mesh grid; quarter turns do not matter. Needs numpy and tifffile or pillow. On the 14 PHerc0846A meshes it gives the numbers in the table above.

### A letter benchmark for PHerc0846A

`scripts/build_letters846.py` turns the public HercUeNet labels into windows around connected groups of ink (at least 320 px a side): 132 windows on the seven sheets of the ToukoUrsin benchmark, and with `EXTRA=1` the other seven labelled sheets, which adds 137 scored windows. A window is scored when at least 30 % of it is labelled and it has at least 200 ink pixels; that rule drops one window of `20260927134928`. The benchmark in use has 28 tiles of 104 px; in its published mesh control, single tiles range from 0.03 to 1.00 for one reader in one setting. The windows are larger and there are more of them per sheet, so a sheet can be compared with itself. A window is a connected group of ink, which is often but not always one letter. The builder downloads labels and meshes from their owners; nothing of theirs is copied here.

### Apple GPU

`mac/apple-mps.patch` is a seven-line change to `ink3d_lift.py` of yupengtang/vesuvius-3d-ink (commit `ed4f05e`) that lets it run with `--device mps`: three float64 steps move to the CPU, because Apple's GPU has no float64. Output on a test crop is identical to my run-time workaround (`scripts/lift_compat.py`; `results/mps_patch_test.txt`), and with that workaround I reproduced the published numbers above. On the CPU the patched file gives bit-identical output to the unpatched one (`scripts/test_cpu_patch.py`; `results/cpu_patch_test.txt`); the CUDA path is unchanged by reading, I have no CUDA machine. About 6 s per crop and side on an 18-core Apple laptop with 24 GB. Sent upstream as [pull request #1](https://github.com/yupengtang/vesuvius-3d-ink/pull/1).

## Reproduce

Python 3.12 with torch 2.14, numpy, zarr, s3fs, scipy, tifffile, imagecodecs, pillow and matplotlib. I ran everything on one Apple laptop with `PYTORCH_ENABLE_MPS_FALLBACK=1`; the scripts pick `mps`, then `cuda`, then the CPU. Checkouts used: `UP` = yupengtang/vesuvius-3d-ink at `ed4f05e` with `weights/argus-v3.pth` and `weights/reader-v3.pth` (it carries the `vesuvius` model code the readers need), `TOUKO` = ToukoUrsin/ink3d at `3b44009`, `HERCUENET` = jeff-j-chen/HercUeNet at `a682578`. The scripts fetch HercUeNet's labels and meshes through `TOUKO/bench/clean/common.py` into `CACHE`.

**1. Reader on the mesh, 14 sheets, both orders (`results/mesh_reader_14_sheets.json`, `results/mesh_shift_10_sheets.json`)**

```
PYTHONPATH=TOUKO python scripts/build_letters846.py TOUKO points CACHE                       # the 7 sheets of the ToukoUrsin benchmark, 132 windows
# the mesh of the 14th sheet is not in the archive that step unpacks: take it from HercUeNet's zip
unzip -j HERCUENET/tifxyz/quick_patches_from_D.zip 'quick_patches_from_D/PHerc0846A/auto_grown_20260927134928530_abf/*' -d CACHE/mesh846/tifxyz/auto_grown_20260927134928530_abf
EXTRA=1 ONLY=20260927134928,fiber_only_abf2_20261029c_flatboi,fiber_only_abf2_20261029c_flatboi_p28,fiber_only_20261029d_flatboi_in_1,fiber_only_20261029d_flatboi_in_2,fiber_only_20261029d_flatboi_out_1,fiber_only_20261029d_flatboi_out_2 \
  PYTHONPATH=TOUKO python scripts/build_letters846.py TOUKO points_extra CACHE               # the other 7 sheets, 137 windows
python tools/sheet_side.py CACHE/mesh846/tifxyz/auto_grown_20260921094413486_flatboi UP/benchmark/umb_PHerc0846A.json
python scripts/fetch_cells.py points crops && python scripts/fetch_cells.py points_extra crops
PYTHONPATH=TOUKO python scripts/render_letters.py TOUKO points crops CACHE render21           # 21 layers, for mesh_eval.py
EXTRA=1 DEPTH=33 PYTHONPATH=TOUKO python scripts/render_letters.py TOUKO points_extra crops CACHE render33_extra
DEPTH=33 ONLY=20260921094413,20261012065817,20261012073244 PYTHONPATH=TOUKO python scripts/render_letters.py TOUKO points crops CACHE render33
python scripts/mesh_eval.py UP render21 mesh_eval.json rv3=UP/weights/reader-v3.pth argus=UP/weights/argus-v3.pth   # both readers, 7 sheets; needs 21-layer renders
python scripts/mesh_shift.py UP render33 mesh_shift.json UP/weights/argus-v3.pth              # shifts -6..+6, 3 sheets
python scripts/mesh_shift.py UP render33_extra mesh_shift_extra.json UP/weights/argus-v3.pth  # shifts -6..+6, 7 sheets
python scripts/summarize_mesh.py mesh_reader_14_sheets.json mesh_shift.json mesh_shift_extra.json --eval mesh_eval.json
python scripts/grouped_bootstrap.py mesh_reader_14_sheets.json grouped.json render21 render33_extra   # intervals over groups of overlapping windows
python scripts/fig_sheets.py mesh_reader_14_sheets.json order_14_sheets.png
MAPS=maps python scripts/mesh_eval.py UP render21 mesh_eval_maps.json argus=UP/weights/argus-v3.pth && python scripts/fig_before_after.py render21 maps/argus mesh_reader_14_sheets.json 20260921094413 before_after.png
```

The table uses shift 0 of `mesh_shift.py` where a sheet has it and `mesh_eval.py` for the four sheets that only have 21-layer renders; both read the same 17 layers.

**2. Mesh-free reader from both sides on PHerc0846A (seven sheets, then the two `abf2` sheets)**

```
python scripts/fetch_crops.py points crops                                                    # 2,737 crops of 256 voxels, about 44 GB
python scripts/both_letters.py UP points crops both UP/weights/argus-v3.pth && python scripts/score_both_letters.py points both
# for the two abf2 sheets: a directory with only their two points files, then the same three commands
```

**3. The other three scrolls**

```
python scripts/both841.py UP cache841 crops841 both841 UP/weights/argus-v3.pth && python scripts/score_both841.py both841 tiles.png
python scripts/prep_gt.py UP PHerc0139_all_segments_tifxyz_labels.zip pts PHerc0139 extract139 1200
python scripts/both_gt.py UP pts PHerc0139 s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 UP/benchmark/umb_PHerc0139.json crops139 both139 UP/weights/argus-v3.pth && python scripts/score_gt.py both139 UP/benchmark/results_letters.json 0139
python scripts/prep_gt.py UP PHerc0814_batch1_main_tifxyz_labels.zip pts PHerc0814 extract814 1200
python scripts/both_gt.py UP pts PHerc0814 s3://vesuvius-challenge-open-data/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0 UP/benchmark/umb_PHerc0814.json crops814 both814 UP/weights/argus-v3.pth && python scripts/score_gt.py both814 UP/benchmark/results_letters.json 0814
```

**4. Figure of the label crops, and the Apple GPU patch**

```
python scripts/fig_letters.py HERCUENET letters_side.png
git -C UP worktree add ../UP_PATCHED && git -C ../UP_PATCHED apply /path/to/mac/apple-mps.patch
python scripts/test_mps_patch.py UP ../UP_PATCHED crops841/14080_3968_3328.npy UP/weights/argus-v3.pth
python scripts/test_cpu_patch.py UP ../UP_PATCHED crops841/14080_3968_3328.npy UP/weights/argus-v3.pth   # about 15 minutes per run on the CPU
```

The label zips are from GreenTomato5/herculaneum-strips. The both-sides runs are slow on a laptop: about 12 s per crop for the two sides, so about 9 hours for the seven PHerc0846A sheets.

## Limits

- I could not confirm the written face from the CT itself (brightness under the strokes, free surface, fibre direction were all inconclusive). The evidence is the handedness of the labelled letters plus the behaviour of the readers.
- The labels are sparse, thick, hand-drawn strokes. The letters were read by eye; the ones relied on (Ν, Γ, Ρ, Є) are shown in the figure.
- I do not know why three sheets face outward. `20260921094413` is far from the others along the scroll (z 2,100 to 4,700 against 10,900 to 13,700). The two `abf2` sheets are in the same z range as the eleven centre-facing sheets but 45 to 100 degrees further round the centre line and further out (about 1,840 voxels from it, against 1,060 to 1,690). A fold or a displaced piece is one possibility; a convention in how these three renders or labels were made that I have not found is another.
- The per-window intervals treat windows as independent, which they are not; the grouped ones rest on few groups (see above).
- All of this is one scroll. The both-sides test found no such case on PHerc0841, PHerc0139 or PHerc0814, but it covered only labelled regions.
- On PHerc0846A the released readers give blobs, not letters, from either side. The differences here are statistical.
- argus-v3 was trained on parts of PHerc0139 and PHerc0814, and the settings of the mesh-free method were chosen by its author on PHerc0841 and PHerc1447. Thirteen of the fourteen PHerc0846A sheets come from the same end of the scroll and are not independent of each other.

## How this was made

The analysis was run with an AI coding assistant (Claude Code). The geometry and the letters were re-derived from the raw data by two other models that were asked to refute the claim, and the numbers quoted here were checked against the output files in `results/`.

## Credits and licences

Code in this repository: MIT. It builds on the work of others. What is redistributed here is listed with its licences in `THIRD_PARTY.md`: three functions adapted from yupengtang/vesuvius-3d-ink (MIT) in `scripts/lift_compat.py`, crops of HercUeNet label images (MIT) in two figures, and label tiles and reader outputs derived from the Vesuvius Challenge open data (CC BY-NC 4.0) in the figures. Everything else is downloaded from its owner by the scripts:

- labels and meshes of PHerc0846A and PHerc0846B: [jeff-j-chen/HercUeNet](https://github.com/jeff-j-chen/HercUeNet) (MIT); the figure crops are from its label images,
- benchmark builder and helpers: [ToukoUrsin/ink3d](https://github.com/ToukoUrsin/ink3d) (MIT),
- mesh-free reader, umbilicus files and the PHerc0841 benchmark script: [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) (MIT); benchmark points after villa pull request #2877 by DeepakEz,
- letter labels of PHerc0139 and PHerc0814: [GreenTomato5/herculaneum-strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips),
- the ink readers argus-v3 (Louis Conte Roy De Puyfontaine) and Reader v3, and the CT scans of the Vesuvius Challenge open data.
