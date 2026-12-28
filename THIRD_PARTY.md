# Third-party material in this repository

The code here is under the MIT License in `LICENSE`. A few pieces come from other people's work:

| What | Where it is here | Source | Licence |
|---|---|---|---|
| Three functions adapted from `ink3d_lift.py` (`sheet_normals`, `fast_mad`, `Lift.frame`) | `scripts/lift_compat.py`, and the context lines of `mac/apple-mps.patch` | [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink), commit `ed4f05e` | MIT, Copyright (c) 2026 Yupeng Tang (text below) |
| Crops of hand-drawn ink label images of PHerc0846A and PHerc0846B | `figures/letters_side.png`, label panels of `figures/sheet_094413_before_after.png` | [jeff-j-chen/HercUeNet](https://github.com/jeff-j-chen/HercUeNet), commit `a682578`, `dilated_inklabels/` | MIT, Copyright (c) 2026 Jeff (text below) |
| Ink label tiles of PHerc0841 | label column of `figures/pherc0841_both_sides.png` | Vesuvius Challenge open data, `PHerc0841/segments/*/ink-labels` (version 20260918), as used by the benchmark of ScrollPrize/villa pull request #2877 | CC BY-NC 4.0 |
| Reader outputs computed from the CT scans of PHerc0846A and PHerc0841 | the other panels of `figures/sheet_094413_before_after.png` and `figures/pherc0841_both_sides.png` | Vesuvius Challenge open data (EduceLab-Scrolls) | the scans are CC BY-NC 4.0 |

Nothing else of theirs is copied: labels, meshes, scans and model weights are downloaded from their owners by the scripts.

## MIT License of yupengtang/vesuvius-3d-ink

```
MIT License

Copyright (c) 2026 Yupeng Tang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MIT License of jeff-j-chen/HercUeNet

```
MIT License

Copyright (c) 2026 Jeff

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
