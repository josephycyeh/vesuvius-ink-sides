"""Upstream's letter selection (benchmark/label_test_letters_prep.py, GreenTomato5/herculaneum-strips labels) with a smaller crop budget.
    python prep_gt.py UPSTREAM ZIP OUT_DIR SCROLL EXTRACT_DIR CAP
Same random order (seed 0) as upstream, so the letters are the first ones of upstream's own list; only the 3,000-crop limit is replaced by CAP."""
import os, sys
UP, Z, OUT, S, EX, CAP = sys.argv[1:7]; f = os.path.join(UP, "benchmark", "label_test_letters_prep.py"); src = open(f).read(); assert src.count("> 3000") == 1
os.makedirs(EX, exist_ok=True); os.environ["TMPDIR"] = EX; sys.argv = [f, Z, OUT, S]; exec(compile(src.replace("> 3000", f"> {int(CAP)}"), f, "exec"))
