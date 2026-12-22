"""exp-053 (local): error bars of the paper's Fig. 2: 95% intervals over images for each representation's calibrated alignment at its
best layers (exp-052's per-image overlaps; image error x 1.5 as in exp-045). Writes errors.json.

    uv run python experiments/exp-053-trend-breakdown/errors.py
"""

import json
from pathlib import Path

import numpy as np

R = Path("results")
RULE = {"wit/orig": "disjoint", "coco/c1": "disjoint", "docci/dfull": "noun", "wit/gfull": "noun"}
GROUPS = {"mean4": ["dinov2g", "maeh", "ijepah", "augregl"], "dinov3h": ["dinov3h"]}

out = {}
for s, c in RULE.items():
    for g, vs in GROUPS.items():
        total = {}
        for v in vs:
            with np.load(R / "exp-052-word-disjoint/knn" / f"{s.replace('/', '_')}_{c}_{v}.npz") as z:
                ok = z["counted"][0]
                for q in z.files:
                    if q.startswith("items|") and q.endswith("|10") and "_nofw" not in q:
                        total[q[6:-3]] = total.get(q[6:-3], 0) + z[q].astype(np.float64)[ok] / len(vs)
        out[f"{s}|{g}"] = {r: 1.96 * 1.5 * float(x.std(ddof=1) / len(x) ** 0.5) for r, x in total.items()}
        e = [h for r, h in out[f"{s}|{g}"].items() if r.startswith("llm/")]
        print(s, c, g, len(e), "LLMs, half-width", round(min(e), 4), "to", round(max(e), 4))
(R / "exp-053-trend-breakdown/errors.json").write_text(json.dumps(out))
