"""exp-052 (local): how many candidates every rule leaves per caption -> results/exp-052-word-disjoint/candidates.json.

    uv run python experiments/exp-052-word-disjoint/masks.py
"""

import json
from pathlib import Path

import common as C
import numpy as np

OUT = Path("results/exp-052-word-disjoint")


def main() -> None:
    res = {}
    for key, conds in C.CONDS.items():
        texts, res[key] = C.texts_of(Path("results/exp-036-regime-ladder"), key), {}
        for c in [*conds, *(["disjoint"] if "disjoint" not in conds else []), *(["nounall"] if key == "wit/gfull" else [])]:
            n = (m := C.allowed_for(key, texts, c, OUT / "tags").numpy()).shape[0]
            cnt = m.sum(1)
            e = {"n": n, "pairs": cnt.mean() / (n - 1), "min": cnt.min(), "p5": np.percentile(cnt, 5), "median": np.median(cnt),
                 "k10": np.mean(cnt >= C.MIN_CANDIDATES * 10), "k100": np.mean(cnt >= C.MIN_CANDIDATES * 100)}  # fmt: skip
            res[key][c] = {k: float(v) for k, v in e.items()}
            if c in C.GENERIC:
                res[key][c]["generic"] = C.noun_sets(OUT / "tags", key, C.GENERIC[c])[1]
            print(key, c, {k: round(v, 3) for k, v in res[key][c].items() if k != "generic"}, len(res[key][c].get("generic", [])), "exempt")
    (OUT / "candidates.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
