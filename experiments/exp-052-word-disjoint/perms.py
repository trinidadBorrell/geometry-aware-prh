"""exp-052 (local): the k-NN scores with 200 random pairings against the first runs with 50.

    uv run python experiments/exp-052-word-disjoint/perms.py <folder with rows/ and knn/ of the 200 pairings>
Same lists and features, and the first 50 pairings are the same, so only the subtracted mean may move. Writes <folder>/compare.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

NEW = Path(sys.argv[1])
OLD = NEW.parent / "perms50" if (NEW.parent / "perms50").exists() else NEW.parent
NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]
rows, worst_raw, worst50 = [], 0.0, 0.0
for f in sorted((NEW / "rows").glob("*.jsonl")):
    a, b = ({(r["rep"], r["k"]): r for r in map(json.loads, (d / "rows" / f.name).read_text().splitlines())} for d in (OLD, NEW))
    assert a.keys() == b.keys(), f.name
    with np.load(OLD / "knn" / f"{f.stem}.npz") as x, np.load(NEW / "knn" / f"{f.stem}.npz") as y:
        assert list(x["names"]) == list(y["names"]) and x["null"].shape[0] == 50 and y["null"].shape[0] == 200, f.name
        worst_raw = max(worst_raw, float(np.abs(x["grid"] - y["grid"]).max()))
        worst50 = max(worst50, float(np.abs(x["null"] - y["null"][:50]).max()))
        mx = {(str(n), k): y["null"][:, j, lo:hi].max(1) for n, (lo, hi) in zip(y["names"], y["spans"], strict=True) for j, k in enumerate((10, 100))}
    for q, r in b.items():
        rows.append({k: r[k] for k in ("set", "condition", "vision", "rep", "k")} | {"old": a[q]["raw"] - a[q]["null"], "new": r["raw"] - r["null"], "sd": float(mx[q].std(ddof=1))})
        assert abs(mx[q].mean() - r["null"]) < 1e-6
print(f"{len(rows)} scores; largest difference of an uncalibrated score {worst_raw:.1e}, of one of the first 50 permuted scores {worst50:.1e}")
out = {}
for k in (10, 100):
    R = [r for r in rows if r["k"] == k]
    d, z = np.array([r["new"] - r["old"] for r in R]), np.array([(r["new"] - r["old"]) / (r["sd"] * (1 / 50 - 1 / 200) ** 0.5) for r in R])
    w = R[int(np.abs(d).argmax())]
    print(f"k={k}: |shift| median {np.median(abs(d)):.6f}, 99% {np.quantile(abs(d), .99):.6f}, largest {abs(d).max():.6f} ({w['set']} {w['condition']} {w['vision']} {w['rep']}: {w['old']:.4f} -> {w['new']:.4f});"
          f" mean shift {d.mean():+.6f}; in units of its expected error: sd {z.std():.2f}, largest {abs(z).max():.1f}; se of the mean of 200: at most {max(r['sd'] for r in R) / 200**.5:.6f}")
    S = {(r["set"], r["condition"], r["vision"], r["rep"]): r for r in R}
    m4 = [np.mean([S[s, c, v, rep]["new"] - S[s, c, v, rep]["old"] for v in NOCAP]) for s, c, rep in {q[:2] + q[3:] for q in S}]
    print(f"      mean of the four vision models: largest |shift| {np.abs(m4).max():.6f}")
    out[k] = {"median": float(np.median(abs(d))), "max": float(abs(d).max()), "max_mean4": float(np.abs(m4).max())}
(NEW / "compare.json").write_text(json.dumps(out | {"raw": worst_raw, "first50": worst50}))
