"""exp-044: LLMs minus word-level readers at each k/n. Score: best layer pair minus the mean null maximum (DINOv2) or
minus k/(n-1) (other vision models). Contrast: mean over ten LLMs and the four vision models trained without captions;
95% bootstrap over LLMs; LLMs ahead. Also against DINOv2 alone.

    uv run python experiments/exp-044-neighbourhood-size/analyze.py --out results/exp-044-neighbourhood-size
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SETS = ["wit/orig", "coco/c1", "docci/dfull", "wit/gfull"]
RUNGS = ["counts", "glove_mean", "fasttext_mean", "tfidf_wt", "glove_wt", "fasttext_wt"]


def scores(out: Path) -> dict:
    """{set: {target: {reader: {k: score}}}}, {set: n}"""
    s, ns = {}, {}
    for r in map(json.loads, (out / "rows.jsonl").read_text().splitlines()):
        key, n = f"{r['dataset']}/{r['set']}", r["n"]
        null = r.get("nullmax") or [k / (n - 1) for k in r["ks"]]
        s.setdefault(key, {}).setdefault(r["target"], {})[r["rep"]] = {k: float(np.max(g)) - b for k, g, b in zip(r["ks"], r["grid"], null, strict=True)}
        ns[key] = n
    return s, ns


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    s, ns = scores(a.out)
    boot = np.random.default_rng(0).integers(0, 10, (10_000, 10))
    res = {}
    for key in SETS:
        targets = [t for t in s[key] if "clip" not in t]
        assert len(targets) == 4, targets
        llms = sorted(x for x in s[key]["dinov2g"] if x.endswith("/intact"))
        assert len(llms) == 10, len(llms)
        n = ns[key]
        print(f"\n{key}, n = {n}")
        for k in s[key]["dinov2g"]["counts"]:
            lv = {r: s[key]["dinov2g"][r][k] for r in RUNGS}
            v = [s[key]["dinov2g"][m][k] for m in llms]
            cell = {"k": k, "n": n, "dinov2_levels": {**lv, "llm_median": float(np.median(v)), "llm_min": min(v), "llm_max": max(v)}, "contrasts": {}}
            for r in RUNGS:
                for name, ts in (("four", targets), ("dinov2", ["dinov2g"])):
                    d = np.array([np.mean([s[key][t][m][k] - s[key][t][r][k] for t in ts]) for m in llms])
                    lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
                    cell["contrasts"][f"{r}/{name}"] = {"est": float(d.mean()), "lo": float(lo), "hi": float(hi), "ahead": int((d > 0).sum())}
            res.setdefault(key, []).append(cell)
            c = cell["contrasts"]
            print(f"k={k:5d} {100 * k / n:5.2f}%  LLM {np.median(v):.3f} [{min(v):.3f},{max(v):.3f}] " + " ".join(f"{r} {x:.3f}" for r, x in lv.items()))
            print("      LLM - " + "  ".join(f"{r} {c[r + '/four']['est']:+.3f} [{c[r + '/four']['lo']:+.3f},{c[r + '/four']['hi']:+.3f}] {c[r + '/four']['ahead']}" for r in RUNGS))
    (a.out / "analysis.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
