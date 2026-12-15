"""exp-043: paired contrasts of LLMs with every word-level rung, from stored rows. Writes contrasts.md.

Calibrated score = max over cells - mean of the permuted maxima (Eq. 1). Contrast per LLM: mean over
the four vision models trained without captions; interval: bootstrap over the ten LLMs (as E1).

    uv run python experiments/exp-043-lexical-ladder/analyze.py --out results/exp-043-lexical-ladder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SETS = ["wit/orig", "coco/c1", "docci/dfull", "wit/gfull"]
VISION = ["dinov2g", "maeh", "ijepah", "augregl"]
MEASURES = ("knn10", "knn100", "cka")


def calibrated(r: dict, m: str) -> float:
    g = r["cka"] if m == "cka" else r["knn"][m[3:]]
    return float(np.max(g) - np.mean(r[f"{m}_nullmax"]))


def load(path: Path) -> dict:
    out = {}
    for r in map(json.loads, path.read_text().splitlines()):
        for m in MEASURES:
            out[f"{r['dataset']}/{r['set']}", r["target"], m, r["rung"]] = calibrated(r, m)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--e1", type=Path, default=Path("results/exp-036-regime-ladder"))
    a = p.parse_args()
    ladder = json.loads((a.e1 / "analysis_fixed/results.json").read_text())["ladder"]
    D = load(a.out / "ladder.jsonl")
    rungs = ["counts", "tfidf_wt", "glove_mean", "glove_wt", "glove24_mean", "glove24_wt", "fasttext_mean", "fasttext_wt", "rand300_mean", "rand300_wt"]
    score = lambda s, v, m, r: (np.mean([D[s, v, m, f"rand300_{i}_{r[8:]}"] for i in range(5)]) if r.startswith("rand300") else D[s, v, m, r])  # noqa: E731
    lines = ["# exp-043: LLMs minus word-level rungs", "", "Mean over ten LLMs and four vision models [95% bootstrap over LLMs], LLMs ahead."]
    rng = np.random.default_rng(0)
    boot = rng.integers(0, 10, (10_000, 10))
    res = {}
    for m in MEASURES:
        for cond in ("intact", "shuf"):
            lines += ["", f"## {m}, {cond}", "", "| rung | " + " | ".join(SETS) + " |", "|---|" + "---|" * 4]
            for r in rungs:
                cells = []
                for s in SETS:
                    llms = sorted(k for k in ladder[f"{s}/dinov2g/{m}"] if k.endswith("/" + cond))
                    assert len(llms) == 10
                    d = np.mean([[ladder[f"{s}/{v}/{m}"][k] - score(s, v, m, r) for k in llms] for v in VISION], 0)
                    lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
                    res[f"{s}/{m}/{cond}-{r}"] = {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_pos": int((d > 0).sum())}
                    cells.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {int((d > 0).sum())}")
                lines.append(f"| {r} | " + " | ".join(cells) + " |")
    (a.out / "contrasts.json").write_text(json.dumps(res, indent=1))
    (a.out / "contrasts.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
