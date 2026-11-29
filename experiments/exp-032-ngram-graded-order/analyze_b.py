"""exp-032 Part B: word-level shuffles vs intact and the word baseline (WIT-10k), and exp-033's gate.

Reads Part B rows (`<out>/part_b/rows.jsonl`) and, for conditions Part B did not re-run (`intact` of
gemini, `nofunc` of orig and gemini, and their floors), exp-026's rows (same pipeline; Part B's
intact orig reproduces them exactly).

Every value is a calibrated score (score minus the exact null). Two layer rules, per LLM x ViT and
measure:
- `best`: each condition's best (LM layer, ViT layer), as exp-026 and the paper's Table do;
- `fixed`: the (LM layer, ViT layer) that is best for `intact`, applied to every condition, so a
  corrupted condition gets no layer selection of its own.
The word baseline (`floor`) is TF-IDF of the same words at its best ViT layer; a word shuffle keeps
the bag of words, so a shuffled condition is compared with its base's floor.

    uv run python experiments/exp-032-ngram-graded-order/analyze_b.py --out results/exp-032-ngram-graded-order \\
        --exp026 results/exp-026-word-masking
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MEASURES = {"k10": "mutual kNN, k = 10", "k100": "mutual kNN, k = 100", "k1000": "mutual kNN, k = 1000", "cka": "linear CKA"}
TARGETS = ("dino", "clip")
SHORT = {"openlm-research/open_llama_7b": "OpenLLaMA-7B", "bigscience/bloomz-7b1": "BLOOMZ-7b1"}


def grid(r: dict, m: str) -> np.ndarray:
    """Calibrated [L_lm, L_vit] grid of one row."""
    if m == "cka":
        return np.array(r["cka"]) - np.array(r["cka_mu0"])
    k = m[1:]
    return np.array(r["knn"][k]) - r["knn_mu0"][k]


def load(path: Path, split: str | None = "all") -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if split is not None and r.get("split", "all") != split:
            continue
        out[(r["lm"], r["caption"], r["condition"], r["kind"], r["target"])] = r  # last wins
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exp026", type=Path, required=True)
    a = p.parse_args()
    new = load(a.out / "part_b" / "rows.jsonl")
    old = load(a.exp026 / "rows.jsonl", split=None)

    def row(lm, cap, cond, kind, t):
        return new.get((lm, cap, cond, kind, t)) or old.get((lm, cap, cond, kind, t))

    lms = sorted({k[0] for k in new})
    plan = {
        "orig": [("intact", "intact"), ("wshuf0", "intact"), ("nofunc", "nofunc"), ("nofunc_wshuf0", "nofunc")],
        "gemini": [("intact", "intact"), ("wshuf0", "intact"), ("nofunc", "nofunc"), ("nofunc_wshuf0", "nofunc")],
        "gemrel": [("intact", "intact"), ("wshuf0", "intact")],
    }
    res = {}
    lines = [
        "# exp-032 Part B: word-level shuffles (WIT-10k)",
        "",
        "Calibrated scores, mean over 2 LLMs x 2 ViTs (DINOv2, CLIP); per-pair values in `part_b/summary.json`.",
        "`best`: each condition's best (LM, ViT) layer, as the paper's Table; `fixed`: intact's best layer for every condition.",
        "Words: TF-IDF of the same words (a word shuffle keeps the bag of words). Seed 0; all images.",
        "",
    ]
    for cap, conds in plan.items():
        lines += [f"## {cap}", "", "| condition | measure | words | LLM best | LLM fixed | pairs LLM best > words |", "|---|---|---|---|---|---|"]
        for cond, base in conds:
            for m in MEASURES:
                vals = []
                for lm in lms:
                    for t in TARGETS:
                        r = row(lm, cap, cond, "lm", t)
                        ri = row(lm, cap, "intact", "lm", t)
                        fl = row(lm, cap, base, "floor", t)
                        if r is None or ri is None or fl is None:
                            continue
                        g, gi = grid(r, m), grid(ri, m)
                        fix = np.unravel_index(np.nanargmax(gi), gi.shape)
                        vals.append(
                            {"lm": lm, "target": t, "best": float(np.nanmax(g)), "fixed": float(g[fix]),
                             "fixed_layer": [int(fix[0]), int(fix[1])], "words": float(np.nanmax(grid(fl, m)))}
                        )  # fmt: skip
                if not vals:
                    continue
                res[f"{cap}/{cond}/{m}"] = vals
                mean = {k: float(np.mean([v[k] for v in vals])) for k in ("best", "fixed", "words")}
                wins = sum(v["best"] > v["words"] for v in vals)
                lines.append(
                    f"| {cond} | {MEASURES[m]} | {mean['words']:.3f} | {mean['best']:.3f} | {mean['fixed']:.3f} | {wins}/{len(vals)} |"
                )
        lines.append("")
    # exp-033 gate: intact vs word-shuffled on Gemini-rel, mutual 10-NN
    gate = []
    for lm in lms:
        for t in TARGETS:
            i, s = res.get("gemrel/intact/k10", []), res.get("gemrel/wshuf0/k10", [])
            vi = next((v for v in i if v["lm"] == lm and v["target"] == t), None)
            vs = next((v for v in s if v["lm"] == lm and v["target"] == t), None)
            if vi and vs:
                gate.append({"lm": lm, "target": t, "intact": vi["fixed"], "wshuf0": vs["fixed"], "gap": vi["fixed"] - vs["fixed"]})
    if gate:
        g = float(np.mean([x["gap"] for x in gate]))
        lines += [
            "## exp-033 gate (Gemini-rel, mutual 10-NN, fixed layer)",
            "",
            "| LLM | ViT | intact | word-shuffled | gap |",
            "|---|---|---|---|---|",
            *[f"| {SHORT.get(x['lm'], x['lm'])} | {x['target']} | {x['intact']:.3f} | {x['wshuf0']:.3f} | {x['gap']:.3f} |" for x in gate],
            "",
            f"Mean gap {g:.3f}; the rule fixed in exp-033's README needs at least 0.02: **{'passes' if g >= 0.02 else 'fails'}**.",
            "",
        ]
    (a.out / "part_b" / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (a.out / "part_b" / "summary.json").write_text(json.dumps({"rows": res, "gate": gate}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
