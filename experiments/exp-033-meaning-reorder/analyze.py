"""exp-033 analysis: tables of the SugarCrepe++ ladder from `bootstrap.jsonl`.

Per set, rung, ViT and measure: calibrated scores of P1, P2, N, S at the cell chosen on the mean
over conditions; paired contrasts P1 - P2, P1 - N, P1 - S and P2 - N with 95% CIs (estimate +/-
1.96 bootstrap SE); and how far each condition moves the representation's own caption geometry
(share of 10-NN captions kept vs P1). A contrast is marked * when its CI excludes 0.

    uv run python experiments/exp-033-meaning-reorder/analyze.py --out results/exp-033-meaning-reorder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNGS = {
    "tfidf": "TF-IDF words",
    "ngram": "TF-IDF 1-2-grams",
    "glove": "GloVe (TF-IDF-weighted)",
    "openlm-research/open_llama_7b": "OpenLLaMA-7B",
    "bigscience/bloomz-7b1": "BLOOMZ-7b1",
    "NousResearch/Meta-Llama-3.1-8B": "Llama-3.1-8B",
    "Qwen/Qwen2.5-7B": "Qwen2.5-7B",
    "unsloth/gemma-2-9b": "Gemma-2-9B",
}
SETS = ("swap_exact", "swap", "replace_rel", "replace_att", "replace_obj")
MEAS = {"k10": "mutual 10-NN", "k100": "mutual 100-NN", "cka": "linear CKA"}


def fmt(c: dict) -> str:
    star = "*" if c["ci"][0] > 0 or c["ci"][1] < 0 else ""
    return f"{c['est']:+.3f}{star} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    recs = [json.loads(x) for x in (a.out / "bootstrap.jsonl").read_text().splitlines()]
    by = {(r["set"], r["rung"], r["target"], r["measure"]): r for r in recs}
    checks = json.loads((a.out / "checks.json").read_text()) if (a.out / "checks.json").exists() else {}
    lines = [
        "# exp-033: SugarCrepe++ through the representation ladder (COCO val2017)",
        "",
        "Calibrated scores at one (text layer, ViT layer) cell per rung, ViT and measure, chosen on the mean "
        "over P1, P2, N, S. Contrasts: estimate [95% CI, estimate +/- 1.96 bootstrap SE, 1000 resamples]; "
        "* = CI excludes 0. `kept`: share of each caption's 10 nearest captions kept vs P1 in the rung's "
        "own space (P2 / N / S).",
        "",
        f"Checks: {json.dumps(checks)}",
        "",
    ]
    for s in SETS:
        rows = [r for r in recs if r["set"] == s]
        if not rows:
            continue
        lines += [f"## {s} (n = {rows[0]['n']})", ""]
        for m, mname in MEAS.items():
            lines += [
                f"### {mname}",
                "",
                "| rung | ViT | P1 | P2 | N | S | P1 - N | P1 - P2 | P2 - N | P1 - S | kept P2 / N / S |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            for rung, rname in RUNGS.items():
                for t in ("dino", "clip"):
                    r = by.get((s, rung, t, m))
                    if r is None:
                        continue
                    v, g = r["value"], r["geometry_kept_vs_P1"]
                    lines.append(
                        f"| {rname} | {t} | {v['P1']:.3f} | {v['P2']:.3f} | {v['N']:.3f} | {v['S']:.3f} | "
                        f"{fmt(r['P1-N'])} | {fmt(r['P1-P2'])} | {fmt(r['P2-N'])} | {fmt(r['P1-S'])} | "
                        f"{g['P2']:.2f} / {g['N']:.2f} / {g['S']:.2f} |"
                    )
            lines.append("")
    (a.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
