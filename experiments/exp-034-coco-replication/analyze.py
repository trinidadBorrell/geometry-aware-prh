"""exp-034: summaries of the COCO ladder (A), the input edits (B) and the two-caption check (D).

Every value is a calibrated score (score minus the exact null of random pairing).
- Ladder: for each rung, the configuration and (text layer, ViT layer) are chosen on half A and read
  on half B, and the reverse; the table gives the mean of the two held-out values.
- Edits: each condition's best (LM layer, ViT layer) on all 5000 images (exp-032 B's `best` rule);
  the word baseline is TF-IDF of the same words at its best ViT layer.
- Two captions: mutual 10-NN and CKA between a representation of caption 1 and of caption 2 of the
  same images, best configuration and layer (in-sample; read for the ordering of rungs).
The PRH-protocol part (C) is summarised by exp-031's analyze.py run on `<out>/prh`.

    uv run python experiments/exp-034-coco-replication/analyze.py --out results/exp-034-coco-replication
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MEASURES = {"k10": "mutual kNN, k = 10", "k100": "mutual kNN, k = 100", "cka": "linear CKA"}
TARGETS = ("dino", "clip")
SHORT = {
    "bigscience/bloomz-1b7": "BLOOMZ-1b7", "bigscience/bloomz-7b1": "BLOOMZ-7b1",
    "openlm-research/open_llama_7b": "OpenLLaMA-7B", "huggyllama/llama-13b": "LLaMA-13B",
    "NousResearch/Meta-Llama-3.1-8B": "Llama-3.1-8B", "Qwen/Qwen2.5-7B": "Qwen2.5-7B",
}  # fmt: skip
RUNGS = {"tfidf": "TF-IDF words", "ngram": "TF-IDF 1-2-grams", "static": "general-text word vectors",
         "same": "COCO-fitted word vectors"}  # fmt: skip
EDITS = [
    ("intact", "intact"), ("words shuffled", "wshuf"), ("function words removed", "nofunc"),
    ("  same count, random words removed", "ctrl_nofunc"), ("function words removed, shuffled", "nofunc_wshuf"),
    ("nouns removed", "nonouns"), ("  same count, random words removed", "ctrl_nonouns"),
    ("nouns only", "nouns"), ("  same count, random words kept", "ctrl_nouns"),
]  # fmt: skip


def grid(r: dict, m: str) -> np.ndarray:
    if m == "cka":
        return np.array(r["cka"]) - np.array(r["cka_mu0"])
    return np.array(r["knn"][m[1:]]) - r["knn_mu0"][m[1:]]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def ladder(out: Path) -> list[str]:
    rows = read(out / "ladder" / "rows.jsonl")
    by = defaultdict(dict)  # (caption, rung, target, split) -> config -> row
    for r in rows:
        by[(r["caption"], r["rung"], r["target"], r["split"])][r["config"]] = r
    rungs = list(RUNGS) + [m for m in SHORT if any(k[1] == m for k in by)]
    lines = ["## A. Representation ladder (COCO-5k, held-out selection)", "",
             "Configuration and layer pair chosen on one half of the images, read on the other; mean of the two directions.", ""]  # fmt: skip
    for cap in ("caption", "caption_2"):
        head = "| rung | " + " | ".join(f"{t} {m}" for m in MEASURES for t in TARGETS) + " |"
        lines += [f"### {'caption 1' if cap == 'caption' else 'caption 2'}", "", head,
                  "|---|" + "---|" * (len(MEASURES) * len(TARGETS))]  # fmt: skip
        for rung in rungs:
            vals = []
            for m in MEASURES:
                for t in TARGETS:
                    held = []
                    for sel, ev in (("A", "B"), ("B", "A")):
                        cs, ce = by.get((cap, rung, t, sel)), by.get((cap, rung, t, ev))
                        if not cs:
                            continue
                        cfg, idx = max(((c, np.unravel_index(np.argmax(grid(r, m)), grid(r, m).shape))
                                        for c, r in cs.items()), key=lambda ci: grid(cs[ci[0]], m)[ci[1]])  # fmt: skip
                        held.append(grid(ce[cfg], m)[idx])
                    vals.append(f"{np.mean(held):.3f}" if held else "-")
            lines.append(f"| {RUNGS.get(rung, SHORT.get(rung, rung))} | " + " | ".join(vals) + " |")
        lines.append("")
    return lines


def texttext(out: Path) -> list[str]:
    rows = read(out / "ladder" / "texttext.jsonl")
    best = defaultdict(lambda: {"k10": -1.0, "cka": -1.0})
    for r in rows:
        b = best[r["rung"]]
        b["k10"], b["cka"] = max(b["k10"], r["k10"]), max(b["cka"], r["cka"])
    lines = ["## D. Caption 1 vs caption 2 of the same images (COCO-5k, best configuration and layer)", "",
             "| rung | mutual 10-NN | linear CKA |", "|---|---|---|"]  # fmt: skip
    for rung in list(RUNGS) + list(SHORT):
        if rung in best:
            lines.append(f"| {RUNGS.get(rung, SHORT.get(rung, rung))} | {best[rung]['k10']:.3f} | {best[rung]['cka']:.3f} |")
    return lines + [""]


def edits(out: Path) -> list[str]:
    rows = read(out / "edits" / "rows.jsonl")
    lm, floor = defaultdict(list), {}
    for r in rows:
        cond = r["condition"]
        for s in ("_wshuf0", "_wshuf1"):
            cond = cond.replace(s, "_wshuf")
        cond = "wshuf" if cond in ("wshuf0", "wshuf1") else cond
        key = (r["lm"], cond, r["target"])
        if r["kind"] == "floor":
            floor[key] = r
        else:
            lm[key].append(r)
    lms = [m for m in SHORT if any(k[0] == m for k in lm)]
    lines = ["## B. Input edits (COCO-5k, 3 LLMs, best layer pair per condition)", "",
             "Shuffles are the mean of seeds 0 and 1. Words: TF-IDF of the same words (a shuffle keeps its base's words).", ""]  # fmt: skip
    for m in MEASURES:
        head = "| condition | " + " | ".join(f"{SHORT[x]} {t}" for x in lms for t in TARGETS) + " | words (mean) |"
        lines += [f"### {MEASURES[m]}", "", head, "|---|" + "---|" * (len(lms) * len(TARGETS) + 1)]
        for label, cond in EDITS:
            vals, words = [], []
            for x in lms:
                for t in TARGETS:
                    rs = lm.get((x, cond, t), [])
                    vals.append(f"{np.mean([grid(r, m).max() for r in rs]):.3f}" if rs else "-")
                    base = cond.replace("_wshuf", "").replace("wshuf", "intact")
                    if (x, base, t) in floor:
                        words.append(grid(floor[(x, base, t)], m).max())
            lines.append(f"| {label} | " + " | ".join(vals) + f" | {np.mean(words):.3f} |" if words else " | - |")
        lines.append("")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    lines = ["# exp-034 summary: COCO val2017", "", "Calibrated scores (score minus the null mean of random pairing).", ""]
    lines += ladder(a.out) + texttext(a.out) + edits(a.out)
    (a.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
