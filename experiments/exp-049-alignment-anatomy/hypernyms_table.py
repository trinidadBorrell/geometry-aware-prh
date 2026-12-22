"""exp-049 stage 5 summary: WordNet bags against E1's word counts, tfidf_wt and ten LLMs (calibrated alignment).

    uv run python experiments/exp-049-alignment-anatomy/hypernyms_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats as Fe  # noqa: E402

OUT = Fe.RES / "exp-049-alignment-anatomy" / "hypernyms"
METRICS = ["knn10", "knn100", "cka"]


def e1_cal(row: dict, m: str) -> float:
    if m == "cka":
        return max(max(r) for r in row["cka"]) - float(np.mean(row["cka_nullmax"]))
    k = m[3:]
    return max(max(r) for r in row["knn"][k]) - float(np.mean(row[f"knn{k}_nullmax"]))


def main() -> None:
    s = json.loads((OUT / "scores.json").read_text())
    sc, info = s["scores"], s["info"]
    rows = Fe.e1_rows()
    llms = sorted({r[: -len("/intact")] for r, _ in rows if r.endswith("/intact")})
    order = ["counts", "counts+wnlemma", "counts+wn0", "counts+wn1", "counts+wn2", "counts+wn3", "counts+wnall",
             "tfidf_wt", "tfidf_wt+wnlemma", "tfidf_wt+wn0", "tfidf_wt+wn1", "tfidf_wt+wn2", "tfidf_wt+wn3",
             "tfidf_wt+wnall"]  # fmt: skip
    order = [o for o in order if o in sc]
    out = {}
    for vset, vis in (("no-caption mean", Fe.NOCAP), ("dinov2g", ["dinov2g"]), ("cliph", ["cliph"])):
        lines = [f"### {vset}", "", "| representation | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
        for o in order:
            vals = [np.mean([sc[o][v][m] for v in vis]) for m in METRICS]
            out.setdefault(vset, {})[o] = vals
            lines.append(f"| {o} | " + " | ".join(f"{x:.4f}" for x in vals) + " |")
        for rung in ("counts", "tfidf_wt", "glove_wt", "wiki300_wt", "web300_wt"):
            vals = [np.mean([e1_cal(rows[rung, v], m) for v in vis]) for m in METRICS]
            lines.append(f"| E1 {rung} | " + " | ".join(f"{x:.4f}" for x in vals) + " |")
        per = np.array([[np.mean([e1_cal(rows[f"{r}/intact", v], m) for v in vis]) for m in METRICS] for r in llms])
        out[vset]["LLM median"] = np.median(per, 0).tolist()
        lines.append("| E1 LLMs, median (min..max) | " + " | ".join(
            f"{np.median(per[:, j]):.4f} ({per[:, j].min():.4f}..{per[:, j].max():.4f})" for j in range(len(METRICS))) + " |")  # fmt: skip
        for o in ("counts+wn2", "tfidf_wt+wn3", "tfidf_wt+wnall"):
            if o in sc:
                mine = np.array([np.mean([sc[o][v][m] for v in vis]) for m in METRICS])
                lines.append(f"| LLMs above {o} | " + " | ".join(f"{int((per[:, j] > mine[j]).sum())}/10" for j in range(len(METRICS))) + " |")  # fmt: skip
        print("\n".join(lines) + "\n")
        out[vset]["_md"] = lines
    md = [f"Info: {json.dumps(info)}", ""] + [l for v in out.values() for l in v["_md"] + [""]]  # noqa: E741
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
