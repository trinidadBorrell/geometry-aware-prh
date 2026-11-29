"""exp-032 Part A analysis: n-gram baselines against word counts, static word vectors and LLMs.

Joins exp-032 rows (n-gram kernels) with exp-029 rows (TF-IDF floors F, static word vectors from
general text, the 4 LLMs), which were scored on the same images and halves. Each family's
configuration (and each LLM's cell) is chosen on one half and scored on the other, in both directions
(A -> B and B -> A). Tables give the mean of the two and both values. Levels only: no ratios, no
subtraction of scores.

    uv run python experiments/exp-032-ngram-graded-order/analyze_a.py --out results/exp-032-ngram-graded-order
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MEAS = {"10": "k = 10", "100": "k = 100", "1000": "k = 1000", "cka": "CKA"}
STATIC = ("Wweb-1x", "Wweb-10x", "Wwiki-1x", "Wwiki-10x")
FAMILIES = {  # label, colour
    "F": ("Word counts (TF-IDF, exp-029 floor)", "#8c8c8c"),
    "Un": ("Word unigrams (grid)", "#b5b5b5"),
    "N2": ("1-2-grams", "#7fb3e8"),
    "N3": ("1-3-grams", "#2a78d6"),
    "N2c": ("Content-word bigrams only", "#9ad1bf"),
    "static": ("Static word vectors, general text", "#eb6834"),
    "SV+N2": ("Static vectors + 1-2-grams", "#8a63d2"),
    "LLM": ("LLMs (mean of 4)", "#1f1f1f"),
}


def grid(r: dict, m: str) -> np.ndarray:
    if m == "cka":
        return np.array(r["cka"]) - np.array(r["cka_mu0"])
    k = str(int(m) * r["n"] // 10240)
    return np.array(r["knn"][k]) - r["knn_mu0"][k]


def family(r: dict) -> str | None:
    if r["kind"] == "llm":
        return "LLM"
    s = r["set"]
    head = s.split("__")[0]
    if head in ("Un", "N2", "N3", "N2c", "SV+N2", "F"):
        return head
    return "static" if head in STATIC else None


def pick(sel: dict, ev: dict, names: list[str], m: str) -> float:
    """Choose (set, cell) on `sel`, return its value on `ev`."""
    best, choice = -np.inf, None
    for n in names:
        g = grid(sel[n], m)
        i = np.unravel_index(np.argmax(g), g.shape)
        if g[i] > best:
            best, choice = g[i], (n, i)
    n, i = choice
    return float(grid(ev[n], m)[i])


def levels(rows: list[dict]) -> dict:
    """{(cap, target): {family: {m: (mean, a_to_b, b_to_a)}}}."""
    by = defaultdict(dict)
    for r in rows:
        if r["split"] in ("A", "B"):
            by[(r["split"], r["target"], r["caption"])][r["set"]] = r
    out = {}
    for (split, t, c), _ in by.items():
        if split != "A":
            continue
        a, b = by[("A", t, c)], by[("B", t, c)]
        groups = defaultdict(list)
        for n, r in a.items():
            f = family(r)
            if f and n in b:
                groups[f].append(n)
        res = {}
        for f, names in groups.items():
            res[f] = {}
            for m in MEAS:
                if f == "LLM":  # each LLM chosen separately, then averaged
                    ab = float(np.mean([pick(a, b, [n], m) for n in names]))
                    ba = float(np.mean([pick(b, a, [n], m) for n in names]))
                else:
                    ab, ba = pick(a, b, names, m), pick(b, a, names, m)
                res[f][m] = ((ab + ba) / 2, ab, ba)
        out[(c, t)] = res
    return out


def verdicts(lv: dict) -> list[str]:
    lines = ["", "## Predictions (mean of A->B and B->A; both directions must agree)", ""]
    lines += ["| | Test | Result | Verdict |", "|---|---|---|---|"]
    for t in ("dino", "clip"):
        d = lv[("orig", t)]
        ng = max(("N2", "N3"), key=lambda f: d[f]["10"][0])
        ok1 = all(d[ng]["10"][i] > d["Un"]["10"][i] for i in (1, 2))
        lines.append(
            f"| Q1 ({t}) | original, k = 10: best of N2/N3 beats unigrams | {ng} {d[ng]['10'][0]:.3f} vs Un {d['Un']['10'][0]:.3f} | {'holds' if ok1 else 'fails'} |"
        )
        ok2 = all(d["SV+N2"]["10"][i] < d["LLM"]["10"][i] for i in (1, 2))
        lines.append(
            f"| Q2 ({t}) | original, k = 10: SV+N2 below the LLMs | {d['SV+N2']['10'][0]:.3f} vs {d['LLM']['10'][0]:.3f} | {'holds' if ok2 else 'fails'} |"
        )
        g = lv[("gemini", t)]
        gain = {m: max(g["N2"][m][0], g["N3"][m][0]) - g["Un"][m][0] for m in MEAS}
        ok4 = all(v < 0.01 for v in gain.values())
        lines.append(
            f"| Q4 ({t}) | Gemini: n-grams add < 0.01 over unigrams at every scale | "
            + ", ".join(f"{m} {v:+.3f}" for m, v in gain.items())
            + f" | {'holds' if ok4 else 'fails'} |"
        )
    return lines


def tables(lv: dict) -> list[str]:
    lines = [
        "# exp-032 Part A: n-gram baselines",
        "",
        "Calibrated score; configuration chosen on one half, scored on the other. Cells: mean of the "
        "two directions (A->B / B->A).",
    ]
    for (c, t), d in sorted(lv.items()):
        lines += [f"\n### {c} captions, {t}\n", "| Family | " + " | ".join(MEAS.values()) + " |"]
        lines.append("|---|" + "---:|" * len(MEAS))
        for f in FAMILIES:
            if f not in d:
                continue
            cells = [f"{d[f][m][0]:.3f} ({d[f][m][1]:.3f} / {d[f][m][2]:.3f})" for m in MEAS]
            lines.append(f"| {FAMILIES[f][0]} | " + " | ".join(cells) + " |")
    return lines


def figure(lv: dict, path: Path) -> None:
    cols = [(c, t) for c in ("orig", "gemini") for t in ("dino", "clip")]
    fig, axes = plt.subplots(len(MEAS), len(cols), figsize=(14, 9), squeeze=False)
    fams = [f for f in FAMILIES if f != "Un"]
    for i, m in enumerate(MEAS):
        for j, (c, t) in enumerate(cols):
            ax = axes[i, j]
            d = lv[(c, t)]
            for x, f in enumerate(fams):
                mean, ab, ba = d[f][m]
                ax.bar(x, mean, color=FAMILIES[f][1], width=0.8, label=FAMILIES[f][0])
                ax.errorbar(
                    x,
                    mean,
                    yerr=[[mean - min(ab, ba)], [max(ab, ba) - mean]],
                    color="#333",
                    lw=1,
                    capsize=2,
                )
            ax.set_xticks([])
            ax.spines[["top", "right"]].set_visible(False)
            lo = min(min(d[f][m][1:]) for f in fams)
            ax.set_ylim(bottom=min(0, lo))
            if i == 0:
                ax.set_title(
                    f"{'original' if c == 'orig' else 'Gemini'} captions, {'DINOv2' if t == 'dino' else 'CLIP'}",
                    fontsize=9,
                    loc="left",
                )
            if j == 0:
                ax.set_ylabel(f"{MEAS[m]}\ncalibrated score", fontsize=8)
            ax.tick_params(labelsize=7)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        "Text representations without and with an LM (configuration chosen on the other half; bar: mean of both directions, whiskers: the two directions).",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=180)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r29", type=Path, default=Path("results/exp-029-ood-word-vectors/rows.jsonl"))
    a = p.parse_args()
    rows = [json.loads(x) for x in (a.out / "rows.jsonl").read_text().splitlines()]
    rows += [
        r
        for r in map(json.loads, a.r29.read_text().splitlines())
        if r["kind"] == "llm" or family(r) in ("F", "static")
    ]
    lv = levels(rows)
    (a.out / "summary_a.md").write_text(
        "\n".join(tables(lv) + verdicts(lv)) + "\n", encoding="utf-8"
    )
    figure(lv, a.out / "fig_ngram_ladder")
    print("\n".join(tables(lv) + verdicts(lv)))


if __name__ == "__main__":
    main()
