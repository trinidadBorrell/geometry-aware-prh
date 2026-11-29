"""exp-032 Part C pilot: alignment along the vision model's depth, for text representations of
increasing richness, from stored rows (no new compute).

Ladder (exp-029 rows, n = 10240 split in halves A / B):
- word counts: best TF-IDF variant (family F);
- static word vectors from general text (C4 / Wikipedia, 1x / 10x, all dimensions);
- word vectors from 20k other captions of the same kind (whole caption or +-5 window);
- LLMs: the 4 exp-016 LLMs, each at one LLM layer.
Each family's configuration (and each LLM's layer) is chosen on half A by its best-ViT-layer
calibrated score; its profile over the 7 ViT layers is then read on half B. Calibrated score = score - exact null.

Order and word classes (exp-026 rows, 2 LLMs, all images, no halves; layer chosen in sample):
intact vs shuffled LLM input against the intact TF-IDF floor, and the TF-IDF floors of nouns only
vs everything but nouns (Gemini captions).

    uv run python experiments/exp-032-ngram-graded-order/pilot_vit_depth.py --out results/exp-032-ngram-graded-order
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MEASURES = {"10": "Mutual kNN, k = 10", "1000": "Mutual kNN, k = 1000", "cka": "Linear CKA"}
TARGETS = {"dino": "DINOv2", "clip": "CLIP"}
CAPTIONS = {"orig": "original captions", "gemini": "Gemini captions"}
RUNGS = {
    "F": ("Word counts (TF-IDF)", "#8c8c8c"),
    "static": ("Static word vectors, general text", "#2a78d6"),
    "same": ("Word vectors, same-source captions", "#eb6834"),
    "LLM": ("LLMs (4)", "#1f1f1f"),
}
STATIC = ("Wweb-1x", "Wweb-10x", "Wwiki-1x", "Wwiki-10x")
SAME = ("Wsame-doc", "Wsame-win")


def excess29(r: dict, m: str) -> np.ndarray:
    """exp-029 row -> [n_vit, n_b] calibrated score."""
    if m == "cka":
        return np.array(r["cka"]) - np.array(r["cka_mu0"])
    k = str(int(m) * r["n"] // 10240)  # halves store k / 2, so k / n matches the full set
    return np.array(r["knn"][k]) - r["knn_mu0"][k]


def family(r: dict) -> str | None:
    if r["kind"] == "llm":
        return "LLM"
    s = r["set"]
    if s.startswith("F__"):
        return "F"
    fit = s.split("__")[0]
    return "static" if fit in STATIC else "same" if fit in SAME else None


def ladder(rows: list[dict]) -> dict:
    """{(cap, target, m): {rung: [profile over ViT layers, one per model]}} on half B."""
    by = defaultdict(dict)
    for r in rows:
        if r["split"] in ("A", "B"):
            by[(r["split"], r["target"], r["caption"])][r["set"]] = r
    out = {}
    for (split, target, cap), _ in by.items():
        if split != "A":
            continue
        a, b = by[("A", target, cap)], by[("B", target, cap)]
        for m in MEASURES:
            prof = defaultdict(list)
            groups = defaultdict(list)
            for name, r in a.items():
                f = family(r)
                if f:
                    groups[f].append(name)
            for f, names in groups.items():
                if f == "LLM":  # each LLM separately: its layer chosen on half A
                    for n in names:
                        col = int(excess29(a[n], m).max(0).argmax())
                        prof[f].append(excess29(b[n], m)[:, col])
                else:  # the family's configuration chosen on half A
                    best = max(names, key=lambda n: excess29(a[n], m).max())
                    prof[f].append(excess29(b[best], m)[:, 0])
            out[(cap, target, m)] = {f: np.array(v) for f, v in prof.items()}
    return out


def excess26(r: dict, m: str) -> np.ndarray:
    """exp-026 row -> [n_lm, n_vit] calibrated score."""
    if m == "cka":
        return np.array(r["cka"]) - np.array(r["cka_mu0"])
    return np.array(r["knn"][m]) - r["knn_mu0"][m]


def order_and_classes(rows: list[dict]) -> dict:
    """{(cap, target, m): {series: [profile over ViT layers per LLM]}} from exp-026 rows."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["condition"] not in ("intact", "shuffled", "nouns", "nonouns"):
            continue
        for m in MEASURES:
            e = excess26(r, m)
            key = (r["caption"], r["target"], m)
            if r["kind"] == "lm" and r["condition"] in ("intact", "shuffled"):
                row = int(e.max(1).argmax())  # LM layer chosen in sample
                out[key][f"LLM, {r['condition']}"].append(e[row])
            elif r["kind"] == "floor":
                out[key][f"TF-IDF, {r['condition']}"].append(e.max(0))
    return out


def depth(n: int) -> np.ndarray:
    return np.linspace(0, 1, n)


def plot(data: dict, series: dict, path: Path, title: str, caps=CAPTIONS) -> list[list]:
    cols = [(c, t) for c in caps for t in TARGETS]
    fig, axes = plt.subplots(
        len(MEASURES), len(cols), figsize=(3.3 * len(cols), 7.6), squeeze=False
    )
    csvrows = []
    for i, m in enumerate(MEASURES):
        for j, (c, t) in enumerate(cols):
            ax = axes[i, j]
            for key, (label, color, ls) in series.items():
                if key not in data.get((c, t, m), {}):
                    continue
                y = np.asarray(data[(c, t, m)][key])
                x = depth(y.shape[1])
                if len(y) > 1:
                    ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15, lw=0)
                ax.plot(x, y.mean(0), color=color, ls=ls, lw=1.8, marker="o", ms=3, label=label)
                csvrows += [
                    [c, t, m, label, float(d), float(v)] for d, v in zip(x, y.mean(0), strict=True)
                ]
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"{caps[c]}, {TARGETS[t]}", fontsize=9, loc="left")
            if j == 0:
                ax.set_ylabel(f"{MEASURES[m]}\ncalibrated score", fontsize=8)
            if i == len(MEASURES) - 1:
                ax.set_xlabel("ViT relative depth", fontsize=8)
            ax.tick_params(labelsize=7)
    handles = {}
    for ax in axes.flat:  # some series exist only in some panels
        for hh, ll in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(ll, hh)
    lab, h = list(handles), list(handles.values())
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=180)
    plt.close(fig)
    return csvrows


def summary(data: dict, keys: list[str]) -> list[str]:
    lines = []
    for (c, t, m), d in sorted(data.items()):
        present = [k for k in keys if k in d]
        if not present:
            continue
        means = {k: np.asarray(d[k]).mean(0) for k in present}
        n = len(next(iter(means.values())))
        ranks = []
        for layer in range(n):
            order = sorted(present, key=lambda k: -means[k][layer])
            ranks.append(" > ".join(order))
        peaks = {k: f"{depth(n)[int(np.argmax(v))]:.2f}" for k, v in means.items()}
        lines.append(f"\n### {c}, {t}, {m}\n")
        lines.append("| ViT depth | " + " | ".join(present) + " | order |")
        lines.append("|---|" + "---:|" * len(present) + "---|")
        for layer in range(n):
            vals = " | ".join(f"{means[k][layer]:.3f}" for k in present)
            lines.append(f"| {depth(n)[layer]:.2f} | {vals} | {ranks[layer]} |")
        lines.append("| peak depth | " + " | ".join(peaks[k] for k in present) + " | |")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r29", type=Path, default=Path("results/exp-029-ood-word-vectors/rows.jsonl"))
    p.add_argument("--r26", type=Path, default=Path("results/exp-026-word-masking/rows.jsonl"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    r29 = [json.loads(x) for x in a.r29.read_text().splitlines()]
    r26 = [json.loads(x) for x in a.r26.read_text().splitlines()]

    lad = ladder(r29)
    ser = {k: (lab, col, "-") for k, (lab, col) in RUNGS.items()}
    rows = plot(
        lad,
        ser,
        a.out / "fig_vit_depth_ladder",
        "Alignment along ViT depth, by text representation (half B; config chosen on half A). Band: min..max over 4 LLMs.",
    )
    oc = order_and_classes(r26)
    ser2 = {
        "TF-IDF, intact": ("Word counts (TF-IDF)", "#8c8c8c", "-"),
        "LLM, shuffled": ("LLMs, words shuffled", "#8a63d2", "-"),
        "LLM, intact": ("LLMs, intact", "#1f1f1f", "-"),
        "TF-IDF, nouns": ("TF-IDF, nouns only", "#1baf7a", "--"),
        "TF-IDF, nonouns": ("TF-IDF, no nouns", "#eb6834", "--"),
    }
    rows += plot(
        oc,
        ser2,
        a.out / "fig_vit_depth_order",
        "Alignment along ViT depth: word order and word classes (exp-026; 2 LLMs; band: min..max over LLMs).",
    )
    with (a.out / "vit_depth.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["caption", "target", "measure", "series", "vit_depth", "mean"])
        w.writerows(rows)
    lines = [
        "# exp-032 Part C pilot: alignment along ViT depth",
        "",
        "Mean calibrated score per ViT layer; order = ranking of representations at that layer.",
    ]
    lines += ["", "## Ladder (exp-029, half B)", *summary(lad, list(RUNGS))]
    lines += ["", "## Order and word classes (exp-026)", *summary(oc, list(ser2))]
    (a.out / "pilot_vit_depth.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
