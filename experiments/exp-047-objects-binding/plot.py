"""exp-047 figure from results.json: what a wrong word costs (left), what each word class carries (right).

uv run python experiments/exp-047-objects-binding/plot.py --dir results/exp-047-objects-binding
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, GREY, BLUE, ORANGE = "#191919", "#777777", "#257de0", "#f47230"
STYLE = {"LLMs": (BLUE, "o"), "word vectors": (ORANGE, "s"), "TF-IDF": (INK, "D"), "word counts": (GREY, "^")}
EDITS = [("replace_obj", "wrong object"), ("replace_att", "wrong attribute"), ("replace_rel", "wrong relation"), ("swap_att", "attributes swapped"), ("swap_obj", "roles swapped")]
CLASSES = [("intact", "full caption"), ("nouns", "only nouns"), ("nouns_att", "nouns + attributes"), ("nouns_rel", "nouns + verbs, prep."), ("no_att", "no attributes"),
           ("no_rel", "no verbs, prep."), ("no_nouns", "no nouns")]  # fmt: skip
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7.5, "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", type=Path, required=True)
    d = p.parse_args().dir
    r = json.loads((d / "results.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    off = dict(zip(STYLE, np.linspace(-0.27, 0.27, 4), strict=True))
    rows = [(n, r["A"]["loss"][f"dinov2g|k10|all items|N|{c}"]) for c, n in EDITS] + [("another person's\ntrue caption", r["A"]["another_person"])]
    for y, (_, x) in enumerate(rows):
        for g, (c, m) in STYLE.items():
            a.plot([x[g]["lo"], x[g]["hi"]], [y + off[g]] * 2, color=c, lw=1.2, solid_capstyle="round")
            a.plot(x[g]["mean"], y + off[g], m, color=c, ms=4.5, mec="white", mew=0.6, label=g if y == 0 else None)
    a.axvline(0, color=GREY, lw=0.6, zorder=0)
    a.axhline(4.5, color="#cccccc", lw=0.6, ls=":")
    a.set(yticks=range(len(rows)), yticklabels=[n for n, _ in rows], ylim=(5.6, -0.6), xlabel="loss in mutual $k$-NN ($k=10$)")
    a.set_title("(a) Changing the caption (SugarCrepe++)", loc="left")
    for y, (c, _) in enumerate(CLASSES):
        x = r["C"]["level"][f"dinov2g|{c}"]
        for g, (col, m) in STYLE.items():
            b.plot([x[g]["lo"], x[g]["hi"]], [y + off[g]] * 2, color=col, lw=1.2, solid_capstyle="round")
            b.plot(x[g]["mean"], y + off[g], m, color=col, ms=4.5, mec="white", mew=0.6)
        if x["LLMs"]["random"] is not None:
            b.plot([x["LLMs"]["random"]] * 2, [y - 0.4, y + 0.4], color=BLUE, lw=1, ls=(0, (2, 1.5)), label="as many random words (LLMs)" if y == 1 else None)
    b.set(yticks=range(len(CLASSES)), yticklabels=[n for _, n in CLASSES], ylim=(len(CLASSES) - 0.4, -0.6), xlim=(0, None), xlabel="calibrated alignment (mutual $k$-NN, $k=10$)")
    b.set_title("(b) Keeping or removing word classes (COCO)", loc="left")
    h = [*a.get_legend_handles_labels()[0], *b.get_legend_handles_labels()[0]]
    fig.legend(h, [x.get_label() for x in h], ncol=5, loc="lower center", frameon=False, handletextpad=0.4, columnspacing=1.4)
    for ax in (a, b):
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    for e in ("pdf", "png"):
        fig.savefig(d / f"figure.{e}", dpi=220)


if __name__ == "__main__":
    main()
