"""exp-055 (local): alignment, trend with capability and coverage against the permitted overlap, for the two long caption sets.

    uv run python experiments/exp-055-overlap-frontier/figure.py
Writes results/exp-055-overlap-frontier/frontier.{pdf,png}. Colours and fonts as in the paper's figures.
"""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/exp-055-overlap-frontier")
INK, GREY, BLUE, ORANGE, PURPLE = "#191919", "#777777", "#257de0", "#f47230", "#6a1b9a"
VECTORS = ["glove", "glove24", "fasttext", "wiki300", "web300"]
CORE = ["bigscience/bloomz-1b7", "bigscience/bloomz-7b1", "openlm-research/open_llama_3b", "openlm-research/open_llama_7b", "unsloth/Llama-3.2-3B",
        "NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "unsloth/gemma-2-2b", "unsloth/gemma-2-9b"]  # fmt: skip
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": GREY})  # fmt: skip


def main(k: int = 10, g: str = "mean4") -> None:
    D = json.loads((OUT / "analysis.json").read_text())
    sets = [("docci/dfull", "DOCCI"), ("wit/gfull", "Wikipedia, long")]
    fig, axes = plt.subplots(3, 2, figsize=(5.6, 4.7), sharex="col", gridspec_kw={"height_ratios": [2.3, 1.1, 1]})
    for (s, title), (top, mid, low) in zip(sets, axes.T, strict=True):
        conds = sorted((c for c in D["conditions"] if c.startswith(f"{s}|tau")), key=lambda c: D["conditions"][c]["tau"])
        tau = np.array([D["conditions"][c]["tau"] for c in conds])
        lev = [D["levels"][f"{c}|{k}|{g}"] for c in conds] + [D["levels"][f"{s}|free|{k}|{g}"]]
        end = tau[-1] + 1.6 * (tau[-1] - tau[-2])  # no limit: a separate point behind a gap
        x = np.append(tau, end)

        def line(ax, y, col, label=None, band=None, x=x, **kw):
            y = np.asarray(y)
            if band is not None:
                lo, hi = np.asarray(band[0]), np.asarray(band[1])
                ax.fill_between(x[:-1], lo[:-1], hi[:-1], color=col, alpha=.15, lw=0)
                ax.vlines(x[-1], lo[-1], hi[-1], color=col, alpha=.25, lw=4)
            ax.plot(x[:-1], y[:-1], color=col, label=label, **{"lw": 1.3, "marker": "o", "ms": 2.8, **kw})
            ax.plot(x[-1:], y[-1:], color=col, **{"marker": "o", "ms": 2.8, **kw})

        llm = np.array([[e["llm"][m] for m in CORE] for e in lev])
        line(top, llm.mean(1), BLUE, "LLMs", (llm.min(1), llm.max(1)))
        free = [D["levels"].get(f"{s}|free@{c.split('|')[1]}|{k}|{g}", lev[-1])["llm10"] for c in conds]
        top.plot(tau, free, color=BLUE, lw=1, ls="--", label="LLMs, same captions, any candidate")
        vec = np.array([[e[f"{w}_mean"] for w in VECTORS] for e in lev])
        line(top, [e["vectors_mean"] for e in lev], ORANGE, "word vectors", (vec.min(1), vec.max(1)), marker="s")
        line(top, [e["tfidf"] for e in lev], INK, "TF-IDF", marker="^", ls="--")
        line(top, [e["overlap"] for e in lev], PURPLE, "the overlap $J$ itself", marker="D", ls=":")
        line(top, [e["counts"] for e in lev], GREY, "word counts", marker="v")
        top.axhline(0, color=GREY, lw=.5)
        top.set_title(title)
        t = [D["trend"][f"{c}|{k}|{g}"] for c in conds] + [D["trend"][f"{s}|free|{k}|{g}"]]
        line(mid, [q["slope"] for q in t], BLUE, band=([q["ci"][0] for q in t], [q["ci"][1] for q in t]))
        mid.axhline(0, color=GREY, lw=.5)
        mid.set_ylim(bottom=min(-.01, mid.get_ylim()[0]))
        need = np.array(D["need"][f"{s}|wikitext"])
        fine = np.linspace(tau[0] * .6, tau[-1] * 1.08, 400)
        low.plot(fine, 100 * np.searchsorted(need, fine, side="right") / len(need), color=INK, lw=1.2)
        low.plot(end, 100, "o", color=INK, ms=2.8)
        for i, c in enumerate(conds):
            y = 100 * D["conditions"][c]["coverage"]
            low.plot(tau[i], y, "o", color=INK, ms=2.8)
        low.set_ylim(-4, 110)
        step = conds if len(conds) < 6 else [c for i, c in enumerate(conds) if i in (0, 2, 5, 6, 7)]
        for c in [*step, f"{s}|free"]:
            e = D["conditions"][c]
            low.annotate(f"{e['shared'][1]:.0f}", (end if c.endswith("free") else e["tau"], -.62), xycoords=("data", "axes fraction"), ha="center", fontsize=6.5, color=INK, annotation_clip=False)
        ticks = [D["conditions"][c]["tau"] for c in step]
        low.set_xticks([*ticks, end], [*(f"{v:.2f}".lstrip("0") for v in ticks), "none"])
        low.set_xlabel("limit on overlap $\\tau$", labelpad=1)
    axes[2, 0].annotate("shared words", (-.02, -.62), xycoords="axes fraction", ha="right", fontsize=6.5, color=INK, annotation_clip=False)
    for ax, lab in zip(axes[:, 0], ("calibrated alignment", "slope on\nHellaSwag", "captions with\n1,000 cand. (%)"), strict=True):
        ax.set_ylabel(lab)
    fig.align_ylabels(axes[:, 0])
    h, n = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(h_pad=.5, w_pad=1)
    fig.legend(h, n, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.53, .995), handlelength=2.4, columnspacing=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"frontier.{ext}", dpi=220, bbox_inches="tight", pad_inches=.03)


if __name__ == "__main__":
    main()
