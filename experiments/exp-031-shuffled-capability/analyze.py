"""exp-031: does the LLMs' alignment with vision models need word order, and what tracks capability?

Reads, under `--out`:
  - `reext/calibrated_pairs.jsonl`: intact captions, extracted on the same GPU as the shuffles
    (intact condition I); without it, the stored `prh_val_calibrated` rows are I;
  - `shufw<seed>/calibrated_pairs.jsonl`: word-shuffled captions (S0, S1);
  - `bench/*.json`: lm-evaluation-harness scores (`bench.py`, Koepke et al. 2026 settings), the
    capability axes. Without them only the capability-free readouts are written;
  - `extract.jsonl`: layer counts of LLMs outside PRH's pool.
`prh_val/cross_modal.json` gives PRH's LLM and ViT lists and layer counts.

Every score is a calibrated score: raw max over layer pairs minus the mean of the null of the max
(Gröger's Algorithm 2). G = I - S is the alignment that needs word order. It is a difference of
scores, read for its ranking and trend only: its level is not image-relevant order information
(the exp-030 toy shows I - S > 0 with none).

Writes `summary.md`, `trends.json` and `fig_trend.{png,pdf}` to `<out>`.

    uv run python experiments/exp-031-shuffled-capability/analyze.py --out <dir> \\
        --stored <prh_val> --stored-cal <prh_val_calibrated>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_LABEL = "WIT-1024"  # set from --label
MEASURES = {"mutual_knn_k10": "Mutual kNN, k = 10", "cka_lin": "Linear CKA"}
STORED_KEY = {"mutual_knn_k10": "mutual_knn", "cka_lin": "cka_lin"}  # prh_val_calibrated names
# Capability benchmarks (bench.py): task -> (label, transform of the harness score)
BENCHMARKS = {
    "hellaswag": ("HellaSwag, 0-shot acc", lambda x: x),
    "wikitext": ("WikiText, 0-shot 1 - bits per byte", lambda x: 1 - x),
    "arc_challenge": ("ARC-Challenge, 4-shot acc", lambda x: x),
    "logiqa2": ("LogiQA2, 5-shot acc", lambda x: x),
}
FAMILIES = [  # (name, model-id prefixes)
    ("BLOOMZ", ("bigscience/bloomz",)),
    ("OpenLLaMA", ("openlm-research/open_llama",)),
    ("LLaMA-1", ("huggyllama/llama",)),
    ("Llama-3", ("NousResearch/Meta-Llama-3", "unsloth/Llama-3", "meta-llama/")),
    ("Qwen2.5", ("Qwen/Qwen2.5",)),
    ("Gemma-2", ("unsloth/gemma-2", "google/gemma-2")),
]
MARKERS = {
    "BLOOMZ": "o",
    "OpenLLaMA": "s",
    "LLaMA-1": "D",
    "Llama-3": "^",
    "Qwen2.5": "v",
    "Gemma-2": "P",
}
COLORS = {"I": "#2a78d6", "S": "#eb6834", "G": "#2f9e5b"}
LABELS = {
    "I": "intact",
    "S0": "words shuffled (seed 0)",
    "S1": "words shuffled (seed 1)",
    "S": "words shuffled (mean of seeds)",
    "G": "order gain, intact - shuffled",
}

# Reading rules fixed in the README before the run (PRH's 10 LLMs). They were written for one
# capability axis; they are applied here to each benchmark.
P1_MAX_SHUF_RHO = 0.6
P2_MIN_WIN_SHARE = 160 / 170  # README: at least 160 of PRH's 170 pairs
P3_MAX_RHO_DIFF = 0.15


def family(model: str) -> str:
    for name, prefixes in FAMILIES:
        if model.startswith(prefixes):
            return name
    return model.split("/")[-1]


def load_pairs(path: Path, key_map: dict[str, str] | None = None) -> dict:
    """(llm, lvm) -> {measure: result} from a calibrated_pairs.jsonl."""
    out = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        res = rec.get("results", rec)
        out.setdefault((rec["llm"], rec["lvm"]), {})
        for m in MEASURES:
            src = (key_map or {}).get(m, m)
            if src in res:
                out[(rec["llm"], rec["lvm"])][m] = res[src]
    return out


def load_layers(stored: Path, out: Path) -> tuple[list[str], list[str], dict]:
    """PRH's LLMs and ViTs, and layer counts (PRH's pool from cross_modal.json, others from
    extract.jsonl)."""
    meta = json.loads((stored / "cross_modal.json").read_text())
    layers = {m: v["num_layers"] for m, v in meta["models"].items()}
    ext = out / "extract.jsonl"
    if ext.exists():
        for rec in map(json.loads, ext.read_text().splitlines()):
            layers.setdefault(rec["model"], rec["shape"][1])
    return meta["llms"], meta["lvms"], layers


# (llm, benchmark) scores left out of every trend, with the reason (README "Capability").
EXCLUDED = {
    ("unsloth/gemma-2-9b", "wikitext"): (
        "0.864 bits per byte (word perplexity 24.6) is far from public references (llama.cpp "
        "WikiText-2 token perplexity about 6.9, about 0.6 bits per byte) and unchanged by the "
        "single-BOS fix; cause not found. Its multiple-choice scores are unaffected."
    ),
}


def load_bench(out: Path) -> dict[str, dict[str, float]]:
    """benchmark -> {llm: capability score} from bench/*.json, without EXCLUDED."""
    scores: dict[str, dict[str, float]] = {b: {} for b in BENCHMARKS}
    for path in sorted((out / "bench").glob("*.json")):
        rec = json.loads(path.read_text())
        for b, (_, f) in BENCHMARKS.items():
            if (rec["model"], b) in EXCLUDED:
                continue
            if b in rec.get("tasks", {}):
                scores[b][rec["model"]] = float(f(rec["tasks"][b]["score"]))
    return {b: s for b, s in scores.items() if s}


def cube(pairs: dict, llms, lvms, measure: str) -> np.ndarray:
    out = np.full((len(llms), len(lvms)), np.nan)
    for i, lm in enumerate(llms):
        for j, v in enumerate(lvms):
            r = pairs.get((lm, v), {}).get(measure)
            if r is not None:
                out[i, j] = r["raw_score"] - r["mu0"]
    return out


def rho_per_vit(x: np.ndarray, ex: np.ndarray, rows=None) -> np.ndarray:
    """Spearman(x, calibrated score) across LLMs (optionally a subset of rows), one per ViT. `x` is a
    capability vector [n] or a second calibrated score matrix [n, vits]."""
    rows = np.arange(ex.shape[0]) if rows is None else np.asarray(rows)
    xs = [x[rows] if x.ndim == 1 else x[rows, j] for j in range(ex.shape[1])]
    return np.array([spearmanr(xs[j], ex[rows, j]).statistic for j in range(ex.shape[1])])


def slope_per_vit(cap: np.ndarray, ex: np.ndarray, rows) -> np.ndarray:
    rows = np.asarray(rows)
    return np.array([np.polyfit(cap[rows], ex[rows, j], 1)[0] for j in range(ex.shape[1])])


def summarise(x: np.ndarray) -> dict:
    return {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}


def fmt(s: dict, nd: int = 2) -> str:
    return f"{s['median']:.{nd}f} ({s['min']:.{nd}f} to {s['max']:.{nd}f})"


def table(head: list[str], rows: list[list]) -> list[str]:
    def f(x):
        return f"{x:.3f}" if isinstance(x, float) else str(x)

    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *["| " + " | ".join(f(x) for x in r) + " |" for r in rows],
        "",
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stored", type=Path, required=True, help="prh_val (cross_modal.json)")
    p.add_argument("--stored-cal", type=Path, required=True, help="prh_val_calibrated")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--label", default="WIT-1024", help="dataset name in the summary and figures")
    a = p.parse_args()
    global DATA_LABEL
    DATA_LABEL = a.label

    prh_llms, all_lvms, n_layers = load_layers(a.stored, a.out)
    stored = load_pairs(a.stored_cal / "calibrated_pairs.jsonl", STORED_KEY)
    reext = a.out / "reext" / "calibrated_pairs.jsonl"
    conds = {"I": load_pairs(reext) if reext.exists() else stored}
    for s in a.seeds.split(","):
        path = a.out / f"shufw{s}" / "calibrated_pairs.jsonl"
        if path.exists():
            conds[f"S{s}"] = load_pairs(path)
    shuf = [c for c in conds if c.startswith("S")]
    if not shuf:
        raise SystemExit(f"no shuffled calibrated pairs under {a.out}")
    # LLMs need I and the first seed; a further seed is used only if it covers all of them (new
    # families were run with seed 0 only), so S is the same seeds for every LLM.
    have = {lm for lm, _ in conds["I"]} & {lm for lm, _ in conds[shuf[0]]}
    for c in shuf[1:]:
        if not have <= {lm for lm, _ in conds[c]}:
            print(f"[note] {c} does not cover every LLM; shuffled = {shuf[0]} only")
            del conds[c]
    shuf = [c for c in conds if c.startswith("S")]
    if len(shuf) == 1:
        LABELS["S"] = LABELS[shuf[0]]

    fam_order = [f for f, _ in FAMILIES]
    llms = sorted(
        (m for m in have if m in n_layers),
        key=lambda m: (fam_order.index(family(m)) if family(m) in fam_order else 99, m),
    )
    lvms = [v for v in all_lvms if all((lm, v) in c for c in conds.values() for lm in llms)]
    fams = [family(m) for m in llms]
    prh = [i for i, m in enumerate(llms) if m in prh_llms]
    pools = {f"PRH {len(prh)}": prh}
    if len(prh) < len(llms):
        pools[f"all {len(llms)}"] = list(range(len(llms)))
    bench = load_bench(a.out)
    print(
        f"{len(llms)} LLMs x {len(lvms)} ViTs; conditions {list(conds)}; benchmarks {list(bench)}"
    )

    ex = {(c, m): cube(conds[c], llms, lvms, m) for c in conds for m in MEASURES}
    for m in MEASURES:
        ex[("S", m)] = np.mean([ex[(c, m)] for c in shuf], axis=0)
        ex[("G", m)] = ex[("I", m)] - ex[("S", m)]
    series = ["I", *shuf, "G"]
    res: dict = {
        "llms": llms,
        "lvms": lvms,
        "families": fams,
        "conditions": list(conds),
        "capability": {b: [s.get(m) for m in llms] for b, s in bench.items()},
        "ranking": {},
        "trends": {},
        "slopes": {},
        "families_table": {},
        "wins": {},
        "levels": {},
        "depth": {},
    }

    lines = [
        "# exp-031 summary: alignment with and without word order, and capability",
        "",
        f"{DATA_LABEL}, {len(llms)} LLMs x {len(lvms)} ViTs. Calibrated score = raw max over layer pairs minus "
        "the mean of the null of the max (200 permutations). Per ViT across LLMs, then median "
        "(min to max) over ViTs. G = intact minus shuffled: the alignment that needs word order "
        "(read for its ranking and trend; its level is not image-relevant order information).",
        "",
        "## 1. What distinguishes LLMs (no capability axis)",
        "",
        "Spearman across LLMs, per ViT, between intact calibrated score and its shuffled or order-gain part.",
        "",
    ]
    rows = []
    for pool, idx in pools.items():
        for m, name in MEASURES.items():
            r_g = summarise(rho_per_vit(ex[("G", m)], ex[("I", m)], idx))
            r_s = summarise(rho_per_vit(ex[("S", m)], ex[("I", m)], idx))
            res["ranking"][f"{pool}/{m}"] = {"intact_vs_gain": r_g, "intact_vs_shuffled": r_s}
            means = {c: ex[(c, m)][idx].mean(1) for c in ("I", "S", "G")}
            res["ranking"][f"{pool}/{m}"]["ranges"] = {
                c: [float(v.min()), float(v.max())] for c, v in means.items()
            }
            rows.append(
                [
                    pool,
                    name,
                    fmt(r_g),
                    fmt(r_s),
                    f"{means['I'].min():.3f}-{means['I'].max():.3f}",
                    f"{means['S'].min():.3f}-{means['S'].max():.3f}",
                ]
            )
    lines += table(
        [
            "LLMs",
            "measure",
            "rho(intact, gain)",
            "rho(intact, shuffled)",
            "intact range (LLM means)",
            "shuffled range",
        ],
        rows,
    )

    lines += ["## 2. Capability trends (lm-evaluation-harness, Koepke et al. 2026 settings)", ""]
    if not bench:
        lines += ["No benchmark results under `bench/` yet.", ""]
    for (lm, b), why in EXCLUDED.items():
        lines += [f"Left out: {lm.split('/')[-1]} on {BENCHMARKS[b][0].split(',')[0]}. {why}", ""]
    rows = []
    for b, scores in bench.items():
        label = BENCHMARKS[b][0]
        cap = np.array([scores.get(m, np.nan) for m in llms])
        for pool, idx in pools.items():
            idx = [i for i in idx if np.isfinite(cap[i])]
            if len(idx) < 4:
                continue
            for m, name in MEASURES.items():
                for c in series:
                    rho = summarise(rho_per_vit(cap, ex[(c, m)], idx))
                    sl = summarise(slope_per_vit(cap, ex[(c, m)], idx))
                    res["trends"][f"{pool}/{b}/{c}/{m}"] = rho
                    res["slopes"][f"{pool}/{b}/{c}/{m}"] = sl
                    rows.append(
                        [label, f"{pool} ({len(idx)})", name, LABELS[c], fmt(rho), fmt(sl, 3)]
                    )
    if rows:
        lines += table(["benchmark", "LLMs", "measure", "condition", "Spearman", "slope"], rows)

    rows = []
    for f in dict.fromkeys(fams):
        idx = [i for i, g in enumerate(fams) if g == f]
        row = [f, len(idx)]
        for m in MEASURES:
            vals = {c: float(ex[(c, m)][idx].mean()) for c in ("I", "S", "G")}
            res["families_table"][f"{f}/{m}"] = {"n": len(idx), **vals}
            row += list(vals.values())
        rows.append(row)
    head = ["family", "LLMs"] + [
        f"{'mKNN' if m.startswith('mutual') else 'CKA'} {c}" for m in MEASURES for c in "ISG"
    ]
    lines += ["## 3. Families (calibrated score, mean over LLMs and ViTs)", "", *table(head, rows)]

    # the stored reference features are PRH's WIT-1024 ones; on another image set they differ
    if reext.exists() and DATA_LABEL == "WIT-1024":
        rows = []
        common = [i for i, lm in enumerate(llms) if all((lm, v) in stored for v in lvms)]
        for m, name in MEASURES.items():
            st = cube(stored, [llms[i] for i in common], lvms, m)
            d = np.abs(ex[("I", m)][common] - st)
            res.setdefault("reproduction", {})[m] = {
                "median_abs_diff": float(np.median(d)),
                "max_abs_diff": float(d.max()),
                "n_llms": len(common),
            }
            rows.append([name, len(common), float(np.median(d)), float(d.max())])
        lines += [
            "Reproduction: intact re-extracted on this GPU vs the stored PRH features "
            "(another GPU), |calibrated score difference| over pairs:",
            "",
            *table(["measure", "LLMs", "median", "max"], rows),
        ]

    lines += ["## 4. Levels", ""]
    rows = []
    for m, name in MEASURES.items():
        i_ex = ex[("I", m)]
        for c in shuf:
            wins = int((i_ex > ex[(c, m)]).sum())
            res["wins"][f"{c}/{m}"] = wins
            res["wins"][f"PRH/{c}/{m}"] = int((i_ex[prh] > ex[(c, m)][prh]).sum())
            rows.append(
                [
                    name,
                    LABELS[c],
                    f"{wins}/{i_ex.size}",
                    float(np.median(i_ex)),
                    float(np.median(ex[(c, m)])),
                ]
            )
    lines += table(
        [
            "measure",
            "shuffled",
            "pairs with intact > shuffled",
            "median calibrated score, intact",
            "median calibrated score, shuffled",
        ],
        rows,
    )
    rows = []
    for i, lm in enumerate(llms):
        row = [lm.split("/")[-1], fams[i]]
        row += [float(bench[b][lm]) if lm in bench[b] else "-" for b in bench]
        for m in MEASURES:
            row += [float(ex[(c, m)][i].mean()) for c in series]
        rows.append(row)
        res["levels"][lm] = {
            f"{c}/{m}": float(ex[(c, m)][i].mean()) for c in series for m in MEASURES
        }
    head = ["LLM", "family", *bench] + [
        f"{'mKNN' if m.startswith('mutual') else 'CKA'} {c}" for m in MEASURES for c in series
    ]
    lines += ["Per LLM (benchmark scores; mean calibrated score over ViTs):", "", *table(head, rows)]

    lines += ["## 5. Depth of the best LLM layer (relative), median over ViTs", ""]
    rows = []
    for lm in llms:
        L = n_layers[lm]
        row = [lm.split("/")[-1]]
        for m in MEASURES:
            for c in ["I", *shuf]:
                d = [conds[c][(lm, v)][m]["best_indices"][1] / (L - 1) for v in lvms]
                res["depth"][f"{lm}/{c}/{m}"] = float(np.median(d))
                row.append(float(np.median(d)))
        rows.append(row)
    lines += table(
        ["LLM"]
        + [
            f"{'mKNN' if m.startswith('mutual') else 'CKA'} {c}"
            for m in MEASURES
            for c in ["I", *shuf]
        ],
        rows,
    )

    # Predictions (README), PRH's 10 LLMs, applied to each benchmark.
    t = res["trends"]
    pk = next(iter(pools))
    n_prh = len(prh) * len(lvms)
    verdicts = []
    for c in shuf:
        w = res["wins"][f"PRH/{c}/mutual_knn_k10"]
        ok = w >= P2_MIN_WIN_SHARE * n_prh
        verdicts.append(
            ["P2", c, "-", f"intact > shuffled in {w}/{n_prh} pairs", "holds" if ok else "fails"]
        )
        for b in bench:
            key = f"{pk}/{b}"
            if f"{key}/I/mutual_knn_k10" not in t:
                continue
            r_i, r_s = (
                t[f"{key}/I/mutual_knn_k10"]["median"],
                t[f"{key}/{c}/mutual_knn_k10"]["median"],
            )
            verdicts.append(
                [
                    "P1",
                    c,
                    b,
                    f"mKNN Spearman {r_s:.2f} (intact {r_i:.2f}) <= {P1_MAX_SHUF_RHO}",
                    "holds" if r_s <= P1_MAX_SHUF_RHO else "fails",
                ]
            )
            d = abs(t[f"{key}/{c}/cka_lin"]["median"] - t[f"{key}/I/cka_lin"]["median"])
            verdicts.append(
                [
                    "P3",
                    c,
                    b,
                    f"CKA Spearman differs by {d:.2f} (limit {P3_MAX_RHO_DIFF})",
                    "holds" if d <= P3_MAX_RHO_DIFF else "fails",
                ]
            )
    res["verdicts"] = verdicts
    lines += [f"## Predictions (fixed before the run; {pk} LLMs; rules applied per benchmark)", ""]
    lines += table(["", "condition", "benchmark", "result", "verdict"], verdicts)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.md").write_text("\n".join(lines))
    (a.out / "trends.json").write_text(json.dumps(res, indent=2))
    plot_llms(a.out, llms, fams, ex)
    plot(a.out, llms, fams, ex, bench)
    print("\n".join(lines))


def plot_llms(out: Path, llms, fams, ex) -> None:
    """Capability-free view: per LLM (grouped by family, ordered by intact calibrated score within a family),
    mean calibrated score over ViTs for I, S and G; bars = min..max over ViTs."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    fam_order = list(dict.fromkeys(fams))
    for ax, (m, name) in zip(axes, MEASURES.items(), strict=True):
        order = sorted(
            range(len(llms)), key=lambda i: (fam_order.index(fams[i]), ex[("I", m)][i].mean())
        )
        x = np.arange(len(order))
        for k, c in enumerate(("I", "S", "G")):
            e = ex[(c, m)][order]
            mu = e.mean(1)
            ax.errorbar(
                x + (k - 1) * 0.22,
                mu,
                yerr=[mu - e.min(1), e.max(1) - mu],
                fmt="o",
                ms=3.5,
                lw=0.8,
                color=COLORS[c],
                label=LABELS[c],
            )
        ax.set_xticks(
            x, [llms[i].split("/")[-1] for i in order], rotation=60, ha="right", fontsize=7
        )
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("calibrated score")
        ax.grid(alpha=0.25, lw=0.5, axis="y")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle(
        f"{DATA_LABEL}: mean over ViTs, bar min..max over ViTs; LLMs grouped by family", fontsize=9
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_llms.{ext}", dpi=200)
    plt.close(fig)


def plot(out: Path, llms, fams, ex, bench) -> None:
    """Rows: measures; columns: benchmarks. Per LLM, mean calibrated score over ViTs against the benchmark
    score; band = min..max over ViTs for every series; marker = family."""
    if not bench:
        return
    nb = len(bench)
    fig, axes = plt.subplots(2, nb, figsize=(3.3 * nb, 6.2), constrained_layout=True, squeeze=False)
    for col, (b, scores) in enumerate(bench.items()):
        cap = np.array([scores.get(m, np.nan) for m in llms])
        keep = np.where(np.isfinite(cap))[0]
        order = keep[np.argsort(cap[keep])]
        for row, (m, name) in enumerate(MEASURES.items()):
            ax = axes[row, col]
            for c in ("I", "S", "G"):
                e = ex[(c, m)][order]
                ax.fill_between(cap[order], e.min(1), e.max(1), color=COLORS[c], alpha=0.12, lw=0)
                ax.plot(cap[order], e.mean(1), "-", color=COLORS[c], lw=1.0, label=LABELS[c])
                for i in order:
                    ax.plot(
                        cap[i],
                        ex[(c, m)][i].mean(),
                        MARKERS.get(fams[i], "x"),
                        color=COLORS[c],
                        ms=3.5,
                    )
            ax.set_title(name, fontsize=9)
            ax.set_xlabel(BENCHMARKS[b][0], fontsize=8)
            ax.grid(alpha=0.25, lw=0.5)
            if col == 0:
                ax.set_ylabel("calibrated score")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
    handles = [
        plt.Line2D([], [], color="0.3", marker=MARKERS.get(f, "x"), ls="", label=f)
        for f in dict.fromkeys(fams)
    ]
    axes[1, 0].legend(handles=handles, fontsize=7, frameon=False, loc="upper left", ncol=2)
    fig.suptitle(f"{DATA_LABEL}: mean over ViTs, band min..max over ViTs", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_trend.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
