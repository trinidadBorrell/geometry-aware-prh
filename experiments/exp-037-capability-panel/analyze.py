"""exp-037 (E2): does the alignment that needs word order track LLM capability? Protocol §8.

Reads, under `--res` (the run folder of `infra/runpod/run_exp037.sh`):
  - `<ds>/{reext,shufw0,shufw1,shufw2}/calibrated_pairs.jsonl` for ds in wit, coco: intact (I) and
    word-shuffled (S, mean of the three seeds) captions, every panel LLM x PRH's 17 vision models;
  - `--bench`: lm-evaluation-harness scores (exp-031 `bench.py`), one JSON per LLM;
  - `--lexical` (optional): `<ds>/pairs.jsonl` of exp-036 `run_fixed.py e2`, the text baselines
    fixed outside the evaluation captions (changelog 2026-12-11) against the same vision models.
    They are reference levels: they do not depend on the LLM and change no slope.

Scores are calibrated scores (raw max over layer pairs minus the mean of the null of the max).
Per LLM l, G_l = mean over vision models of (I - S), the order increment.

Primary estimand (§8): beta_w, the slope of G_l on HellaSwag 0-shot accuracy with family fixed
effects (OLS on within-family centred G and capability). Inference:
  - bootstrap over LLMs, 2,000 resamples, stratified by family so every family stays estimable;
  - permutation test, capability permuted within family, 10,000 permutations (two-sided).
Capability claim only if beta_w's 95% CI excludes 0 on both datasets.

Also reported: the pooled slope, the between-family slope (family means), leave-one-family-out,
without BLOOMZ, the same for I and S separately (descriptive only: no slope-vs-slope inference),
the sensitivity benchmarks, and a mixed model y ~ cap * cond + (1 + cond | LLM) + (1 + cond | ViT)
(statsmodels MixedLM, crossed random effects as variance components in one group), whose
cap:cond coefficient is the direct test of the interaction.

Writes `summary.md`, `results.json` and `fig_capability.{png,pdf}` to `--out`.

    uv run python experiments/exp-037-capability-panel/analyze.py --res <run folder> \\
        --bench <bench folder> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MEASURES = {"mutual_knn_k10": "mutual kNN, k = 10", "cka_lin": "linear CKA"}
PRIMARY_MEASURE = "mutual_knn_k10"
DATASETS = {"wit": "WIT-1024", "coco": "COCO-1024"}
SEEDS = ("shufw0", "shufw1", "shufw2")
# benchmark -> (label, transform of the harness score); hellaswag is the primary axis (§8)
BENCHMARKS = {
    "hellaswag": ("HellaSwag, 0-shot acc", lambda x: x),
    "arc_challenge": ("ARC-Challenge, 4-shot acc", lambda x: x),
    "logiqa2": ("LogiQA2, 5-shot acc", lambda x: x),
    "wikitext": ("WikiText, 1 - bits per byte", lambda x: 1 - x),
    "mmlu": ("MMLU", lambda x: x),
}
EXCLUDED = {("unsloth/gemma-2-9b", "wikitext")}  # §8: stays excluded (exp-031 README)
FAMILIES = [
    ("BLOOMZ", ("bigscience/bloomz",)),
    ("OpenLLaMA", ("openlm-research/open_llama",)),
    ("LLaMA-1", ("huggyllama/llama",)),
    ("Llama-3", ("NousResearch/Meta-Llama-3", "unsloth/Llama-3", "meta-llama/")),
    ("Qwen2.5", ("Qwen/Qwen2.5",)),
    ("Gemma-2", ("unsloth/gemma-2", "google/gemma-2")),
]
MARKERS = {"BLOOMZ": "o", "OpenLLaMA": "s", "LLaMA-1": "D", "Llama-3": "^", "Qwen2.5": "v", "Gemma-2": "P"}
COLORS = {"I": "#2a78d6", "S": "#eb6834", "G": "#2f9e5b"}
N_BOOT, N_PERM, SEED = 2000, 10000, 0


def family(model: str) -> str:
    for name, prefixes in FAMILIES:
        if model.startswith(prefixes):
            return name
    raise ValueError(f"no family for {model}")


def load_cond(path: Path) -> dict:
    """(llm, lvm) -> {measure: calibrated score}."""
    out = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        res = rec.get("results", rec)
        out[(rec["llm"], rec["lvm"])] = {m: res[m]["raw_score"] - res[m]["mu0"] for m in MEASURES if m in res}
    return out


def load_bench(folder: Path) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {b: {} for b in BENCHMARKS}
    for path in sorted(folder.glob("*.json")):
        rec = json.loads(path.read_text())
        if "model" not in rec:
            continue
        for b, (_, f) in BENCHMARKS.items():
            if b in rec.get("tasks", {}) and (rec["model"], b) not in EXCLUDED:
                scores[b][rec["model"]] = float(f(rec["tasks"][b]["score"]))
    return {b: s for b, s in scores.items() if s}


def cube(cond: dict, llms, lvms, m) -> np.ndarray:
    return np.array([[cond[(lm, v)][m] for v in lvms] for lm in llms])


# ---- slopes --------------------------------------------------------------------------------


def slope(x, y) -> float:
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def demean(v, fam) -> np.ndarray:
    out = v.astype(float).copy()
    for f in np.unique(fam):
        k = fam == f
        out[k] -= v[k].mean()
    return out


def slope_fe(cap, y, fam) -> float:
    """Within-family slope (family fixed effects)."""
    x, z = demean(cap, fam), demean(y, fam)
    return float((x * z).sum() / (x * x).sum())


def slope_between(cap, y, fam) -> float:
    fs = np.unique(fam)
    return slope(np.array([cap[fam == f].mean() for f in fs]), np.array([y[fam == f].mean() for f in fs]))


def boot_fe(cap, y, fam, rng) -> np.ndarray:
    """Bootstrap over LLMs, stratified by family; resamples whose capability has no within-family
    variance are drawn again."""
    idx_f = [np.where(fam == f)[0] for f in np.unique(fam)]
    out = []
    while len(out) < N_BOOT:
        idx = np.concatenate([rng.choice(i, len(i)) for i in idx_f])
        if np.ptp(demean(cap[idx], fam[idx])) > 0:
            out.append(slope_fe(cap[idx], y[idx], fam[idx]))
    return np.array(out)


def boot_pooled(cap, y, rng) -> np.ndarray:
    n, out = len(y), []
    while len(out) < N_BOOT:
        idx = rng.integers(0, n, n)
        if np.ptp(cap[idx]) > 0:
            out.append(slope(cap[idx], y[idx]))
    return np.array(out)


def perm_fe(cap, y, fam, rng) -> float:
    """Two-sided p of beta_w, capability permuted within family."""
    obs = slope_fe(cap, y, fam)
    idx_f = [np.where(fam == f)[0] for f in np.unique(fam)]
    x0, z = demean(cap, fam), demean(y, fam)
    hits = 0
    for _ in range(N_PERM):
        x = x0.copy()
        for i in idx_f:
            x[i] = x0[rng.permutation(i)]
        hits += abs((x * z).sum() / (x * x).sum()) >= abs(obs) - 1e-15
    return (hits + 1) / (N_PERM + 1)


def ci(point, draws) -> list[float]:
    """Point plus centred percentiles (as E1)."""
    lo, hi = np.percentile(draws - draws.mean(), [2.5, 97.5])
    return [float(point + lo), float(point + hi)]


def ols_fe(cap, y, fam) -> dict:
    """Cross-check of beta_w with statsmodels OLS y ~ cap + C(family): the point must equal
    `slope_fe` (Frisch-Waugh); classical (t, df = n - families - 1) and HC3 95% CIs."""
    import statsmodels.formula.api as smf

    f = smf.ols("y ~ cap + C(fam)", pd.DataFrame({"y": y, "cap": cap, "fam": fam})).fit()
    assert abs(f.params["cap"] - slope_fe(cap, y, fam)) < 1e-10
    i = list(f.params.index).index("cap")
    h = f.get_robustcov_results("HC3").conf_int()[i]
    return {"t_ci": [float(x) for x in f.conf_int().loc["cap"]], "t_p": float(f.pvalues["cap"]),
            "hc3_ci": [float(h[0]), float(h[1])], "df": int(f.df_resid)}  # fmt: skip


def mixed(I, S, cap, llms, lvms) -> dict:
    """y ~ cap * cond + (1 + cond | LLM) + (1 + cond | ViT), crossed random effects as variance
    components of one group (statsmodels MixedLM, REML)."""
    import statsmodels.formula.api as smf

    rows = []
    for c, Y in (("I", I), ("S", S)):
        for i, lm in enumerate(llms):
            for j, v in enumerate(lvms):
                rows.append({"y": Y[i, j], "cap": cap[i], "cond": float(c == "I"), "llm": lm, "vit": v})
    d = pd.DataFrame(rows)
    d["cap"] = d["cap"] - d["cap"].mean()
    d["g"] = 1
    vc = {"llm": "0 + C(llm)", "llm_cond": "0 + C(llm):cond", "vit": "0 + C(vit)", "vit_cond": "0 + C(vit):cond"}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit = smf.mixedlm("y ~ cap * cond", d, groups="g", vc_formula=vc, re_formula="0").fit(reml=True)
    k = "cap:cond"
    lo, hi = fit.conf_int().loc[k]
    return {"cap:cond": float(fit.params[k]), "ci": [float(lo), float(hi)], "p": float(fit.pvalues[k]),
            "cap": float(fit.params["cap"]), "converged": bool(fit.converged),
            "warnings": sorted({str(x.message)[:120] for x in w})}  # fmt: skip


# ---- analysis ------------------------------------------------------------------------------


def analyse_dataset(res: Path, ds: str, bench, rng) -> dict:
    conds = {c: load_cond(res / ds / c / "calibrated_pairs.jsonl") for c in ("reext", *SEEDS)}
    keys = set.intersection(*(set(c) for c in conds.values()))
    llms = sorted({lm for lm, _ in keys}, key=lambda m: ([f for f, _ in FAMILIES].index(family(m)), m))
    lvms = sorted({v for _, v in keys})
    assert all((lm, v) in keys for lm in llms for v in lvms), "incomplete LLM x ViT grid"
    fam = np.array([family(m) for m in llms])
    out = {"llms": llms, "lvms": lvms, "families": fam.tolist(), "measures": {}}
    for m in MEASURES:
        I = cube(conds["reext"], llms, lvms, m)
        Ss = [cube(conds[s], llms, lvms, m) for s in SEEDS]
        S = np.mean(Ss, axis=0)
        G = (I - S).mean(1)
        R = {"I": I.mean(1).tolist(), "S": S.mean(1).tolist(), "G": G.tolist(),
             **{f"{nm}_vit_{f}": getattr(x, f)(1).tolist() for nm, x in (("I", I), ("S", S), ("G", I - S)) for f in ("min", "max")},
             "S_seed_sd": np.std([s.mean(1) for s in Ss], axis=0, ddof=1).tolist(), "bench": {}}  # fmt: skip
        for b, sc in bench.items():
            have = np.array([lm in sc for lm in llms])
            cap = np.array([sc.get(lm, np.nan) for lm in llms])
            r = {"n": int(have.sum()), "missing": [lm for lm in llms if lm not in sc]}
            c_, f_ = cap[have], fam[have]
            for nm, y in (("G", G), ("I", I.mean(1)), ("S", S.mean(1))):
                y_ = y[have]
                bw = slope_fe(c_, y_, f_)
                e = {"beta_w": bw, "beta_w_ci": ci(bw, boot_fe(c_, y_, f_, rng)),
                     "pooled": slope(c_, y_), "between": slope_between(c_, y_, f_)}  # fmt: skip
                e["pooled_ci"] = ci(e["pooled"], boot_pooled(c_, y_, rng))
                if nm == "G":
                    e["ols"] = ols_fe(c_, y_, f_)
                    e["perm_p"] = perm_fe(c_, y_, f_, rng)
                    e["lofo"] = {f: slope_fe(c_[f_ != f], y_[f_ != f], f_[f_ != f]) for f in np.unique(f_)}
                    k = f_ != "BLOOMZ"
                    e["no_bloomz"] = slope_fe(c_[k], y_[k], f_[k])
                    e["no_bloomz_ci"] = ci(e["no_bloomz"], boot_fe(c_[k], y_[k], f_[k], rng))
                    e["no_bloomz_pooled"] = slope(c_[k], y_[k])
                r[nm] = e
            if b == "hellaswag":
                r["mixed"] = mixed(I[have], S[have], c_, [lm for lm, h in zip(llms, have, strict=True) if h], lvms)
            R["bench"][b] = r
        out["measures"][m] = R
    return out


def analyse_lexical(path: Path, res: Path, ds: str, d: dict) -> dict:
    """Per rung: level per vision model, and how often the LLMs' captions (intact I, shuffled S)
    score above it, over LLM x ViT pairs and over LLMs (means over ViTs)."""
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rungs = list(dict.fromkeys(r["rung"] for r in rows))
    get = {(r["rung"], r["lvm"]): r["results"] for r in rows}
    conds = {c: load_cond(res / ds / c / "calibrated_pairs.jsonl") for c in ("reext", *SEEDS)}
    out = {}
    for m in MEASURES:
        I = cube(conds["reext"], d["llms"], d["lvms"], m)
        S = np.mean([cube(conds[s], d["llms"], d["lvms"], m) for s in SEEDS], axis=0)
        out[m] = {}
        for rung in rungs:
            v = np.array([get[rung, lv][m]["raw_score"] - get[rung, lv][m]["mu0"] for lv in d["lvms"]])
            out[m][rung] = {"mean": v.mean(), "min": v.min(), "max": v.max(),
                            **{f"{nm}_llms_above": int((x.mean(1) > v.mean()).sum()) for nm, x in (("I", I), ("S", S))},
                            **{f"{nm}_pairs_above": float((x > v).mean()) for nm, x in (("I", I), ("S", S))}}  # fmt: skip
    return out


def fmt_ci(x, c, nd=3) -> str:
    return f"{x:+.{nd}f} [{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def write_summary(out: Path, R: dict, bench) -> None:
    L = ["# E2 (exp-037): order increment G and capability", "",
         "Calibrated scores (raw max over layer pairs − mean of the null of the max, 200 permutations). "
         "G_l = mean over PRH's 17 vision models of (intact − shuffled); shuffled = mean of 3 word-shuffle "
         "seeds. Slopes are per unit of benchmark score (HellaSwag accuracy 0–1). CIs: bootstrap over LLMs "
         f"({N_BOOT}, family-stratified for β_w); p: capability permuted within family ({N_PERM}).", ""]  # fmt: skip
    hs = {ds: R[ds]["measures"][PRIMARY_MEASURE]["bench"].get("hellaswag") for ds in R}
    claim = all(h is not None and (h["G"]["beta_w_ci"][0] > 0 or h["G"]["beta_w_ci"][1] < 0) for h in hs.values())
    L += ["## Primary: β_w of G on HellaSwag, mutual kNN k = 10", "",
          "| dataset | LLMs | β_w [95% CI] | perm. p | pooled [95% CI] | between families | without BLOOMZ, β_w [95% CI] |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for ds, h in hs.items():
        g = h["G"]
        L.append(f"| {DATASETS[ds]} | {h['n']} | {fmt_ci(g['beta_w'], g['beta_w_ci'])} | {g['perm_p']:.4f} | "
                 f"{fmt_ci(g['pooled'], g['pooled_ci'])} | {g['between']:+.3f} | {fmt_ci(g['no_bloomz'], g['no_bloomz_ci'])} |")  # fmt: skip
    L += ["", f"**Capability claim (§8: β_w CI excludes 0 on both datasets): {'made' if claim else 'not made'}.**", "",
          "Cross-check of β_w's interval (statsmodels OLS with family dummies; the bootstrap is the frozen rule):", "",
          "| dataset | bootstrap (frozen) | OLS t, df | OLS t p | OLS HC3 |", "|---|---|---|---|---|"]  # fmt: skip
    for ds, h in hs.items():
        g, o = h["G"], h["G"]["ols"]
        L.append(f"| {DATASETS[ds]} | [{g['beta_w_ci'][0]:+.3f}, {g['beta_w_ci'][1]:+.3f}] | [{o['t_ci'][0]:+.3f}, {o['t_ci'][1]:+.3f}], {o['df']} | "
                 f"{o['t_p']:.4f} | [{o['hc3_ci'][0]:+.3f}, {o['hc3_ci'][1]:+.3f}] |")  # fmt: skip
    L.append("")
    for m, mname in MEASURES.items():
        L += [f"## All benchmarks and conditions, {mname}", "",
              "β_w within families [95% CI]; I and S rows are descriptive (no slope-vs-slope inference).", "",
              "| dataset | benchmark | LLMs | G: β_w | G: perm. p | I: β_w | S: β_w | G: pooled | G: between |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for ds in R:
            for b, r in R[ds]["measures"][m]["bench"].items():
                L.append(f"| {DATASETS[ds]} | {BENCHMARKS[b][0]} | {r['n']} | {fmt_ci(r['G']['beta_w'], r['G']['beta_w_ci'])} | "
                         f"{r['G']['perm_p']:.4f} | {fmt_ci(r['I']['beta_w'], r['I']['beta_w_ci'])} | "
                         f"{fmt_ci(r['S']['beta_w'], r['S']['beta_w_ci'])} | {r['G']['pooled']:+.3f} | {r['G']['between']:+.3f} |")  # fmt: skip
        L += ["", "Leave one family out (β_w of G on HellaSwag):", "",
              "| dataset | " + " | ".join(f"without {f}" for f, _ in FAMILIES) + " |", "|---" * (len(FAMILIES) + 1) + "|"]  # fmt: skip
        for ds in R:
            lo = R[ds]["measures"][m]["bench"]["hellaswag"]["G"]["lofo"]
            L.append(f"| {DATASETS[ds]} | " + " | ".join(f"{lo[f]:+.3f}" if f in lo else "–" for f, _ in FAMILIES) + " |")
        L += ["", "Mixed model y ~ cap × cond + (1 + cond | LLM) + (1 + cond | ViT), HellaSwag centred:", "",
              "| dataset | cap:cond [95% CI] | p | cap (shuffled slope) | converged | warnings |", "|---|---|---|---|---|---|"]  # fmt: skip
        for ds in R:
            x = R[ds]["measures"][m]["bench"]["hellaswag"]["mixed"]
            L.append(f"| {DATASETS[ds]} | {fmt_ci(x['cap:cond'], x['ci'])} | {x['p']:.4f} | {x['cap']:+.3f} | "
                     f"{x['converged']} | {'; '.join(x['warnings']) or '–'} |")  # fmt: skip
        L.append("")
    if all("lexical" in R[ds] for ds in R):
        L += ["## Text baselines fixed outside the captions, as reference levels", "",
              "Mean over the 17 vision models [min, max]; then how many of the LLMs (mean over vision models) and "
              "what share of LLM x vision pairs score above the baseline, for intact and shuffled captions.", ""]  # fmt: skip
        for m, mname in MEASURES.items():
            for ds in R:
                M, n = R[ds]["measures"][m], len(R[ds]["llms"])
                L += [f"**{DATASETS[ds]}, {mname}** (LLMs: intact {min(M['I']):.3f}–{max(M['I']):.3f}, "
                      f"shuffled {min(M['S']):.3f}–{max(M['S']):.3f})", "",
                      "| baseline | level | intact above | shuffled above |", "|---|---|---|---|"]  # fmt: skip
                for rung, e in R[ds]["lexical"][m].items():
                    L.append(f"| {rung} | {e['mean']:.3f} [{e['min']:.3f}, {e['max']:.3f}] | {e['I_llms_above']}/{n}, {e['I_pairs_above']:.0%} | "
                             f"{e['S_llms_above']}/{n}, {e['S_pairs_above']:.0%} |")  # fmt: skip
                L.append("")
    L += ["## Per LLM (mean over vision models)", ""]
    for ds in R:
        d = R[ds]
        L += [f"### {DATASETS[ds]}", "",
              "| LLM | family | " + " | ".join(bench) + " | kNN I | kNN S | kNN G | G min..max over ViTs | S seed SD | CKA I | CKA S | CKA G |",
              "|---" * (8 + len(bench) + 2) + "|"]  # fmt: skip
        k, c = d["measures"]["mutual_knn_k10"], d["measures"]["cka_lin"]
        for i, lm in enumerate(d["llms"]):
            caps = " | ".join(f"{bench[b][lm]:.3f}" if lm in bench[b] else "–" for b in bench)
            L.append(f"| {lm.split('/')[-1]} | {d['families'][i]} | {caps} | {k['I'][i]:.3f} | {k['S'][i]:.3f} | "
                     f"{k['G'][i]:+.3f} | {k['G_vit_min'][i]:+.3f}..{k['G_vit_max'][i]:+.3f} | {k['S_seed_sd'][i]:.4f} | "
                     f"{c['I'][i]:.3f} | {c['S'][i]:.3f} | {c['G'][i]:+.3f} |")  # fmt: skip
        L.append("")
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")


def fig(out: Path, R: dict, bench) -> None:
    """Rows: datasets; columns: I, S, G against HellaSwag, mutual kNN k = 10. Per LLM, mean over
    vision models; bars = min..max over vision models for every series; marker = family."""
    cap_all = bench["hellaswag"]
    fig_, axes = plt.subplots(len(R), 3, figsize=(10, 3.2 * len(R)), constrained_layout=True, squeeze=False)
    for r, ds in enumerate(R):
        d, M = R[ds], R[ds]["measures"][PRIMARY_MEASURE]
        for col, nm in enumerate(("I", "S", "G")):
            ax = axes[r, col]
            for i, lm in enumerate(d["llms"]):
                if lm not in cap_all:
                    continue
                y = M[nm][i]
                lo, hi = M[f"{nm}_vit_min"][i], M[f"{nm}_vit_max"][i]
                ax.errorbar(cap_all[lm], y, yerr=[[y - lo], [hi - y]], fmt=MARKERS[d["families"][i]],
                            color=COLORS[nm], ms=4, lw=0.7)  # fmt: skip
            for rung, ls in (("counts", ":"), ("tfidf_wt", "--"), ("glove_wt", "-.")):
                if nm != "G" and "lexical" in d:
                    e = d["lexical"][PRIMARY_MEASURE][rung]
                    ax.axhspan(e["min"], e["max"], color="0.5", alpha=0.06, lw=0)
                    ax.axhline(e["mean"], color="0.35", ls=ls, lw=1)
            ax.set_title(f"{DATASETS[ds]}: {'intact' if nm == 'I' else 'shuffled' if nm == 'S' else 'G = intact − shuffled'}", fontsize=9)
            ax.set_xlabel(BENCHMARKS["hellaswag"][0], fontsize=8)
            ax.grid(alpha=0.25, lw=0.5)
        axes[r, 0].set_ylabel("calibrated mutual kNN, k = 10")
    handles = [plt.Line2D([], [], color="0.3", marker=MARKERS[f], ls="", label=f) for f, _ in FAMILIES]
    if all("lexical" in R[ds] for ds in R):
        handles += [plt.Line2D([], [], color="0.35", ls=ls, label=lab) for ls, lab in
                    ((":", "word counts"), ("--", "TF-IDF (WikiText)"), ("-.", "GloVe"))]  # fmt: skip
    axes[0, 0].legend(handles=handles, fontsize=7, frameon=False, ncol=2)
    fig_.suptitle("Per LLM: mean over vision models; bars = min..max over vision models", fontsize=8)
    for ext in ("png", "pdf"):
        fig_.savefig(out / f"fig_capability.{ext}", dpi=200)
    plt.close(fig_)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--res", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--lexical", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(SEED)
    bench = load_bench(a.bench)
    R = {ds: analyse_dataset(a.res, ds, bench, rng) for ds in DATASETS if (a.res / ds).exists()}
    if a.lexical:
        for ds in R:
            R[ds]["lexical"] = analyse_lexical(a.lexical / ds / "pairs.jsonl", a.res, ds, R[ds])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps({"datasets": R, "bench": bench}, indent=1))
    write_summary(a.out, R, bench)
    fig(a.out, R, bench)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
