"""exp-036 (E1) analysis: the representation ladder per caption regime, read as
`experiments/protocol-acl2027.md` fixes it (§4, §5.1, §7, §9, §10; changelog of 2026-12-10/11).

Reads, under `--res` (the run's output folder):
  - `rows-*.jsonl`: one row per (dataset, caption set, rung, vision model), with the grids, the
    nulls of the max (200 permutations) and the CKA jackknife (20 seeded blocks);
  - `items/<ds>_eval/<set>/<rung>.npz`: per-image mutual-kNN overlaps at the selected cells;
  - `data/captions_wit_eval.parquet` (optional): for the §10 lexical-tie stop check.

Scores (§4-§5.1):
  - calibrated score of a rung = raw max over its layer grid - mean of the null of that max;
    `emb` = LLM layer 0 (the intact run's first text layer), calibrated by its own null of the max;
  - every contrast (R1, R2, and R3 intact vs shuf) is a difference of calibrated peaks, each
    representation at its own max cell (changelog 2026-12-11); the frozen common-cell readout
    of R3 (one cell c* chosen on the mean of the two conditions) is reported as a sensitivity;
  - R4's per-layer profiles are read at c*'s vision layer.

Uncertainty (§7):
  - mutual kNN: paired bootstrap over images (2,000, seed 0, the same resamples for every
    contrast of a dataset) of the per-image overlap difference at the fixed selected cells; the
    interval is the point estimate plus the centred bootstrap percentiles;
  - CKA: delete-1/20 block jackknife (blocks shared by all rungs); for a difference of calibrated
    maxima the jackknife SE is that of the cell-level calibrated difference at the same cells;
  - across LLMs: bootstrap over the 10 LLMs (2,000), each LLM's value averaged over the four
    vision-only models.

Text baselines (changelog 2026-12-11): no rung sees the evaluation captions' word distribution;
counts, tfidf_wt (WikiText IDF), glove_wt / wiki300_wt / web300_wt. Readouts (§9): R1, R1-DOCCI
(against `glove_wt`), R2, R3 (full captions only, changelog 2026-12-10), R4 (depth consistency
rule). Robustness: §5.2's fixed readout (LLM relative depth 0.75, last stored vision layer) of
every headline contrast; its development-set stage has not been run. LLMs from one family are not
independent, so every across-LLM contrast also lists its five family means.

Writes `summary.md`, `results.json`, `fig_ladder.{png,pdf}`, `fig_depth.{png,pdf}` to `--out`.

    uv run python experiments/exp-036-regime-ladder/analyze.py --res <run folder> --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIMES = [("wit", "orig", "WIT original"), ("wit", "gfull", "WIT Gemini full"),
           ("coco", "c1", "COCO caption 1"), ("docci", "dfull", "DOCCI full")]  # fmt: skip
LLMS = ["bigscience/bloomz-1b7", "bigscience/bloomz-7b1", "openlm-research/open_llama_3b",
        "openlm-research/open_llama_7b", "unsloth/Llama-3.2-3B", "NousResearch/Meta-Llama-3.1-8B",
        "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "unsloth/gemma-2-2b", "unsloth/gemma-2-9b"]  # fmt: skip
VISION = ["dinov2g", "maeh", "ijepah", "augregl"]  # vision-only; CLIP is a reference, never pooled
TARGETS = VISION + ["cliph"]
VNAME = {"dinov2g": "DINOv2-g", "maeh": "MAE-H", "ijepah": "I-JEPA-H", "augregl": "AugReg-L", "cliph": "CLIP-H"}
LEX = ["counts", "tfidf_wt", "glove_wt", "wiki300_wt", "web300_wt"]
LEX_APPENDIX = ["bow", "tfidf_wt_raw", "glove_mean"]
LEXNAME = {"counts": "word counts", "tfidf_wt": "TF-IDF (WikiText)", "glove_wt": "GloVe",
           "wiki300_wt": "Wikipedia vectors", "web300_wt": "C4 vectors", "bow": "binary",
           "tfidf_wt_raw": "raw-TF TF-IDF", "glove_mean": "GloVe, unweighted"}  # fmt: skip
FAMILY = {"bloomz": "BLOOMZ", "open_llama": "OpenLLaMA", "Llama-3": "Llama-3", "Qwen": "Qwen2.5", "gemma": "Gemma-2"}
CONTRASTS = [  # (name, a, b): LLM-dependent contrasts; "emb"/"shuf"/"intact" are LLM rungs
    ("intact-tfidf_wt", "intact", "tfidf_wt"), ("intact-glove_wt", "intact", "glove_wt"),
    ("emb-glove_wt", "emb", "glove_wt"), ("shuf-emb", "shuf", "emb"),
    ("shuf-glove_wt", "shuf", "glove_wt"), ("shuf-tfidf_wt", "shuf", "tfidf_wt"), ("intact-shuf", "intact", "shuf")]  # fmt: skip
STEPS = [("tfidf_wt", "counts"), ("glove_wt", "tfidf_wt"), ("wiki300_wt", "tfidf_wt"), ("web300_wt", "tfidf_wt")]
KS = (10, 100)
B = 2000
EQ = 0.02  # R1-DOCCI equivalence margin


def short(repo: str) -> str:
    return repo.split("/")[-1]


def family(llm: str) -> str:
    return next(v for k, v in FAMILY.items() if k in short(llm))


def spec(rung: str, llm: str) -> tuple:
    """Rung name -> (stored rung, which) as `items` and `contrast_knn` take it."""
    return {"intact": (f"{llm}/intact", "max"), "shuf": (f"{llm}/shuf", "max"),
            "emb": (f"{llm}/intact", "emb")}.get(rung, (rung, "max"))  # fmt: skip


# ---------------------------------------------------------------- loading


class Data:
    def __init__(self, res: Path):
        self.res = res
        self.rows = {}
        for f in sorted(glob.glob(str(res / "rows-*.jsonl"))):
            for line in open(f):
                r = json.loads(line)
                if r.get("role", "eval") != "eval":
                    continue
                self.rows[(r["dataset"], r["set"], r["rung"], r["target"])] = r
        self._npz = {}

    def row(self, ds, cset, rung, t):
        return self.rows[(ds, cset, rung, t)]

    def npz(self, ds, cset, rung):
        key = (ds, cset, rung)
        if key not in self._npz:
            self._npz[key] = np.load(self.res / "items" / f"{ds}_eval" / cset / f"{rung.replace('/', '__')}.npz")
        return self._npz[key]


def cal(row: dict, measure: str, l0: bool = False) -> float:
    """Calibrated max: raw max over the grid (layer 0 only if l0) minus the null-of-max mean."""
    if measure == "cka":
        g, null = np.array(row["cka"]), row["cka_nullmax0" if l0 else "cka_nullmax"]
    else:
        k = measure[3:]
        g, null = np.array(row["knn"][k]), row[f"knn{k}_nullmax0" if l0 else f"knn{k}_nullmax"]
    if l0:
        g = g[:1]
    return float(g.max() - np.mean(null))


def fixed(row: dict, measure: str, l0: bool = False) -> float:
    """§5.2 fixed readout, no selection: LLM relative depth 0.75 (layer 0 if l0; lexical rungs have
    one layer) x the last stored vision layer, minus the analytic null mean of that cell."""
    key = None if measure == "cka" else measure[3:]
    g = row["cka"] if key is None else row["knn"][key]
    i = 0 if l0 else round(0.75 * (len(g) - 1))
    return g[i][-1] - (row["cka_mu0"][i][-1] if key is None else row["knn_mu0"][key])


def items(d: Data, ds, cset, rung, t, k: int, which: str = "max") -> np.ndarray:
    """Per-image overlaps [n] (float64) at the rung's selected cell for mutual kNN at k.
    which: max | emb (layer-0 max) | c (the intact/shuf contrast cell c*)."""
    j = KS.index(k)
    if rung in LEX + LEX_APPENDIX:
        v = d.row(ds, cset, rung, t)["cells"][f"knn{k}"][1]
        return d.npz(ds, cset, rung)[f"{t}__knn"][j, v].astype(np.float64)
    llm, cond = rung.rsplit("/", 1)
    z = d.npz(ds, cset, f"{llm}/intact")  # the intact file holds both conditions' items
    tag = {("intact", "max"): "I_max", ("shuf", "max"): "S_max", ("intact", "emb"): "E_max",
           ("intact", "c"): "I_c", ("shuf", "c"): "S_c"}[(cond, which)]  # fmt: skip
    return z[f"{t}__knn{k}__{tag}"].astype(np.float64)


# ---------------------------------------------------------------- uncertainty


class Boot:
    """Paired bootstrap over images with fixed resamples per n."""

    def __init__(self):
        self._idx = {}

    def idx(self, n):
        if n not in self._idx:
            self._idx[n] = np.random.default_rng(0).integers(0, n, size=(B, n), dtype=np.int32)
        return self._idx[n]

    def means(self, x: np.ndarray) -> np.ndarray:
        """[..., n] -> [..., B] resampled means."""
        ix = self.idx(x.shape[-1])
        out = np.empty(x.shape[:-1] + (B,))
        for b0 in range(0, B, 250):
            out[..., b0 : b0 + 250] = x[..., ix[b0 : b0 + 250]].mean(-1)
        return out

    def ci(self, point: float, diff: np.ndarray) -> tuple[float, float]:
        """95% CI of `point` from the resampled means of the per-image difference."""
        m = self.means(diff)
        lo, hi = np.percentile(m - diff.mean(), [2.5, 97.5])
        return point + lo, point + hi


def jk_values(row: dict, cell) -> np.ndarray | None:
    jk = row.get("cka_jackknife")
    if not jk:
        return None
    if "values" in jk:  # lexical rows: one cell
        return np.array(jk["values"]) if list(jk["cell"]) == list(cell) else None
    v = jk.get(f"{cell[0]},{cell[1]}")
    return None if v is None else np.array(v)


def jk_se(vals: np.ndarray) -> float:
    g = len(vals)
    return float(np.sqrt((g - 1) / g * ((vals - vals.mean()) ** 2).sum()))


def llm_boot(x: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean over LLMs and its 95% bootstrap CI over LLMs."""
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


# ---------------------------------------------------------------- readouts


def ladder(d: Data) -> dict:
    """Calibrated scores of every rung, per regime x vision model x measure."""
    out = {}
    for ds, cset, _ in REGIMES:
        for t in TARGETS:
            for m in ("knn10", "knn100", "cka"):
                e = {r: cal(d.row(ds, cset, r, t), m) for r in LEX + LEX_APPENDIX}
                for llm in LLMS:
                    ri = d.row(ds, cset, f"{llm}/intact", t)
                    e[f"{short(llm)}/intact"] = cal(ri, m)
                    e[f"{short(llm)}/shuf"] = cal(d.row(ds, cset, f"{llm}/shuf", t), m)
                    e[f"{short(llm)}/emb"] = cal(ri, m, l0=True)
                out[f"{ds}/{cset}/{t}/{m}"] = e
    return out


def contrast_knn(d: Data, bs: Boot, ds, cset, t, a: tuple, b: tuple, k=10) -> dict:
    """Difference of calibrated maxima of two rungs (rung, which) with a paired bootstrap CI."""
    (ra, wa), (rb, wb) = a, b
    ca = cal(d.row(ds, cset, ra, t), f"knn{k}", l0=wa == "emb")
    cb = cal(d.row(ds, cset, rb, t), f"knn{k}", l0=wb == "emb")
    diff = items(d, ds, cset, ra, t, k, wa) - items(d, ds, cset, rb, t, k, wb)
    lo, hi = bs.ci(ca - cb, diff)
    return {"est": ca - cb, "lo": lo, "hi": hi}


def contrast_cka(d: Data, ds, cset, t, a: tuple, b: tuple) -> dict:
    """Difference of calibrated CKA maxima; jackknife SE of the cell-level difference."""
    (ra, wa), (rb, wb) = a, b
    rowa, rowb = d.row(ds, cset, ra, t), d.row(ds, cset, rb, t)
    est = cal(rowa, "cka", wa == "emb") - cal(rowb, "cka", wb == "emb")
    va = jk_values(rowa, rowa["cells"]["cka_l0" if wa == "emb" else "cka"])
    vb = jk_values(rowb, rowb["cells"]["cka_l0" if wb == "emb" else "cka"])
    if va is None or vb is None:
        return {"est": est}
    se = jk_se(va - vb)
    return {"est": est, "lo": est - 1.96 * se, "hi": est + 1.96 * se}


def r3_pair(d: Data, bs: Boot, ds, cset, llm, t) -> dict:
    """Frozen-protocol sensitivity: intact - shuf at the common contrast cell c* (§5.1)."""
    out = {}
    for k in KS:
        diff = items(d, ds, cset, f"{llm}/intact", t, k, "c") - items(d, ds, cset, f"{llm}/shuf", t, k, "c")
        lo, hi = bs.ci(diff.mean(), diff)
        out[f"knn{k}"] = {"est": float(diff.mean()), "lo": lo, "hi": hi}
    ri, rs = d.row(ds, cset, f"{llm}/intact", t), d.row(ds, cset, f"{llm}/shuf", t)
    i, v = ri["cstar"]["cka"]
    est = (ri["cka"][i][v] - ri["cka_mu0"][i][v]) - (rs["cka"][i][v] - rs["cka_mu0"][i][v])
    va, vb = jk_values(ri, (i, v)), jk_values(rs, (i, v))
    se = jk_se(va - vb) if va is not None and vb is not None else float("nan")
    out["cka"] = {"est": float(est), "lo": est - 1.96 * se, "hi": est + 1.96 * se}
    return out


def readouts(d: Data, bs: Boot) -> dict:
    R = {"pairs": {}, "steps": {}, "R3_cstar": {}, "R4": {}, "across_llms": {}}
    for ds, cset, _ in REGIMES:
        reg = f"{ds}/{cset}"
        for t in TARGETS:
            for a, b in STEPS:  # one lexical rung over another: no LLM
                R["steps"][f"{reg}/{t}/{a}-{b}"] = {
                    "knn10": contrast_knn(d, bs, ds, cset, t, (a, "max"), (b, "max")),
                    "cka": contrast_cka(d, ds, cset, t, (a, "max"), (b, "max"))}  # fmt: skip
            for llm in LLMS:
                key, e = f"{reg}/{t}/{short(llm)}", {}
                for name, a, b in CONTRASTS:
                    sa, sb = spec(a, llm), spec(b, llm)
                    fx = [[fixed(d.row(ds, cset, r, t), m, w == "emb") for r, w in (sa, sb)] for m in ("knn10", "cka")]
                    e[name] = {"knn10": contrast_knn(d, bs, ds, cset, t, sa, sb),
                               "knn100": contrast_knn(d, bs, ds, cset, t, sa, sb, 100),
                               "cka": contrast_cka(d, ds, cset, t, sa, sb),
                               "knn10_fixed": {"est": fx[0][0] - fx[0][1]}, "cka_fixed": {"est": fx[1][0] - fx[1][1]}}  # fmt: skip
                R["pairs"][key] = e
                R["R3_cstar"][key] = r3_pair(d, bs, ds, cset, llm, t)
        # across LLMs: per LLM mean over the vision-only models; bootstrap over LLMs, family means
        acc = {}
        for name, *_ in CONTRASTS:
            acc[name] = {}
            for m in ("knn10", "knn100", "cka", "knn10_fixed", "cka_fixed"):
                x = np.array([np.mean([R["pairs"][f"{reg}/{t}/{short(l)}"][name][m]["est"] for t in VISION]) for l in LLMS])
                fam = {f: float(np.mean([v for v, l in zip(x, LLMS) if family(l) == f])) for f in FAMILY.values()}
                acc[name][m] = {**dict(zip(("mean", "lo", "hi"), llm_boot(x))), "min": float(x.min()),
                                "max": float(x.max()), "n_pos": int((x > 0).sum()), "family": fam,
                                "by_vision": {t: float(np.mean([R["pairs"][f"{reg}/{t}/{short(l)}"][name][m]["est"]
                                                                for l in LLMS])) for t in TARGETS}}  # fmt: skip
        R["across_llms"][reg] = acc
        R["R4"][reg] = depth(d, bs, ds, cset)
    R["R1_DOCCI"] = r1_docci(d, bs, R)
    return R


def r1_docci(d: Data, bs: Boot, R: dict) -> dict:
    """(intact - glove_wt) at k = 10 on DOCCI full: CI inside +-0.02 for >= 8/10 LLMs on DINOv2-g and,
    for the median LLM (median over LLMs, resampled jointly over images), >= 3/4 vision-only models."""
    ds, cset = "docci", "dfull"
    per_llm = {short(l): R["pairs"][f"{ds}/{cset}/dinov2g/{short(l)}"]["intact-glove_wt"]["knn10"] for l in LLMS}
    n_llm = sum(EQ * -1 < v["lo"] and v["hi"] < EQ for v in per_llm.values())
    per_v = {}
    for t in VISION:
        pts = np.array([R["pairs"][f"{ds}/{cset}/{t}/{short(l)}"]["intact-glove_wt"]["knn10"]["est"] for l in LLMS])
        diffs = np.stack([items(d, ds, cset, f"{l}/intact", t, 10) - items(d, ds, cset, "glove_wt", t, 10) for l in LLMS])
        med_b = np.median(bs.means(diffs) - diffs.mean(1, keepdims=True) + pts[:, None], axis=0)
        lo, hi = np.percentile(med_b, [2.5, 97.5])
        per_v[t] = {"est": float(np.median(pts)), "lo": float(lo), "hi": float(hi)}
    n_v = sum(-EQ < v["lo"] and v["hi"] < EQ for v in per_v.values())
    return {"per_llm_dinov2g": per_llm, "n_llm_inside": n_llm, "median_llm_per_vision": per_v,
            "n_vision_inside": n_v, "holds": bool(n_llm >= 8 and n_v >= 3)}  # fmt: skip


def depth(d: Data, bs: Boot, ds, cset, t="dinov2g") -> dict:
    """R4: per-layer paired (intact - shuf) at c*'s vision layer for kNN k = 10; the first layer
    whose 95% CI excludes 0, as relative depth; consistent if at least half of the LLMs lie
    within 0.3 of the median first depth."""
    out, firsts = {}, []
    for llm in LLMS:
        z = d.npz(ds, cset, f"{llm}/intact")
        diff = z[f"{t}__knn10__I_depth"].astype(np.float64) - z[f"{t}__knn10__S_depth"].astype(np.float64)
        m = bs.means(diff) - diff.mean(1, keepdims=True)
        lo = diff.mean(1) + np.percentile(m, 2.5, axis=1)
        hi = diff.mean(1) + np.percentile(m, 97.5, axis=1)
        L = diff.shape[0]
        sig = np.nonzero((lo > 0) | (hi < 0))[0]
        first = float(sig[0] / (L - 1)) if len(sig) else None
        firsts.append(first)
        out[short(llm)] = {"mean": diff.mean(1).tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "first_rel_depth": first}
    f = [x for x in firsts if x is not None]
    med = float(np.median(f)) if f else None
    n_agree = sum(abs(x - med) <= 0.3 for x in f) if f else 0
    return {"per_llm": out, "median_first": med, "n_agree": n_agree, "consistent": bool(n_agree >= len(LLMS) / 2)}


def tie_check(res: Path) -> dict | None:
    """§10: mutual kNN (k = 10) of the count-based rungs over 20 random tie-breaks."""
    f = res / "fixed_ties.json"
    if not f.exists():
        return None
    return {k: {"seed0": v[0][0], "mean": float(np.mean(v, 0)[0]), "min": float(np.min(v, 0)[0]),
                "max": float(np.max(v, 0)[0])} for k, v in json.loads(f.read_text()).items()}  # fmt: skip


# ---------------------------------------------------------------- outputs


def fmt(e: dict, p=3) -> str:
    if "lo" not in e or np.isnan(e.get("lo", np.nan)):
        return f"{e['est']:+.{p}f}"
    return f"{e['est']:+.{p}f} [{e['lo']:+.{p}f}, {e['hi']:+.{p}f}]"


def write_summary(out: Path, L: dict, R: dict, ties) -> None:
    w = ["# exp-036 (E1): representation ladder per caption regime\n",
         "Calibrated scores: raw max over the layer grid minus the mean of its null of the max (200 "
         "permutations). n = 10,240 (COCO 5,000). No text baseline sees the evaluation captions' word "
         "distribution (changelog 2026-12-11). LLM rungs: median over the 10 core LLMs [min, max].\n"]  # fmt: skip
    for m, label in (("knn10", "mutual kNN, k = 10 (primary)"), ("knn100", "mutual kNN, k = 100"), ("cka", "linear CKA")):
        w.append(f"\n## Ladder, {label}\n")
        for t in TARGETS:
            w.append(f"\n**{VNAME[t]}**\n")
            w.append("| Regime | " + " | ".join(LEX) + " | emb | shuf | intact |\n|" + "---|" * (len(LEX) + 4))
            for ds, cset, lab in REGIMES:
                e = L[f"{ds}/{cset}/{t}/{m}"]
                cells = [f"{e[r]:.3f}" for r in LEX]
                for c in ("emb", "shuf", "intact"):
                    v = np.array([e[f"{short(l)}/{c}"] for l in LLMS])
                    cells.append(f"{np.median(v):.3f} [{v.min():.3f}, {v.max():.3f}]")
                w.append(f"| {lab} | " + " | ".join(cells) + " |")
    w.append("\n## Lexical sensitivity rungs, DINOv2-g (mutual kNN k = 10 / CKA)\n")
    sens = ["counts", "bow", "tfidf_wt", "tfidf_wt_raw", "glove_wt", "glove_mean"]
    w.append("| Regime | " + " | ".join(sens) + " |\n|" + "---|" * (len(sens) + 1))
    for ds, cset, lab in REGIMES:
        a, c = L[f"{ds}/{cset}/dinov2g/knn10"], L[f"{ds}/{cset}/dinov2g/cka"]
        w.append(f"| {lab} | " + " | ".join(f"{a[r]:.3f} / {c[r]:.3f}" for r in sens) + " |")

    w.append("\n## Steps between lexical rungs (image bootstrap CI), k = 10\n")
    w.append("| Regime | vision | " + " | ".join(f"{a} − {b}" for a, b in STEPS) + " |\n|" + "---|" * (len(STEPS) + 2))
    for ds, cset, lab in REGIMES:
        for t in TARGETS:
            w.append(f"| {lab} | {VNAME[t]} | " + " | ".join(fmt(R["steps"][f"{ds}/{cset}/{t}/{a}-{b}"]["knn10"]) for a, b in STEPS) + " |")

    names = [c[0] for c in CONTRASTS]
    for m, label in (("knn10", "mutual kNN k = 10"), ("knn100", "mutual kNN k = 100"), ("cka", "linear CKA"),
                     ("knn10_fixed", "robustness: fixed readout, mutual kNN k = 10"), ("cka_fixed", "robustness: fixed readout, CKA")):  # fmt: skip
        w.append(f"\n## Contrasts across LLMs, {label} (mean over the 4 vision-only models per LLM; bootstrap over LLMs; [LLMs > 0 of 10])\n")
        w.append("| Regime | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 1))
        for ds, cset, lab in REGIMES:
            a = R["across_llms"][f"{ds}/{cset}"]
            w.append(f"| {lab} | " + " | ".join(
                f"{a[n][m]['mean']:+.3f} [{a[n][m]['lo']:+.3f}, {a[n][m]['hi']:+.3f}] ({a[n][m]['n_pos']})" for n in names) + " |")
    w.append("\n## Family means of the contrasts, k = 10 (4 vision-only models)\n")
    w.append("| Regime | contrast | " + " | ".join(FAMILY.values()) + " |\n|" + "---|" * 7)
    for ds, cset, lab in REGIMES:
        for n in names:
            f = R["across_llms"][f"{ds}/{cset}"][n]["knn10"]["family"]
            w.append(f"| {lab} | {n} | " + " | ".join(f"{f[x]:+.3f}" for x in FAMILY.values()) + " |")
    w.append("\n## Contrasts by vision model (mean over LLMs), k = 10 / CKA\n")
    w.append("| Regime | contrast | " + " | ".join(VNAME[t] for t in TARGETS) + " |\n|" + "---|" * 7)
    for ds, cset, lab in REGIMES:
        for n in names:
            a = R["across_llms"][f"{ds}/{cset}"][n]
            w.append(f"| {lab} | {n} | " + " | ".join(f"{a['knn10']['by_vision'][t]:+.3f} / {a['cka']['by_vision'][t]:+.3f}" for t in TARGETS) + " |")

    def per_llm_table(title, get):
        w.append(f"\n## {title}\n")
        w.append("| LLM | " + " | ".join(lab for *_, lab in REGIMES) + " |\n|---|" + "---|" * len(REGIMES))
        for l in LLMS:
            w.append(f"| {short(l)} | " + " | ".join(fmt(get(f"{ds}/{cset}/dinov2g/{short(l)}")) for ds, cset, _ in REGIMES) + " |")

    for n in names:
        per_llm_table(f"{n}, calibrated peaks, k = 10, DINOv2-g (image bootstrap CI)", lambda k, n=n: R["pairs"][k][n]["knn10"])
    for n in ("intact-tfidf_wt", "intact-glove_wt", "intact-shuf"):
        per_llm_table(f"{n}, calibrated peaks, linear CKA, DINOv2-g (jackknife CI)", lambda k, n=n: R["pairs"][k][n]["cka"])
    per_llm_table("R3 sensitivity (frozen rule): intact − shuf at the common cell c*, k = 10, DINOv2-g",
                  lambda k: R["R3_cstar"][k]["knn10"])

    rd = R["R1_DOCCI"]
    w.append("\n## R1-DOCCI (equivalence of intact and glove_wt within ±0.02, k = 10)\n")
    w.append(f"- LLMs with the CI inside ±0.02 on DINOv2-g: **{rd['n_llm_inside']}/10** (rule: ≥ 8).")
    w.append(f"- Vision-only models with the median-LLM CI inside ±0.02: **{rd['n_vision_inside']}/4** (rule: ≥ 3).")
    for t, v in rd["median_llm_per_vision"].items():
        w.append(f"  - {VNAME[t]}: {fmt(v)}")
    w.append(f"- **R1-DOCCI holds: {rd['holds']}**")

    w.append("\n## R4: depth of the order increment (intact − shuf per layer, k = 10, DINOv2-g)\n")
    w.append("| Regime | first significant relative depth per LLM | median | within 0.3 | consistent |\n|---|---|---|---|---|")
    for ds, cset, lab in REGIMES:
        r4 = R["R4"][f"{ds}/{cset}"]
        dep = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
        firsts = ", ".join(f"{k}: {dep(v['first_rel_depth'])}" for k, v in r4["per_llm"].items())
        med = "—" if r4["median_first"] is None else f"{r4['median_first']:.2f}"
        w.append(f"| {lab} | {firsts} | {med} | {r4['n_agree']}/10 | {r4['consistent']} |")

    w.append("\n## §10: 20 random tie-breaks, raw mutual kNN k = 10 (the rows use tie seed 0)\n")
    if ties is None:
        w.append("Not computed.")
    else:
        w.append("| rung (dataset/set/vision) | seed 0 | mean | min | max |\n|---|---|---|---|---|")
        for k, v in ties.items():
            if "/dinov2g/" in k:
                w.append(f"| {k} | {v['seed0']:.4f} | {v['mean']:.4f} | {v['min']:.4f} | {v['max']:.4f} |")
        w.append(f"\nLargest |seed 0 − mean| over all regimes and vision models: {max(abs(v['seed0'] - v['mean']) for v in ties.values()):.5f}.")
    (out / "summary.md").write_text("\n".join(w) + "\n", encoding="utf-8")


def fig_ladder(out: Path, L: dict) -> None:
    """Every rung as its median and min..max over (LLM x) the four vision-only models; CLIP apart."""
    rungs = ["counts", "tfidf_wt", "glove_wt", "emb", "shuf", "intact"]
    names = ["word\ncounts", "TF-IDF\n(WikiText)", "GloVe", "LLM input\nembeddings", "LLM,\nshuffled", "LLM,\nintact"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), sharey="row", sharex=True)
    for row, (m, ylab) in enumerate((("knn10", "calibrated mutual kNN, k = 10"), ("cka", "calibrated linear CKA"))):
        for ax, (ds, cset, lab) in zip(axes[row], REGIMES):
            for x, r in enumerate(rungs):
                def vals(ts, r=r):
                    return np.array([L[f"{ds}/{cset}/{t}/{m}"][q] for t in ts
                                     for q in ([r] if r in LEX else [f"{short(l)}/{r}" for l in LLMS])])  # fmt: skip
                c = "0.35" if r in LEX else "C0"
                v, p = vals(VISION), vals(["dinov2g"])
                ax.vlines(x, v.min(), v.max(), color=c, lw=7, alpha=0.25)
                ax.plot(x, np.median(p), "o", color=c, ms=6)
                u = vals(["cliph"])
                ax.vlines(x + 0.22, u.min(), u.max(), color="C1", lw=2, alpha=0.6)
                ax.plot(x + 0.22, np.median(u), "_", color="C1", ms=8)
            ax.axhline(0, color="0.8", lw=0.8)
            ax.set_xticks(range(len(rungs)), names, rotation=60, fontsize=8)
            if row == 0:
                ax.set_title(lab, fontsize=10)
        axes[row][0].set_ylabel(ylab)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_ladder.{ext}", dpi=150)
    plt.close(fig)


def fig_depth(out: Path, R: dict) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, (ds, cset, lab) in zip(axes, REGIMES):
        for i, (name, v) in enumerate(R["R4"][f"{ds}/{cset}"]["per_llm"].items()):
            m = np.array(v["mean"])
            x = np.linspace(0, 1, len(m))
            ax.plot(x, m, color=f"C{i}", lw=1, label=name)
            ax.fill_between(x, v["lo"], v["hi"], color=f"C{i}", alpha=0.12, lw=0)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("LLM relative depth")
    axes[0].set_ylabel("intact − shuf, mutual kNN k = 10\n(DINOv2-g, c*'s vision layer)")
    axes[-1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_depth.{ext}", dpi=150)
    plt.close(fig)


def check_items(d: Data) -> float:
    """Max |mean of stored per-image overlaps - grid value at the cell| (float16 storage)."""
    worst = 0.0
    for ds, cset, _ in REGIMES:
        for t in TARGETS:
            for llm in LLMS:
                r = d.row(ds, cset, f"{llm}/intact", t)
                i, v = r["cells"]["knn10"]
                worst = max(worst, abs(items(d, ds, cset, f"{llm}/intact", t, 10).mean() - r["knn"]["10"][i][v]))
            r = d.row(ds, cset, "glove_wt", t)
            worst = max(worst, abs(items(d, ds, cset, "glove_wt", t, 10).mean() - max(r["knn"]["10"][0])))
    return worst


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--res", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = Data(a.res)
    missing = [(ds, c, r, t) for ds, c, _ in REGIMES for t in TARGETS
               for r in LEX + LEX_APPENDIX + [f"{l}/{x}" for l in LLMS for x in ("intact", "shuf")]
               if (ds, c, r, t) not in d.rows]  # fmt: skip
    assert not missing, f"missing rows: {missing[:5]} ... ({len(missing)})"
    err = check_items(d)
    assert err < 2e-3, f"stored items disagree with the grids: {err}"
    bs = Boot()
    L = ladder(d)
    R = readouts(d, bs)
    ties = tie_check(a.res)
    write_summary(a.out, L, R, ties)
    fig_ladder(a.out, L)
    fig_depth(a.out, R)
    (a.out / "results.json").write_text(json.dumps({"ladder": L, "readouts": R, "ties": ties, "item_check": err}, indent=1, default=lambda o: o.item()))
    print(f"item check {err:.2e}; wrote {a.out}")


if __name__ == "__main__":
    main()
