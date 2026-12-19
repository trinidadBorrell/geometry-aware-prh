"""exp-048 pilot readout, from the grids `run.py` saved. Rules: `../protocol-acl2027.md`, changelog of 2026-12-19.

Score of X with a vision model V given a control Z, per measure (mutual 10-NN as a correlation, `knn_corr`; linear CKA):
- every cell (X layer, V layer): partial(r_xv, r_xz, r_zv) (`geoprh.partial.partial`);
- statistic: the maximum over X's layers and V's 7 layers; calibrated: minus the mean of the same maximum over the
  200 re-pairings of captions with images (Groger et al., Algorithm 2). r_xz does not change under re-pairing.
Readout per control Z (the main six: counts, tfidf_wt, glove/fasttext mean and weighted; all twelve reported):
- LLMs: mean over ten LLMs and the four vision models trained without captions; CLIP alone;
- floor: each other word-level representation W in X's place, mean over the same four vision models; its maximum
  (primary) and median;
- contrast: LLM mean minus the floor maximum, interval t(4) x SE of the five family means (floor held fixed),
  two-sided t tests with Holm over 6 controls x 2 measures.

    uv run python experiments/exp-048-partial-alignment/analyze.py --grids <run.py out> --out results/exp-048-partial-alignment
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from geoprh.partial import knn_corr, partial

MAIN = ["counts", "tfidf_wt", "glove_mean", "glove_wt", "fasttext_mean", "fasttext_wt"]
NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]  # vision models trained without captions
MEASURES = ("knn", "cka")


def family(repo: str) -> str:
    r = repo.lower()
    for f in ("bloomz", "open_llama", "llama-3", "qwen", "gemma"):
        if f in r:
            return f
    raise ValueError(repo)


def load(grids: Path) -> tuple[dict, dict, dict]:
    meta = json.loads((grids / "meta.json").read_text())
    zv = dict(np.load(grids / "zv.npz"))
    xs = {}
    for kind, names in (("llm", meta["llms"]), ("lexical", meta["lex"])):
        for name in names:
            xs[kind, name] = dict(np.load(grids / f"grids__{kind}__{name.replace('/', '__')}.npz"))
    return meta, zv, xs


def to_r(meta: dict, measure: str, x: np.ndarray) -> np.ndarray:
    return (
        knn_corr(x.astype(np.float64), meta["n"], meta["k"])
        if measure == "knn"
        else x.astype(np.float64)
    )


def scores(meta: dict, zv: dict, g: dict, measure: str) -> dict:
    """Calibrated scores of one X: 'partial' [Z, V] (nan where Z is X itself), 'plain' [V], and the max cells."""
    nv, lv = len(meta["vision"]), meta["vision_layers"]
    xv, xz = (
        to_r(meta, measure, g[measure]),
        to_r(meta, measure, g[f"{measure}_z"]),
    )  # [L, 35], [L, Z]
    xv0, zv0 = (
        to_r(meta, measure, g[f"{measure}_null"]),
        to_r(meta, measure, zv[f"{measure}_null"]),
    )  # [P, L, 35], [P, Z, 35]
    zvo = to_r(meta, measure, zv[measure])  # [Z, 35]
    with np.errstate(divide="ignore", invalid="ignore"):  # Z = X: r_xz = 1
        obs = partial(xv[:, None], xz[:, :, None], zvo[None])  # [L, Z, 35]
        null = partial(xv0[:, :, None], xz[None, :, :, None], zv0[:, None])  # [P, L, Z, 35]
    L, Zn = xz.shape
    obs = obs.reshape(L, Zn, nv, lv)
    null = null.reshape(len(xv0), L, Zn, nv, lv)
    stat = obs.max((0, 3))  # [Z, V]
    flat = obs.transpose(1, 2, 0, 3).reshape(Zn, nv, -1)
    cells = np.stack(
        np.unravel_index(np.nanargmax(np.where(np.isnan(flat), -np.inf, flat), -1), (L, lv)), -1
    )  # [Z, V, 2]
    null_max = null.max((1, 4))  # [P, Z, V]
    plain = xv.reshape(L, nv, lv).max((0, 2)) - xv0.reshape(len(xv0), L, nv, lv).max((1, 3)).mean(0)
    return {
        "partial": stat - null_max.mean(0),
        "partial_raw": stat,
        "partial_null_sd": null_max.std(0, ddof=1),
        "cells": cells,
        "plain": plain,
    }


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta, zv, xs = load(a.grids)
    lex, vis, llms = meta["lex"], meta["vision"], meta["llms"]
    nocap = [vis.index(v) for v in NOCAP]
    # check: the controls' grids against vision equal each word-level X's own grid
    for i, w in enumerate(lex):
        for m in MEASURES:
            assert np.allclose(zv[m][i], xs["lexical", w][m][0], atol=1e-6), (w, m)
    res, tests, table = {}, {}, []
    for m in MEASURES:
        s = {key: scores(meta, zv, g, m) for key, g in xs.items()}
        res[m] = {f"{k}/{n}": {"partial": v["partial"].tolist(), "partial_raw": v["partial_raw"].tolist(), "plain": v["plain"].tolist(),
                               "null_sd": v["partial_null_sd"].tolist(), "cells": v["cells"].tolist()} for (k, n), v in s.items()}  # fmt: skip
        for j, z in enumerate(lex):
            llm = np.array([s["llm", r]["partial"][j, nocap].mean() for r in llms])  # [10]
            floor = {w: float(s["lexical", w]["partial"][j, nocap].mean()) for w in lex if w != z}
            fmax, fmed = max(floor.values()), float(np.median(list(floor.values())))
            fam = {}
            for r, v in zip(llms, llm, strict=True):
                fam.setdefault(family(r), []).append(v)
            d = np.array([np.mean(v) for v in fam.values()]) - fmax
            se = d.std(ddof=1) / np.sqrt(len(d))
            t = d.mean() / se
            p = float(2 * stats.t.sf(abs(t), len(d) - 1))
            half = stats.t.ppf(0.975, len(d) - 1) * se
            row = {
                "measure": m, "control": z, "main": z in MAIN,
                "plain_llm": float(np.mean([s["llm", r]["plain"][nocap].mean() for r in llms])),
                "llm": float(llm.mean()), "llm_min": float(llm.min()), "llm_max": float(llm.max()),
                "clip": float(np.mean([s["llm", r]["partial"][j, vis.index("cliph")] for r in llms])),
                "floor_max": fmax, "floor_max_rep": max(floor, key=floor.get), "floor_median": fmed,
                "minus_floor_max": float(d.mean()), "ci": [float(d.mean() - half), float(d.mean() + half)], "p": p,
                "minus_floor_median": float(llm.mean() - fmed), "llms_above_floor_max": int((llm > fmax).sum()),
            }  # fmt: skip
            table.append(row)
            if z in MAIN:
                tests[m, z] = p
    adj = holm(tests)
    for row in table:
        row["p_holm"] = adj.get((row["measure"], row["control"]))
    (a.out / "analysis.json").write_text(
        json.dumps({"meta": meta, "readout": table, "scores": res}, indent=1)
    )
    lines = [
        "# exp-048 pilot: partial alignment on COCO caption 1",
        "",
        "Calibrated scores, mean over ten LLMs and four vision models trained without captions. Floor: the other word-level",
        "representations in the LLM's place, given the same control. Interval and p: five LLM families, t with 4 df, Holm over the main 12.",
        "",
        "| measure | control | plain LLM | LLM given control [min, max] | floor max (rep) | floor median | LLM - floor max [95% CI] | p Holm | LLMs above floor max | CLIP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table:
        ph = "" if r["p_holm"] is None else f"{r['p_holm']:.3f}"
        lines.append(
            f"| {r['measure']} | {r['control']}{'' if r['main'] else ' (other)'} | {r['plain_llm']:.3f} | {r['llm']:.3f} [{r['llm_min']:.3f}, {r['llm_max']:.3f}] | "
            f"{r['floor_max']:.3f} ({r['floor_max_rep']}) | {r['floor_median']:.3f} | {r['minus_floor_max']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
            f"{ph} | {r['llms_above_floor_max']}/10 | {r['clip']:.3f} |"
        )  # fmt: skip
    (a.out / "analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
