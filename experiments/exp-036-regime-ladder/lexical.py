"""E1 readouts on the lexical contribution (exploratory, reported beside the §9 readouts).

1. Shares: calibrated score of a rung / calibrated score of the intact LLM, per LLM, for the
   rungs tfidf, glove, bow, emb (LLM layer 0) and shuf (whole-word shuffles through the same LLM);
   mean over the 10 core LLMs with a 95% bootstrap CI over LLMs. Every regime, vision model and
   measure (kNN k = 10, 100, linear CKA).
2. Regime gain on the same images (WIT: original -> Gemini full, both n = 10,240 in one order):
   gain(rung) = cal(gfull) - cal(orig). Reported for intact, shuf, tfidf, glove, and the
   difference gain(intact) - gain(rung) with a paired bootstrap over images (kNN), and the ratio
   gain(rung) / gain(intact). COCO -> DOCCI is not paired (other images, n 5,000 vs 10,240) and is
   shown without inference.
3. DOCCI per LLM: the ladder at kNN k = 10 and CKA, every vision model.

Writes `lexical.md` and `lexical.json` beside the main analysis.

    uv run python experiments/exp-036-regime-ladder/lexical.py --res <run folder> --out <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("e1an", Path(__file__).with_name("analyze.py"))
A = importlib.util.module_from_spec(spec)
sys.modules["e1an"] = A
spec.loader.exec_module(A)

RUNGS = ["tfidf", "glove", "bow", "emb", "shuf"]
MEAS = {"knn10": "mutual kNN, k = 10", "knn100": "mutual kNN, k = 100", "cka": "linear CKA"}


def rung_score(d, ds, cset, rung, llm, t, m) -> float:
    if rung in A.LEX + A.LEX_APPENDIX:
        return A.cal(d.row(ds, cset, rung, t), m)
    if rung == "emb":
        return A.cal(d.row(ds, cset, f"{llm}/intact", t), m, l0=True)
    return A.cal(d.row(ds, cset, f"{llm}/{rung}", t), m)


def shares(d) -> dict:
    out = {}
    for ds, cset, _ in A.REGIMES:
        for t in A.TARGETS:
            for m in MEAS:
                intact = np.array([A.cal(d.row(ds, cset, f"{llm}/intact", t), m) for llm in A.LLMS])
                e = {"intact": A.llm_boot(intact)}
                for r in RUNGS:
                    s = np.array([rung_score(d, ds, cset, r, llm, t, m) for llm in A.LLMS]) / intact
                    e[r] = A.llm_boot(s)
                out[f"{ds}/{cset}/{t}/{m}"] = e
    return out


def regime_gain(d, bs) -> dict:
    """WIT orig -> gfull on the same images."""
    out = {}
    for t in A.TARGETS:
        for k in A.KS:
            m = f"knn{k}"

            def gain_items(rung, which="max"):
                return A.items(d, "wit", "gfull", rung, t, k, which) - A.items(d, "wit", "orig", rung, t, k, which)

            def gain(rung, l0=False):
                return A.cal(d.row("wit", "gfull", rung, t), m, l0) - A.cal(d.row("wit", "orig", rung, t), m, l0)

            for rung in ("tfidf", "glove"):
                g_lex, it_lex = gain(rung), gain_items(rung)
                per = []
                for llm in A.LLMS:
                    gi = gain(f"{llm}/intact")
                    diff = gain_items(f"{llm}/intact") - it_lex
                    lo, hi = bs.ci(gi - g_lex, diff)
                    per.append({"llm": A.short(llm), "gain_intact": gi, "gain_lex": g_lex,
                                "diff": gi - g_lex, "lo": lo, "hi": hi, "ratio": g_lex / gi})  # fmt: skip
                out[f"{t}/{m}/{rung}"] = {
                    "per_llm": per,
                    "gain_lex": g_lex,
                    "diff_mean": A.llm_boot(np.array([p["diff"] for p in per])),
                    "ratio_mean": A.llm_boot(np.array([p["ratio"] for p in per])),
                    "gain_intact": A.llm_boot(np.array([p["gain_intact"] for p in per])),
                    "gain_shuf": A.llm_boot(np.array([gain(f"{llm}/shuf") for llm in A.LLMS])),
                }
        out[f"{t}/cka"] = {
            r: A.cal(d.row("wit", "gfull", r, t), "cka") - A.cal(d.row("wit", "orig", r, t), "cka")
            if r in A.LEX
            else A.llm_boot(np.array([A.cal(d.row("wit", "gfull", f"{llm}/{r}", t), "cka")
                                                                - A.cal(d.row("wit", "orig", f"{llm}/{r}", t), "cka")
                                                                for llm in A.LLMS]))  # fmt: skip
            for r in ("tfidf", "glove", "intact", "shuf")
        }
    return out


def f3(x) -> str:
    return f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"


def write(out: Path, S: dict, G: dict, d) -> None:
    L = ["# E1: the lexical contribution (exploratory readouts)", "",
         "Calibrated scores. Share = rung / intact LLM, per LLM; mean over the 10 core LLMs "
         "[95% bootstrap CI over LLMs]. `emb` = the LLM's layer 0; `shuf` = whole-word shuffles "
         "through the same LLM (seed mean). Lexical rungs are context-free; their IDF weights are "
         "document frequencies of the evaluation captions.", ""]  # fmt: skip
    for m, mname in MEAS.items():
        L += [f"## Share of the intact LLM's alignment, {mname}", ""]
        for t in A.TARGETS:
            L += [f"**{A.VNAME[t]}**", "", "| Regime | intact (mean) | " + " | ".join(RUNGS) + " |",
                  "|---" * (len(RUNGS) + 2) + "|"]  # fmt: skip
            for ds, cset, name in A.REGIMES:
                e = S[f"{ds}/{cset}/{t}/{m}"]
                L.append(f"| {name} | {e['intact'][0]:.3f} | " + " | ".join(f3(e[r]) for r in RUNGS) + " |")
            L.append("")
    L += ["## Regime gain on the same images: WIT original → Gemini full", "",
          "gain = calibrated(Gemini full) − calibrated(original). For each LLM: gain(intact) − gain(lexical) "
          "with a paired image bootstrap (kNN); mean over LLMs [bootstrap CI over LLMs]. "
          "ratio = gain(lexical) / gain(intact).", ""]  # fmt: skip
    for k in A.KS:
        L += [f"### mutual kNN, k = {k}", "",
              "| vision model | gain intact | gain shuf | gain tfidf | gain glove | intact − tfidf | ratio tfidf | intact − glove | ratio glove |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for t in A.TARGETS:
            a, b = G[f"{t}/knn{k}/tfidf"], G[f"{t}/knn{k}/glove"]
            L.append(f"| {A.VNAME[t]} | {a['gain_intact'][0]:+.3f} | {a['gain_shuf'][0]:+.3f} | {a['gain_lex']:+.3f} | "
                     f"{b['gain_lex']:+.3f} | {a['diff_mean'][0]:+.3f} [{a['diff_mean'][1]:+.3f}, {a['diff_mean'][2]:+.3f}] | "
                     f"{a['ratio_mean'][0]:.2f} | {b['diff_mean'][0]:+.3f} [{b['diff_mean'][1]:+.3f}, {b['diff_mean'][2]:+.3f}] | "
                     f"{b['ratio_mean'][0]:.2f} |")  # fmt: skip
        L.append("")
    a = G["dinov2g/knn10/tfidf"]["per_llm"]
    L += ["Per LLM, DINOv2-g, k = 10: gain(intact) − gain(tfidf) [paired image bootstrap]", "",
          "| LLM | gain intact | gain tfidf | difference | ratio |", "|---|---|---|---|---|"]  # fmt: skip
    for p in a:
        L.append(f"| {p['llm']} | {p['gain_intact']:+.3f} | {p['gain_lex']:+.3f} | {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | {p['ratio']:.2f} |")
    L += ["", "### linear CKA (no paired inference)", "", "| vision model | gain intact | gain shuf | gain tfidf | gain glove |", "|---|---|---|---|---|"]
    for t in A.TARGETS:
        c = G[f"{t}/cka"]
        L.append(f"| {A.VNAME[t]} | {c['intact'][0]:+.3f} | {c['shuf'][0]:+.3f} | {c['tfidf']:+.3f} | {c['glove']:+.3f} |")
    L += ["", "## COCO caption 1 → DOCCI full (not paired: other images, n 5,000 vs 10,240; descriptive only)", "",
          "| vision model | measure | intact (mean LLM) COCO → DOCCI | tfidf | glove | shuf (mean LLM) |", "|---|---|---|---|---|---|"]  # fmt: skip
    for t in A.TARGETS:
        for m in ("knn10", "cka"):
            c, dd = S[f"coco/c1/{t}/{m}"], S[f"docci/dfull/{t}/{m}"]
            lx = {r: (A.cal(d.row("coco", "c1", r, t), m), A.cal(d.row("docci", "dfull", r, t), m)) for r in ("tfidf", "glove")}
            sh = [np.mean([A.cal(d.row(ds, cs, f"{llm}/shuf", t), m) for llm in A.LLMS]) for ds, cs in (("coco", "c1"), ("docci", "dfull"))]
            L.append(f"| {A.VNAME[t]} | {MEAS[m]} | {c['intact'][0]:.3f} → {dd['intact'][0]:.3f} | "
                     f"{lx['tfidf'][0]:.3f} → {lx['tfidf'][1]:.3f} | {lx['glove'][0]:.3f} → {lx['glove'][1]:.3f} | {sh[0]:.3f} → {sh[1]:.3f} |")  # fmt: skip
    L += ["", "## DOCCI per LLM (calibrated)", ""]
    for m in ("knn10", "cka"):
        L += [f"### {MEAS[m]}", "", "| LLM | " + " | ".join(f"{A.VNAME[t]} intact / shuf" for t in A.TARGETS) + " |",
              "|---" * (len(A.TARGETS) + 1) + "|"]  # fmt: skip
        for llm in A.LLMS:
            L.append(f"| {A.short(llm)} | " + " | ".join(
                f"{A.cal(d.row('docci', 'dfull', f'{llm}/intact', t), m):.3f} / {A.cal(d.row('docci', 'dfull', f'{llm}/shuf', t), m):.3f}"
                for t in A.TARGETS) + " |")  # fmt: skip
        L.append("| lexical: tfidf / glove | " + " | ".join(
            f"{A.cal(d.row('docci', 'dfull', 'tfidf', t), m):.3f} / {A.cal(d.row('docci', 'dfull', 'glove', t), m):.3f}" for t in A.TARGETS) + " |")  # fmt: skip
        L.append("")
    (out / "lexical.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--res", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d, bs = A.Data(a.res), A.Boot()
    S, G = shares(d), regime_gain(d, bs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "lexical.json").write_text(json.dumps({"shares": S, "regime_gain": G}, indent=1, default=float))
    write(a.out, S, G, d)
    print(f"wrote {a.out / 'lexical.md'}")


if __name__ == "__main__":
    main()
