"""exp-054 (local): embedding models next to LLMs and word-level representations. Writes compare.json and prints tables.

    uv run python experiments/exp-054-embedding-models/compare.py
- Slope: calibrated alignment per tenfold parameters, within families (the only size axis both kinds of model have).
- LLMs: 19 of the paper, plus the three Qwen3 base models. Embedding models: their own output (one layer).
- Intervals over images: 1.96 x 1.5 standard errors of per-image overlaps (exp-045); the models are fixed. Slopes and means are weighted
  sums of overlaps, so they and their differences get an interval from the same per-image weighted sums.
"""

import json
from pathlib import Path

import numpy as np

R = Path("results")
OUT, X52 = R / "exp-054-embedding-models", R / "exp-052-word-disjoint"
NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]
GROUPS = {"mean4": NOCAP, "dinov2g": ["dinov2g"], "dinov3h": ["dinov3h"], "cliph": ["cliph"]}
CONDS = {"wit/orig": ["all", "disjoint"], "coco/c1": ["all", "disjoint"], "docci/dfull": ["all", "noun", "noun10"], "wit/gfull": ["all", "noun", "noun10"]}
Q, G = "Qwen/Qwen3-Embedding-", "ibm-granite/granite-embedding-"
# billions of parameters
LLM = {"BLOOMZ": {"bigscience/bloomz-560m": .559, "bigscience/bloomz-1b1": 1.065, "bigscience/bloomz-1b7": 1.722, "bigscience/bloomz-3b": 3.003, "bigscience/bloomz-7b1": 7.069},
       "OpenLLaMA": {"openlm-research/open_llama_3b": 3.43, "openlm-research/open_llama_7b": 6.74, "openlm-research/open_llama_13b": 13.0},
       "LLaMA-1": {"huggyllama/llama-7b": 6.74, "huggyllama/llama-13b": 13.0},
       "Llama-3": {"unsloth/Llama-3.2-1B": 1.24, "unsloth/Llama-3.2-3B": 3.21, "NousResearch/Meta-Llama-3.1-8B": 8.03},
       "Qwen2.5": {"Qwen/Qwen2.5-0.5B": .494, "Qwen/Qwen2.5-1.5B": 1.54, "Qwen/Qwen2.5-3B": 3.09, "Qwen/Qwen2.5-7B": 7.61},
       "Gemma-2": {"unsloth/gemma-2-2b": 2.61, "unsloth/gemma-2-9b": 9.24},
       "Qwen3": {"Qwen/Qwen3-0.6B-Base": .596, "Qwen/Qwen3-4B-Base": 4.02, "Qwen/Qwen3-8B-Base": 8.19}}  # fmt: skip
EMB = {"Qwen3-Embedding": {Q + "0.6B": .596, Q + "4B": 4.02, Q + "8B": 7.57}, "Granite": {G + "small-english-r2": .047, G + "english-r2": .149},
       "EmbeddingGemma": {"unsloth/embeddinggemma-300m": .308}}  # fmt: skip
MTEB = {Q + "0.6B": 70.70, Q + "4B": 74.60, Q + "8B": 75.22, "unsloth/embeddinggemma-300m": 69.67, G + "small-english-r2": 61.1, G + "english-r2": 62.8}
VEC = ["glove", "glove24", "wiki300", "web300", "fasttext"]
WORDS = {"counts": ["counts"], "tfidf": ["tfidf_wt"], "vectors": [f"{v}_mean" for v in VEC], "weighted": [f"{v}_wt" for v in VEC]}
BANDS = {"0.5-0.6B": (.4, .7), "3-4B": (2.9, 4.1), "7-8B": (6.5, 8.5)}


def rep(m: str) -> str:
    return f"llm/{m}@own" if "mbedding" in m or "embedding" in m else f"llm/{m}@mean" if "Qwen3-" in m else f"llm/{m}"


def load():
    S, item, ok = {}, {}, {}
    for d in (X52, OUT / "a", OUT / "b"):
        for f in (d / "rows").glob("*.jsonl"):
            for r in map(json.loads, f.read_text().splitlines()):
                S[r["set"], r["condition"], r["k"], r["vision"], r["rep"]] = r["raw"] - r["null"]
        for s, cs in CONDS.items():
            for c in cs:
                for f in (d / "knn").glob(f"{s.replace('/', '_')}_{c}_*.npz"):
                    v = f.stem.rsplit("_", 1)[1]
                    with np.load(f) as z:
                        ok[s, c] = z["counted"][0]
                        for q in z.files:
                            if q.startswith("items|") and q.endswith("|10") and "_nofw" not in q and "qwen3emb" not in q:
                                item[s, c, v, q[6:-3]] = z[q].astype(np.float32)
    return S, item, ok


def slope_weights(fams: dict) -> dict:
    """model -> weight; the weighted sum of the scores is the pooled within-family slope on log10 parameters."""
    dx = {m: np.log10(p) - np.mean(np.log10(list(f.values()))) for f in fams.values() for m, p in f.items()}
    sxx = sum(x * x for x in dx.values())
    return {m: x / sxx for m, x in dx.items()}


def main() -> None:
    S, per, ok = load()
    llms, embs = {m: p for f in LLM.values() for m, p in f.items()}, {m: p for f in EMB.values() for m, p in f.items()}
    res = {}
    for s, cs in CONDS.items():
        for c in cs:
            for g, vs in GROUPS.items():
                y = lambda m, k=10: float(np.mean([S[s, c, k, v, m] for v in vs]))  # noqa: B023, E731
                item = {}

                def it(m):
                    if m not in item:  # noqa: B023
                        item[m] = np.mean([per[s, c, v, m] for v in vs], 0)[ok[s, c]].astype(float)  # noqa: B023
                    return item[m]  # noqa: B023

                def est(w: dict) -> list:  # rep -> weight: value and interval over images
                    t = sum(x * it(m) for m, x in w.items())
                    b, h = sum(x * y(m) for m, x in w.items()), 1.96 * 1.5 * float(t.std(ddof=1) / len(t) ** 0.5)  # noqa: B023
                    return [b, b - h, b + h]

                e = {"llm": {m: est({rep(m): 1}) for m in llms}, "emb": {m: est({rep(m): 1}) for m in embs}, "emb_mean": {m: est({f"llm/{m}@mean": 1}) for m in embs}, "words": {q: [y(f"lexical/{w}") for w in ws] for q, ws in WORDS.items()}}
                fam = {**{f: {rep(m): x for m, x in slope_weights({f: ms}).items()} for f, ms in {**LLM, **EMB}.items() if len(ms) > 1}}
                wl, we = ({rep(m): x for m, x in slope_weights(q).items()} for q in (LLM, {f: ms for f, ms in EMB.items() if len(ms) > 1}))
                e["slope"] = {f: est(w) for f, w in fam.items()} | {"LLMs": est(wl), "embedding": est(we), "embedding - LLMs": est(we | {m: -x for m, x in wl.items()})}
                q3 = fam["Qwen3-Embedding"] | {m: -x for m, x in wl.items()}
                e["slope"]["Qwen3-Embedding - LLMs"] = est(q3)
                wm = {m.replace("@own", "@mean"): x for m, x in we.items()}  # averaged tokens at the best layer, read out like the LLMs
                e["slope"] |= {"embedding, averaged": est(wm), "embedding, averaged - LLMs": est(wm | {m: -x for m, x in wl.items()})}
                e["level"] = {"LLMs": float(np.mean([v[0] for v in e["llm"].values()])), "embedding": float(np.mean([y(rep(m)) for f in EMB.values() if len(f) > 1 for m in f]))}
                e["band"] = {}
                for b, (lo, hi) in BANDS.items():
                    A, L = [rep(m) for m, p in embs.items() if lo < p < hi], [rep(m) for m, p in llms.items() if lo < p < hi]
                    M = [m.replace("@own", "@mean") for m in A]
                    e["band"][b] = {"averaged": y(M[0]), "averaged diff": est({**{m: 1 / len(M) for m in M}, **{m: -1 / len(L) for m in L}}), "n": [len(A), len(L)], "emb": y(A[0]), "llm": [min(map(y, L)), float(np.mean([*map(y, L)])), max(map(y, L))],
                                    "diff": est({**{m: 1 / len(A) for m in A}, **{m: -1 / len(L) for m in L}})}  # fmt: skip
                med = lambda ws: float(np.median(ws))  # noqa: E731
                e["above"] = {m: {"llms": sum(v[0] > x[0] for x in e["llm"].values()), **{q: v[0] - med(ws) for q, ws in e["words"].items()}, "best_word": v[0] - max(x for ws in e["words"].values() for x in ws)}
                              for m, v in e["emb"].items()}  # fmt: skip
                names = list(embs)
                r = lambda a: np.argsort(np.argsort(a)).astype(float)  # noqa: E731
                e["spearman"] = {"mteb": float(np.corrcoef(r([MTEB[m] for m in names]), r([e["emb"][m][0] for m in names]))[0, 1]),
                                 "size": float(np.corrcoef(r([embs[m] for m in names]), r([e["emb"][m][0] for m in names]))[0, 1])}  # fmt: skip
                res[f"{s}|{c}|{g}"] = e
    (OUT / "compare.json").write_text(json.dumps(res))
    f3 = lambda e: f"{e[0]:+.3f} [{e[1]:+.3f},{e[2]:+.3f}]"  # noqa: E731
    for q, e in res.items():
        if q.endswith(("mean4", "dinov3h")) and "noun10" not in q:
            print(f"\n== {q}  slopes per tenfold parameters; mean level LLMs {e['level']['LLMs']:.3f} emb {e['level']['embedding']:.3f}")
            print("  " + " | ".join(f"{f} {f3(x) if ('-' in f and ' ' in f) or f in ('LLMs', 'embedding') else format(x[0], '+.3f')}" for f, x in e["slope"].items()))
            for b, x in e["band"].items():
                print(f"  {b}: embedding {x['emb']:.3f}, {x['n'][1]} LLMs {x['llm'][0]:.3f} {x['llm'][1]:.3f} {x['llm'][2]:.3f}, difference {f3(x['diff'])}; averaged {x['averaged']:.3f}, {f3(x['averaged diff'])}")
            print("  words: " + ", ".join(f"{w} {np.median(x):.3f} [{min(x):.3f},{max(x):.3f}]" for w, x in e["words"].items()))
            print("  " + "; ".join(f"{m.split('/')[1].replace('granite-embedding-', 'gr-')} {v[0]:.3f} ({e['above'][m]['llms']}/22, best word {e['above'][m]['best_word']:+.3f})" for m, v in e["emb"].items()))



if __name__ == "__main__":
    main()
