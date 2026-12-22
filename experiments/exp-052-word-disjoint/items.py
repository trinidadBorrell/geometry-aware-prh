"""exp-052 (local): which images and words carry the LLMs' lead over word counts, on every caption set (exp-049's measures).
Input: E1's stored per-image overlaps at each representation's best layers, uncalibrated.

    uv run python experiments/exp-052-word-disjoint/items.py <dataset>/<set>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

E1, OUT = Path("results/exp-036-regime-ladder"), Path("results/exp-052-word-disjoint/items")
LLMS = ["bigscience/bloomz-1b7", "bigscience/bloomz-7b1", "openlm-research/open_llama_3b", "openlm-research/open_llama_7b", "unsloth/Llama-3.2-3B",
        "NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "unsloth/gemma-2-2b", "unsloth/gemma-2-9b"]  # fmt: skip
VIS = ["dinov2g", "maeh", "ijepah", "augregl"]


def main(key: str) -> None:
    ds, c = key.split("/")
    d = E1 / "items" / f"{ds}_eval" / c
    rows = {}
    for f in E1.glob("rows-*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("dataset") == ds and r.get("set") == c and r.get("role", "eval") == "eval":
                rows.setdefault((r["rung"], r["target"]), r)
    lex = {w: np.load(d / f"{w}.npz") for w in ("counts", "tfidf_wt")}
    llm = {m: np.load(d / f"{m.replace('/', '__')}__intact.npz") for m in LLMS}
    texts = pd.read_parquet(E1 / "data" / f"captions_{ds}_eval.parquet")[c].tolist()
    out = {"set": key, "n": len(texts)}
    for j, k in enumerate((10, 100)):
        C = lambda ts, w="counts", j=j, k=k: np.mean([lex[w][f"{t}__knn"][j, rows[w, t]["cells"][f"knn{k}"][1]].astype(float) for t in ts], 0)  # noqa: E731
        I = lambda ms, ts, k=k: np.mean([llm[m][f"{t}__knn{k}__I_max"].astype(float) for m in ms for t in ts], 0)  # noqa: E731, E741
        for base in ("counts", "tfidf_wt"):
            g = I(LLMS, VIS) - C(VIS, base)
            A, B = I(LLMS[0::2], VIS[:2]) - C(VIS[:2], base), I(LLMS[1::2], VIS[2:]) - C(VIS[2:], base)
            top = [y[np.argsort(-x)[: len(x) // 4]].sum() / y.sum() for x, y in ((A, B), (B, A))]
            e = {"mean": g.mean(), "sd_own": np.sqrt(max(np.cov(A, B)[0, 1], 0)), "halves_r": np.corrcoef(A, B)[0, 1], "gain": (g > 0).mean(), "lose": (g < 0).mean(),
                 "same": (g == 0).mean(), "top_quarter": np.mean(top)}  # fmt: skip
            if k == 10:
                cv = CountVectorizer(lowercase=True, binary=True, min_df=25, stop_words="english")
                x = cv.fit_transform(texts).tocsc()
                w, nw = cv.get_feature_names_out(), np.asarray(x.sum(0)).ravel()
                per = lambda v: np.asarray(x.T @ v).ravel() / nw - v.mean()  # noqa: E731, B023
                pa, pb, p = per(A), per(B), per(g)
                keep = nw >= (100 if c in ("dfull", "gfull") else 25)
                o = [i for i in np.argsort(-p) if keep[i]]
                e |= {"words_r": np.corrcoef(pa[keep], pb[keep])[0, 1], "words_n": int(keep.sum()), "words_up": [[w[i], round(p[i], 3), int(nw[i])] for i in o[:25]],
                      "words_down": [[w[i], round(p[i], 3), int(nw[i])] for i in o[::-1][:25]]}  # fmt: skip
                b, i10 = C(VIS, base), I(LLMS, VIS)
                e["ex_up"] = [[round(b[i], 3), round(i10[i], 3), texts[i][:220]] for i in np.argsort(-g)[:8]]
                e["ex_down"] = [[round(b[i], 3), round(i10[i], 3), texts[i][:220]] for i in np.argsort(g)[:8]]
            out[f"{base}|{k}"] = {q: float(v) if isinstance(v, np.floating) else v for q, v in e.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ds}_{c}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
