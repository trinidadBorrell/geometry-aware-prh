"""exp-052 (local): what captions share with their ten nearest captions, and which confirmed pairs the LLMs add to word counts
(exp-050's accounting without the embedding-layer and shuffled rungs), for one caption set. Uncalibrated; ten LLMs, four
vision models trained without captions, every representation at its own best layers.

    uv run python experiments/exp-052-word-disjoint/pairs.py <dataset>/<set>
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path("results/exp-052-word-disjoint")
NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]


def main(key: str) -> None:
    import common as C
    P = C.R36._module("exp050_pairs", HERE.parent / "exp-050-pair-anatomy" / "pairs.py")
    texts = C.texts_of(Path("results/exp-036-regime-ladder"), key)
    tx, n, cells, share = P.Text(texts), len(texts), {}, {}
    for v in NOCAP:
        z = np.load(OUT / "top10" / f"{key.replace('/', '_')}_all_{v}.npz")
        rows = {(r["rep"]): r["cell"] for r in map(json.loads, (OUT / "rows" / f"{key.replace('/', '_')}_all_{v}.jsonl").read_text().splitlines()) if (r["set"], r["condition"], r["vision"], r["k"]) == (key, "all", v, 10)}
        lay = lambda r, rows=rows: rows[r][1]  # noqa: E731
        for r, m in (("vision", "lexical/counts"), ("random", None)):  # do an image's ten nearest images have captions that share a word?
            q = z["vision"][lay(m)].astype(np.int64) if m else (np.arange(n)[:, None] + np.random.default_rng(0).integers(1, n, (n, 10))) % n
            share.setdefault(r, {})[v] = [float((tx.classes(q) == k).mean()) for k in range(4)]
        lex = {r: z[f"lexical/{r}"].astype(np.int64) for r in ("counts", "tfidf_wt", "fasttext_wt")}
        for m in P.LLMS:
            i, vis = z[f"llm/{m}"].astype(np.int64), z["vision"].astype(np.int64)
            e = {}
            for name, x, r in [("llm", i, f"llm/{m}"), *[(q, w, f"lexical/{q}") for q, w in lex.items()]]:
                cl, conf = tx.classes(x), P.isin(x, vis[lay(r)])
                e[name] = {"pairs": [int((cl == k).sum()) for k in range(4)], "conf": [int((conf & (cl == k)).sum()) for k in range(4)]}
            ci, conf = tx.classes(i), P.isin(i, vis[lay(f"llm/{m}")])
            gain = conf & ~P.isin(i, lex["counts"])
            in_t, in_f = P.isin(i, lex["tfidf_wt"]), P.isin(i, lex["fasttext_wt"])
            e["ladder"] = [int((gain & q).sum()) for q in (in_t, ~in_t & in_f, ~in_t & ~in_f)]
            e["gain_class"] = [int((gain & (ci == k)).sum()) for k in range(4)]
            cells[f"{m}|{v}"] = e
    res = {"set": key, "n": n, "classes": P.CLASSES, "chance": 10 / (n - 1), "image_neighbours": share, "reps": {}}
    for r in ("counts", "tfidf_wt", "fasttext_wt", "llm"):
        p, c = (np.sum([e[r][q] for e in cells.values()], 0).astype(float) for q in ("pairs", "conf"))
        res["reps"][r] = {"share": (p / p.sum()).round(4).tolist(), "confirmed": (c / np.maximum(p, 1)).round(4).tolist(),
                          "no_content": [float((p[2] + p[3]) / p.sum()), float((c[2] + c[3]) / max(p[2] + p[3], 1))], "all": float(c.sum() / p.sum()), "confirmed_share": (c / c.sum()).round(4).tolist()}  # fmt: skip
    L = np.sum([e["ladder"] for e in cells.values()], 0)
    res["ladder"] = dict(zip(("tfidf_wt", "fasttext_wt", "llm only"), (L / L.sum()).round(4).tolist(), strict=True))
    (OUT / "pairs").mkdir(exist_ok=True)
    (OUT / "pairs" / f"{key.replace('/', '_')}.json").write_text(json.dumps(res | {"cells": cells}, indent=1))
    print(key, f"chance {res['chance']:.4f}", "| confirmed gains first found by", res["ladder"])
    print("  images' neighbours sharing a content word:", {v: round(x[0], 3) for v, x in share["vision"].items()}, "random", round(share["random"]["dinov2g"][0], 3))
    for r, e in res["reps"].items():
        print(f"  {r:12s}", " ".join(f"{q}: {s:.1%} ({c:.1%})" for q, s, c in zip(res["classes"], e["share"], e["confirmed"], strict=True)), f"| no content word or stem {e['no_content'][0]:.1%} ({e['no_content'][1]:.1%}) | overlap {e['all']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
