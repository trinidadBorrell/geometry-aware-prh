"""exp-054 (local): text-to-text agreement between LLMs, embedding models and word-level representations (text.jsonl), and what a caption
shares with its ten nearest captions. Writes agree.json and prints tables.

    uv run python experiments/exp-054-embedding-models/agree.py
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "exp-052-word-disjoint")]
import common as C  # noqa: E402
from compare import EMB, LLM, NOCAP, OUT, VEC, X52, rep, slope_weights  # noqa: E402

FAM = {m: f for q in (LLM, EMB) for f, ms in q.items() for m in ms}
PAR = {m: p for q in (LLM, EMB) for ms in q.values() for m, p in ms.items()}


def kind(r: str) -> str:
    if r.startswith("lexical/"):
        w = r[8:]
        return {"counts": "word counts", "tfidf_wt": "TF-IDF"}.get(w) or ("word vectors" if w.endswith("_mean") else "weighted vectors")
    return "embedding" if r.startswith("emb/") else "LLM"


def text() -> dict:
    P = {}
    for r in map(json.loads, (OUT / "text.jsonl").read_text().splitlines()):
        P.setdefault(f"{r['set']}|{r['condition']}", {})[r["a"], r["b"]] = r["raw"] - r["null"]
    res = {}
    for q, p in P.items():
        g = {}
        for (a, b), x in p.items():
            ka, kb = sorted((kind(a), kind(b)), key=["LLM", "embedding", "word counts", "TF-IDF", "word vectors", "weighted vectors"].index)
            g.setdefault(f"{ka} - {kb}", []).append(x)
            if ka == kb and ka in ("LLM", "embedding"):
                same = FAM[a.split("/", 1)[1]] == FAM[b.split("/", 1)[1]]
                g.setdefault(f"{ka} - {kb}, {'same' if same else 'other'} family", []).append(x)
        e = {"groups": {k: [float(np.median(v)), float(min(v)), float(max(v)), len(v)] for k, v in g.items()}}
        s = lambda a, b: p.get((a, b), p.get((b, a)))  # noqa: B023, E731
        w, emb = slope_weights(LLM), [f"emb/{m}" for f in EMB.values() for m in f]
        ls = {m: float(np.mean([s(f"llm/{m}", x) for x in emb])) for m in w}
        words = {k: {m: float(np.mean([s(f"llm/{m}", f"lexical/{x}") for x in xs])) for m in w} for k, xs in (("word counts", ["counts"]), ("TF-IDF", ["tfidf_wt"]), ("word vectors", [f"{v}_mean" for v in VEC]))}
        e["LLM slope towards"] = {k: sum(w[m] * v[m] for m in w) for k, v in {"embedding": ls, **words}.items()}
        e["LLM slope towards by family"] = {f: sum(x * ls[m] for m, x in slope_weights({f: ms}).items()) for f, ms in LLM.items()}
        big, small = [m for m in FAM if m in ls and PAR[m] > 6.5], [m for m in ls if PAR[m] < 1.8]
        e["LLM - LLM, other family, by size"] = {n: float(np.mean([s(f"llm/{a}", f"llm/{b}") for a, b in combinations(ms, 2) if FAM[a] != FAM[b]])) for n, ms in (("below 1.8B", small), ("above 6.5B", big))}
        res[q] = e
    return res


def shared() -> dict:
    """At each representation's best cell: share of the ten nearest captions with a content stem in common, and share of either kind that is
    among the ten nearest images."""
    res = {}
    reps = {"LLM": [rep(m) for f in LLM.values() for m in f], "embedding": [rep(m) for f in EMB.values() for m in f], "word counts": ["lexical/counts"], "TF-IDF": ["lexical/tfidf_wt"],
            "word vectors": [f"lexical/{v}_mean" for v in VEC]}  # fmt: skip
    for s in ("coco/c1", "wit/orig"):
        free = C.allowed_for(s, C.texts_of(Path("results/exp-036-regime-ladder"), s), "disjoint").numpy()  # no content stem in common
        n, rows = len(free), {}
        i = np.arange(n)[:, None]
        for v in NOCAP:
            cell, top = {}, {}
            for d in (X52, OUT / "a", OUT / "b"):
                name = f"{s.replace('/', '_')}_all_{v}"
                for r in map(json.loads, (d / "rows" / f"{name}.jsonl").read_text().splitlines()):
                    if r["k"] == 10:
                        cell[r["rep"]] = r["cell"][1]
                with np.load(d / "top10" / f"{name}.npz") as z:
                    top |= {q: z[q] for q in z.files if q != "vision" and "_nofw" not in q}
                    vis = z["vision"]
            for q in {x for xs in reps.values() for x in xs}:
                t = top[q].astype(int)
                hit = np.zeros((n, n), bool)
                hit[i, vis[cell[q]].astype(int)] = True
                nw, ok = free[i, t], hit[i, t]
                rows.setdefault(q, []).append([1 - nw.mean(), ok[~nw].mean(), ok[nw].mean() if nw.any() else 0, (ok & nw).sum() / n, ok.sum() / n])
        m = {q: np.mean(x, 0) for q, x in rows.items()}
        res[s] = {k: [np.mean([m[q] for q in qs], 0).tolist(), np.min([m[q] for q in qs], 0).tolist(), np.max([m[q] for q in qs], 0).tolist()] for k, qs in reps.items()}
        res[s]["chance"] = float(10 / (n - 1))
        res[s]["models"] = {q: x.tolist() for q, x in m.items()}
    return res


def main() -> None:
    res = {"text": text(), "shared": shared()}
    (OUT / "agree.json").write_text(json.dumps(res))
    for q, e in res["text"].items():
        print(f"\n== {q}")
        for k, x in e["groups"].items():
            print(f"   {k:46s} median {x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}] n {x[3]}")
        print("   LLM slope per tenfold parameters towards", {k: round(v, 3) for k, v in e["LLM slope towards"].items()}, "embedding, by family", {k: round(v, 3) for k, v in e["LLM slope towards by family"].items()})
        print("   LLM - LLM, other family", {k: round(v, 3) for k, v in e["LLM - LLM, other family, by size"].items()})
    for s, e in res["shared"].items():
        print(f"\n== {s}: neighbours sharing a content word | confirmed if sharing | confirmed if not | confirmed non-sharing per caption | confirmed per caption (chance {e['chance']:.4f})")
        for k in ("word counts", "TF-IDF", "word vectors", "LLM", "embedding"):
            print(f"   {k:14s}" + "  ".join(f"{a:.3f} [{b:.3f},{c:.3f}]" for a, b, c in zip(*e[k], strict=True)))


if __name__ == "__main__":
    main()
