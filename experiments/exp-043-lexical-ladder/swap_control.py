"""exp-043: the word-pair control of exp-033's per-image swap test, with WikiText weights.

exp-033 used TF-IDF of 1-2-grams with IDF and vocabulary (min_df = 2) from the evaluation captions.
Here: sublinear TF x IDF from WikiText-103 paragraphs, for single words and for pairs, English stop
words removed as before. All pairs are kept, so the reader notices every swap (`pairs5`: only pairs
found in at least 5 paragraphs). The vision layer is the one with the highest mean over P1, P2, N
and S, exp-033's rule. Penalty and bootstrap: peritem.py's functions. The old numbers are
recomputed first as a check of this script. LLM rows do not change.

    uv run python experiments/exp-043-lexical-ladder/swap_control.py --out results/exp-043-lexical-ladder
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parent.parent
CONDS = ("P1", "P2", "N", "S")
KW = {"lowercase": True, "stop_words": "english", "ngram_range": (1, 2)}


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def wikitext_df(terms: list[str], cache: Path) -> tuple[int, dict[str, int]]:
    if cache.exists():
        z = json.loads(cache.read_text())
        if set(terms) <= set(z["df"]):
            return z["N"], z["df"]
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(**KW, vocabulary=terms, binary=True)
    df, n = np.zeros(len(terms)), 0
    for i in range(2):
        f = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/train-0000{i}-of-00002.parquet", repo_type="dataset")
        docs = [x for x in pq.read_table(f)["text"].to_pylist() if len(x) > 50]
        for s in range(0, len(docs), 50_000):
            df += np.asarray(cv.transform(docs[s : s + 50_000]).sum(0)).ravel()
        n += len(docs)
    z = {"N": n, "df": dict(zip(terms, df.astype(int).tolist(), strict=True))}
    cache.write_text(json.dumps(z))
    return z["N"], z["df"]


def features(texts: dict[str, list[str]], N: int, df: dict[str, int], min_pair: int) -> dict[str, torch.Tensor]:
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize

    terms = sorted(CountVectorizer(**KW).fit([x for t in texts.values() for x in t]).vocabulary_)
    terms = [t for t in terms if " " not in t or df[t] >= min_pair]
    idf = sp.diags([np.log((1 + N) / (1 + df[t])) + 1 for t in terms])
    out = {}
    for c, t in texts.items():
        x = CountVectorizer(**KW, vocabulary=terms, dtype=np.float32).transform(t)
        x.data = 1 + np.log(x.data)
        out[c] = torch.from_numpy(normalize(x @ idf).toarray().astype(np.float32))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exp033", type=Path, default=EXP.parent / "results/exp-033-meaning-reorder")
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    from sklearn.feature_extraction.text import CountVectorizer

    PI = module("exp033_peritem", EXP / "exp-033-meaning-reorder" / "peritem.py")
    R33 = module("exp033_run", EXP / "exp-033-meaning-reorder" / "run.py")
    M16 = module("exp016_measure", EXP / "exp-016-positive-controls" / "measure.py")
    sets = json.loads((a.exp033 / "items.json").read_text(encoding="utf-8"))
    old = {(r["set"], r["target"]): r for r in json.loads((a.exp033 / "peritem.json").read_text()) if r["llm"] == "ngram"}
    terms = sorted(CountVectorizer(**KW).fit([x[c] for s in PI.SETS for x in sets[s] for c in CONDS]).vocabulary_)
    N, df = wikitext_df(terms, a.out / "swap_wikitext103_df.json")
    pairs = [t for t in terms if " " in t]
    print(f"{len(terms)} terms, {len(pairs)} pairs, {np.mean([df[t] >= 5 for t in pairs]):.2f} of them in >= 5 paragraphs")
    vit = {}
    for t in ("dino", "clip"):
        obj = torch.load(a.exp033 / "vit" / f"{t}.pt", weights_only=False)
        vit[t] = (*M16.prepared_layers(a.exp033 / "vit" / f"{t}.pt"), {f: i for i, f in enumerate(obj["files"])})
    res = []
    for s in PI.SETS:
        items = sets[s]
        texts = {c: [x[c] for x in items] for c in CONDS}
        readers = {"eval_idf": R33.lexical_by_condition(texts, "ngram"), "wikitext": features(texts, N, df, 0),
                   "wikitext_pairs5": features(texts, N, df, 5)}  # fmt: skip
        for reader, f in readers.items():
            kx = {c: PI.knn(f[c], 10) for c in CONDS}
            for t, (layers, names, pos) in vit.items():
                rows = torch.as_tensor([pos[x["filename"]] for x in items])
                mm = []
                for y in layers:
                    ky = PI.knn(y[rows].float(), 10)
                    mm.append({c: PI.overlap(kx[c], ky) for c in CONDS})
                v = int(np.argmax([np.mean([m[c].mean() for c in CONDS]) for m in mm]))
                if reader == "eval_idf":
                    v = names.index(old[s, t]["vit_layer"])
                m = mm[v]
                d = {c: np.round((1 - PI.overlap(kx[c], kx["P1"])) * 10).astype(int) for c in ("P2", "N")}
                loss = {c: m["P1"] - m[c] for c in ("P2", "N")}
                key = {c: d[c] * 1000 + np.round(m["P1"] * 10).astype(int) for c in d}
                pen, cover = PI.penalty(key["N"], loss["N"], key["P2"], loss["P2"])
                rng, bs, n = np.random.default_rng(0), [], len(items)
                for _ in range(a.boot):
                    i = rng.integers(0, n, n)
                    bs.append(PI.penalty(key["N"][i], loss["N"][i], key["P2"][i], loss["P2"][i])[0])
                ci = np.nanpercentile(bs, [2.5, 97.5]).tolist()
                r = {"set": s, "reader": reader, "target": t, "n": n, "vit_layer": names[v], "penalty_d_and_p1": float(pen),
                     "ci_d_and_p1": ci, "overlap": cover, "mean_d": {c: float(d[c].mean() / 10) for c in d},
                     "mean_loss": {c: float(loss[c].mean()) for c in loss}, "P1": float(m["P1"].mean())}  # fmt: skip
                res.append(r)
                o = old[s, t]
                print(f"{s:13s} {reader:16s} {t}: {pen:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] d P2/N {r['mean_d']['P2']:.2f}/{r['mean_d']['N']:.2f}"
                      f" | stored eval-idf {o['penalty_d_and_p1']:+.3f}", flush=True)
    (a.out / "swap_control.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
