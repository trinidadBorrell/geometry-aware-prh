"""E1/E2 text baselines fixed outside the evaluation captions (protocol changelog 2026-12-11).

No rung sees the evaluation captions' word distribution: word weights come from WikiText-103
(raw, train; one paragraph over 50 characters is one document), word vectors from general text.
    counts        raw word counts
    tfidf_wt      sublinear TF x WikiText IDF
    glove_wt, wiki300_wt, web300_wt    word vectors, mean weighted by count x WikiText IDF
    bow, tfidf_wt_raw, glove_mean      sensitivity (bow also checks this code against stored rows)

`e1`: the four caption regimes x 5 vision models. Same measures, permutations (seed 0) and
jackknife blocks as `run.py`, so rows and per-item overlaps pair with the stored LLM ones. All
rungs are scored together against one vision model at a time. Writes rows-fixed.jsonl and items/.
`e2`: WIT-1024 and COCO-1024 x PRH's 17 vision models with `geoprh.prh_calibration`'s own scorer.
No clamp on the text side: the 95% quantile of a sparse vector is 0. Both sides are put in one
random row order, so tied neighbours are not broken by dataset order.

    uv run python experiments/exp-036-regime-ladder/run_fixed.py e1 --out <E1 folder> --exp029 <dir>
    uv run python experiments/exp-036-regime-ladder/run_fixed.py e2 --out <folder> --exp029 <dir> \\
        --wit-texts <json> --coco-texts <json> --wit-root <cache> --coco-root <cache>
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R36  # noqa: E402
import scorer as SC  # noqa: E402

MAIN = ["counts", "tfidf_wt", "glove_wt", "wiki300_wt", "web300_wt"]
SENS = ["bow", "tfidf_wt_raw", "glove_mean"]


# ---------------------------------------------------------------- features


def wikitext_idf(words: list[str], cache: Path) -> dict[str, float]:
    """Smoothed IDF ln((1 + N)/(1 + df)) + 1 from WikiText-103 paragraphs, for `words`."""
    if cache.exists():
        z = json.loads(cache.read_text())
        if set(words) <= set(z["df"]):
            return {w: float(np.log((1 + z["N"]) / (1 + z["df"][w])) + 1) for w in words}
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from sklearn.feature_extraction.text import CountVectorizer

    words = sorted(set(words))
    cv = CountVectorizer(lowercase=True, vocabulary=words, binary=True)
    df, n = np.zeros(len(words)), 0
    for i in range(2):
        f = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/train-0000{i}-of-00002.parquet",
                            repo_type="dataset")  # fmt: skip
        docs = [x for x in pq.read_table(f)["text"].to_pylist() if len(x) > 50]
        for s in range(0, len(docs), 100_000):
            df += np.asarray(cv.transform(docs[s : s + 100_000]).sum(0)).ravel()
        n += len(docs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"N": n, "df": dict(zip(words, df.tolist(), strict=True))}))
    return {w: float(np.log((1 + n) / (1 + d)) + 1) for w, d in zip(words, df, strict=True)}


def vocabulary(*text_sets: list[str]) -> list[str]:
    from sklearn.feature_extraction.text import CountVectorizer

    return sorted(set().union(*[CountVectorizer(lowercase=True).fit(t).vocabulary_ for t in text_sets]))


def load_vectors(exp029: Path) -> dict:
    """name -> (word -> row, [V, 300]); general text only."""
    R29 = R36._module("exp029_run", R36.ROOT / "exp-029-ood-word-vectors" / "run.py")
    gv, ge = R29.load_glove()
    out = {"glove": (gv[1:], ge[1:])}
    for name in ("wiki", "web"):
        hits = sorted(exp029.glob(f"vectors/*{name}*10x*.npz"))
        assert len(hits) == 1, f"expected one {name} 10x fit, found {hits}"
        z = np.load(hits[0])
        out[f"{name}300"] = ([str(w) for w in z["vocab"]], z["vecs"][:, :300].astype(np.float32))
        R36.log(f"{name}300: {hits[0].name}, {len(z['vocab'])} words")
    index = {}
    for name, (words, vecs) in out.items():
        m = {}
        for i, w in enumerate(words):
            m.setdefault(str(w), i)
        index[name] = (m, vecs)
    return index


def rung_features(texts: list[str], idf: dict[str, float], vectors: dict) -> dict:
    """rung -> [n, d] (scipy sparse or numpy), rows not yet normalised."""
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(lowercase=True, dtype=np.float32)
    x = cv.fit_transform(texts)  # raw counts; the vocabulary is only a list of columns
    words = cv.get_feature_names_out()
    w = sp.diags(np.array([idf[t] for t in words], dtype=np.float32))
    sub, binary = x.copy(), x.copy()
    sub.data, binary.data = 1 + np.log(sub.data), np.ones_like(binary.data)
    out = {"counts": x, "tfidf_wt": sub @ w, "bow": binary, "tfidf_wt_raw": x @ w}
    for name, (row, vecs) in vectors.items():
        m = np.zeros((len(words), vecs.shape[1]), dtype=np.float32)
        hit = np.array([row.get(t, -1) for t in words])
        m[hit >= 0] = vecs[hit[hit >= 0]]
        out[f"{name}_wt"] = np.ascontiguousarray((x @ w) @ m, dtype=np.float32)
        if name == "glove":
            out["glove_mean"] = np.ascontiguousarray(x @ m, dtype=np.float32)
    return out


# ---------------------------------------------------------------- E1


@torch.no_grad()
def score_rungs(t, rep, n_perm: int) -> list[dict]:
    """`scorer.score` for single-layer rungs held as the 'layers' of one TextRep: each rung gets
    its own null of the max over vision layers, from the same permutations as `scorer.score`."""
    dev = t.ranks.device
    items = SC.knn_items(t, rep)  # [ks, rungs, Lv, n]
    knn, cka, mu0 = items.mean(-1).cpu(), SC.cka_grid(t, rep).cpu(), SC.cka_null_grid(t, rep)
    gen = torch.Generator().manual_seed(0)
    perms = [torch.randperm(rep.n, generator=gen).to(dev) for _ in range(n_perm)]
    tg = torch.stack([SC.unit_gram(x.to(dev)) for x in rep.xc[0]])
    nk, nc = [], []
    for p in perms:
        nk.append(SC.knn_items(t, rep, p).mean(-1).max(-1).values.cpu())  # [ks, rungs]
        nc.append(SC.gram_dots(tg, t.grams[:, p][:, :, p]).max(-1).values.cpu())  # [rungs]
    nk, nc = torch.stack(nk), torch.stack(nc)
    del tg
    out = []
    for i in range(rep.L):
        out.append({"items": items[:, i : i + 1], "knn": knn[:, i : i + 1], "cka": cka[i : i + 1],
                    "cka_mu0": mu0[i : i + 1], "knn_nullmax": nk[:, :, i], "knn_nullmax0": nk[:, :, i],
                    "cka_nullmax": nc[:, i], "cka_nullmax0": nc[:, i]})  # fmt: skip
    return out


def load_target(data: Path, ds: str, key: str):
    M16 = R36._module("exp016_measure", R36.ROOT / "exp-016-positive-controls" / "measure.py")
    index = json.loads((data / "vision_index.json").read_text())
    layers, names = M16.prepared_layers(Path(index[f"{key}/{ds}_eval"]))
    return SC.Target.build(key, layers[:7], names[:7], "cuda"), layers[:7]


def check_bow(rows: list[dict], out: Path) -> None:
    """The recomputed bow rows must equal run.py's stored ones (grids and nulls). Mutual kNN up to
    5e-4: 73% of COCO captions tie at the 10th neighbour under bow, and rounding orders ties
    differently on another GPU (the nearly tie-free tfidf rung reproduces to 5e-7)."""
    stored = {}
    for f in out.glob("rows-*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["rung"] == "bow" and r["role"] == "eval" and "fixed" not in f.name:
                stored[(r["dataset"], r["set"], r["target"])] = r
    for r in rows:
        s = stored.get((r["dataset"], r["set"], r["target"]))
        assert s is not None, f"no stored bow row for {r['dataset']}/{r['set']}/{r['target']}"
        for what, a, b, tol in [("knn", r["knn"]["10"], s["knn"]["10"], 5e-4), ("cka", r["cka"], s["cka"], 1e-4),
                                ("knn null", r["knn10_nullmax"], s["knn10_nullmax"], 5e-4),
                                ("cka null", r["cka_nullmax"], s["cka_nullmax"], 1e-4)]:  # fmt: skip
            d = float(np.abs(np.array(a) - np.array(b)).max())
            assert d < tol, f"bow {what} differs from the stored row by {d}: {r['dataset']}/{r['set']}/{r['target']}"
    R36.log(f"bow check: {len(rows)} rows equal the stored ones")


def stage_e1(a) -> None:
    import pandas as pd

    data = a.out / "data"
    sets = {ds: pd.read_parquet(data / f"captions_{ds}_eval.parquet") for ds in a.datasets}
    vocab = vocabulary(*[df[c].tolist() for df in sets.values() for c in df.columns])
    idf = wikitext_idf(vocab, a.out / "data" / "wikitext103_df.json")
    vectors = load_vectors(a.exp029)
    store = R36.Store(a.out, "fixed")
    fixed_done = set()
    if store.rows.exists():
        fixed_done = {(r["dataset"], r["set"]) for r in map(json.loads, store.rows.read_text().splitlines())}
    for ds, caps in sets.items():
        for cset in caps.columns:
            if (ds, cset) in fixed_done:
                continue
            t0 = time.time()
            feats = rung_features(caps[cset].tolist(), idf, vectors)
            rungs = MAIN + SENS
            idx, xs = [], []
            for r in rungs:
                x = feats[r]
                idx.append(SC.knn_indices(R36._dense_unit(x).cuda(), max(SC.KS), SC.TIE_SEED))
                xs.append(R36.gram_factor(x) if x.shape[1] > x.shape[0] else R36._dense_unit(x))
            rep = SC.TextRep([xs], "cuda", idx=torch.stack(idx)[None])
            R36.log(f"{ds} {cset}: features {time.time() - t0:.0f}s")
            rows, items = {r: [] for r in rungs}, {r: {} for r in rungs}
            for key in R36.PREP.VISION:
                t1 = time.time()
                t, layers = load_target(data, ds, key)
                res = score_rungs(t, rep, a.perms)
                cells = [R36.cells_of(x, t.n) for x in res]
                jk = SC.cka_jackknife(t, rep, [(i, c["cka"][1]) for i, c in enumerate(cells)])
                for i, r in enumerate(rungs):
                    c = cells[i]
                    row = R36.grid_row({"dataset": ds, "role": "eval", "set": cset, "rung": r, "cells": c,
                                        "dim": int(feats[r].shape[1])}, t, res[i], a.perms)  # fmt: skip
                    row["cka_jackknife"] = {"cell": list(c["cka"]), "values": R36._r(jk[(i, c["cka"][1])])}
                    rows[r].append(row)
                    items[r][f"{key}__knn"] = res[i]["items"][:, 0].half().cpu().numpy()
                if ds == "coco" and key == "dinov2g":  # float64 check, features not the Gram factor
                    R36.check_first(t_layers(t, layers), [R36._dense_unit(feats["tfidf_wt"])], res[1], {}, "coco tfidf_wt")
                R36.log(f"  {key}: {time.time() - t1:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
                del t, res
                gc.collect()
                torch.cuda.empty_cache()
            check_bow(rows.pop("bow"), a.out)
            items.pop("bow")
            for r in rows:
                store.write(rows[r], items[r], (ds, "eval", cset, r))
            del rep
            torch.cuda.empty_cache()


@torch.no_grad()
def stage_ties(a) -> None:
    """Protocol section 10: mutual kNN of the count-based rungs under 20 random tie-breaks (the
    rows use tie_seed = 0). One max-over-vision-layers value per seed; no nulls."""
    import pandas as pd

    data, out = a.out / "data", {}
    sets = {ds: pd.read_parquet(data / f"captions_{ds}_eval.parquet") for ds in a.datasets}
    idf = wikitext_idf(vocabulary(*[df[c].tolist() for df in sets.values() for c in df.columns]),
                       data / "wikitext103_df.json")  # fmt: skip
    for ds, caps in sets.items():
        lists = {}
        for cset in caps.columns:
            f = rung_features(caps[cset].tolist(), idf, {})
            for r in ("counts", "tfidf_wt", "bow"):
                x = R36._dense_unit(f[r]).cuda()
                lists[cset, r] = torch.stack([SC.knn_indices(x, max(SC.KS), s).cpu() for s in range(20)])
                del x
        for key in R36.PREP.VISION:
            t, _ = load_target(data, ds, key)
            for (cset, r), idx in lists.items():
                v = []
                for s in range(20):
                    rep = type("Idx", (), {"idx": idx[s].cuda()[None, None], "n": idx.shape[1], "L": 1, "S": 1})
                    v.append(SC.knn_items(t, rep).mean(-1)[:, 0].max(-1).values.tolist())
                out[f"{ds}/{cset}/{key}/{r}"] = v  # [20][k = 10, 100]
            del t
            gc.collect()
            torch.cuda.empty_cache()
        R36.log(f"ties {ds} done")
    (a.out / "fixed_ties.json").write_text(json.dumps(out))


def t_layers(t, layers):
    t.layers = layers
    return t


# ---------------------------------------------------------------- E2


def stage_e2(a) -> None:
    from geoprh import activation_cache as ac
    from geoprh import prh_calibration as PC

    specs = PC.parse_specs("mutual_knn,cka_lin", "10")
    conds = {"wit": (a.wit_texts, a.wit_root, "minhuh/prh", "wit_1024"),
             "coco": (a.coco_texts, a.coco_root, "coco", "coco_val2017_1024")}  # fmt: skip
    texts = {k: json.loads(v[0].read_text()) for k, v in conds.items() if v[0]}
    idf = wikitext_idf(vocabulary(*texts.values()), a.out / "wikitext103_df_e2.json")
    vectors = load_vectors(a.exp029)
    _, lvms, _ = PC.available("val", a.wit_root, "minhuh/prh", "wit_1024")
    for ds, tx in texts.items():
        _, root, dataset, subset = conds[ds]
        n = len(tx)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
        f_out = a.out / ds / "pairs.jsonl"
        f_out.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["rung"], r["lvm"]) for r in map(json.loads, f_out.read_text().splitlines())} if f_out.exists() else set()
        feats = rung_features(tx, idf, vectors)
        text = {r: PC._caches(F.normalize(R36._dense_unit(feats[r])[perm].cuda(), dim=-1)[:, None], specs) for r in MAIN + SENS}
        var = ac.Variant(dataset=dataset, subset=subset, pool="cls", caption_idx=None, modality="vision")
        for lvm in lvms:
            if not ac.cached_layers(root, lvm, var):
                R36.log(f"[skip] {ds}: {lvm} not cached under {root}")
                continue
            vf = PC._layers(lvm, var, root, 0.95, "cuda")
            assert vf.shape[0] == n
            vis = PC._caches(vf[perm.to(vf.device)], specs)
            for r in MAIN + SENS:
                if (r, lvm) in done:
                    continue
                res = {s.key: PC._calibrate(s, vis, text[r], permutations=a.perms, alpha=0.05, seed=0) for s in specs}
                with f_out.open("a") as fh:
                    fh.write(json.dumps({"rung": r, "lvm": lvm, "dataset": ds, "results": res}) + "\n")
            R36.log(f"{ds} {lvm} done")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["e1", "e2", "ties"])
    p.add_argument("--out", type=Path, required=True, help="e1: the E1 run folder; e2: a new folder")
    p.add_argument("--exp029", type=Path, required=True)
    p.add_argument("--datasets", type=lambda s: s.split(","), default=["coco", "wit", "docci"])
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--wit-texts", type=Path)
    p.add_argument("--coco-texts", type=Path)
    p.add_argument("--wit-root", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--coco-root", type=Path)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    {"e1": stage_e1, "e2": stage_e2, "ties": stage_ties}[a.stage](a)


if __name__ == "__main__":
    main()
