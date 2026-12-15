"""exp-043, GPU part: the missing rungs of the lexical ladder, and nouns / word classes.

Same measures, permutations (seed 0) and tie rule as exp-036. Every rung is one text 'layer'; CKA
goes through its n x n Gram, so the vocabulary size does not matter.

`ladder`: four caption sets x five vision models. Word vectors (GloVe 2024, fastText) and random
Gaussian word vectors, unweighted and weighted by count x WikiText IDF. `counts`, `tfidf_wt`,
`tfidf_wt_raw`, `glove_mean` and `glove_wt` are recomputed and must equal the stored E1 rows.
`words`: masks and word classes of `prepare.py`, TF-IDF (WikiText IDF) and GloVe weighted, against
DINOv2 and CLIP.

    uv run python experiments/exp-043-lexical-ladder/run.py ladder,words --prep <dir> --e1 <dir> \\
        --vectors <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import gzip
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp-036-regime-ladder"))
import run as R36
import run_fixed as RF
import scorer as SC

SETS = [("coco", "c1"), ("wit", "orig"), ("docci", "dfull"), ("wit", "gfull")]
VECTORS = {"glove24": "glove.2024.dolma.300d.zip", "fasttext": "crawl-300d-2M.vec.zip"}
CHECK = ["counts", "tfidf_wt", "tfidf_wt_raw", "glove_mean", "glove_wt"]


def read_vectors(path: Path, words: set[str], dim: int = 300) -> dict[str, np.ndarray]:
    """Rows of `words` from a zipped text file. Cased entries are lowercased; the exact lowercase
    entry wins, else the first (most frequent) cased form."""
    exact, cased = {}, {}
    with zipfile.ZipFile(path) as z:
        name = max(z.namelist(), key=lambda n: z.getinfo(n).file_size)
        with z.open(name) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8", newline="\n", errors="replace"):
                w = line.split(" ", 1)[0]
                low = w.lower()
                if low not in words or (low in exact and w != low) or (w != low and low in cased):
                    continue
                v = np.array(line.rstrip().split(" ")[-dim:], dtype=np.float32)
                if len(v) == dim:
                    (exact if w == low else cased).setdefault(low, v)
    return {**cased, **exact}


def pooled(x, w, words, table: dict[str, np.ndarray] | np.ndarray):
    """(unweighted, weighted) sums of word vectors; words without a vector count as zero (E1)."""
    if isinstance(table, dict):
        m = np.zeros((len(words), 300), dtype=np.float32)
        for i, t in enumerate(words):
            if t in table:
                m[i] = table[t]
    else:
        m = table
    return np.ascontiguousarray(x @ m, dtype=np.float32), np.ascontiguousarray((x @ w) @ m, dtype=np.float32)


def ladder_features(texts, idf, glove, new: dict, randoms: bool = True) -> dict:
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import CountVectorizer

    feats = RF.rung_features(texts, idf, glove)
    out = {r: feats[r] for r in CHECK}
    cv = CountVectorizer(lowercase=True, dtype=np.float32)
    x = cv.fit_transform(texts)
    words = cv.get_feature_names_out()
    w = sp.diags(np.array([idf[t] for t in words], dtype=np.float32))
    for name, table in new.items():
        out[f"{name}_mean"], out[f"{name}_wt"] = pooled(x, w, words, table)
    for d, seeds in ((300, range(5)), (4096, range(1))) if randoms else ():
        for s in seeds:
            table = np.random.default_rng(s).standard_normal((len(words), d), dtype=np.float32)
            out[f"rand{d}_{s}_mean"], out[f"rand{d}_{s}_wt"] = pooled(x, w, words, table)
    return out


class Rungs:
    """Neighbour lists and centred unit Grams of several single-layer rungs (scorer.TextRep's
    interface for knn_items)."""

    def __init__(self, feats: list):
        idx, grams, self.tr = [], [], []
        for x in feats:
            u = R36._dense_unit(x).cuda()
            idx.append(SC.knn_indices(u, max(SC.KS), SC.TIE_SEED))
            c = SC._centred64(u) if u.shape[1] <= 8192 else (u - u.double().mean(0, keepdim=True).float())
            nrm = SC._gram_norm(c)
            grams.append(SC.unit_gram(c))
            self.tr.append(float((c.double() if c.shape[1] <= 8192 else c).pow(2).sum(dtype=torch.float64) / nrm))
            del u, c
        self.idx, self.grams = torch.stack(idx)[None], torch.stack(grams)  # [1, R, n, k], [R, n, n]
        self.S, self.L, self.n = 1, len(feats), feats[0].shape[0]


@torch.no_grad()
def score(t, rep: Rungs, perms: list) -> list[dict]:
    items = SC.knn_items(t, rep)  # [ks, R, Lv, n]
    knn, cka = items.mean(-1).cpu(), SC.gram_dots(rep.grams, t.grams).cpu()
    mu0 = torch.tensor([[a * tr / ((t.n - 1) * nr) for tr, nr in zip(t.tr, t.nrm, strict=True)] for a in rep.tr], dtype=torch.float64)
    nk = torch.stack([SC.knn_items(t, rep, p).mean(-1).max(-1).values.cpu() for p in perms])
    nc = torch.stack([SC.gram_dots(rep.grams, t.grams[:, p][:, :, p]).max(-1).values.cpu() for p in perms])
    return [{"knn": knn[:, i : i + 1], "cka": cka[i : i + 1], "cka_mu0": mu0[i : i + 1], "knn_nullmax": nk[:, :, i],
             "knn_nullmax0": nk[:, :, i], "cka_nullmax": nc[:, i], "cka_nullmax0": nc[:, i], "items": items[:, i]}
            for i in range(rep.L)]  # fmt: skip


def permutations(n: int, count: int) -> list:
    gen = torch.Generator().manual_seed(0)
    return [torch.randperm(n, generator=gen).cuda() for _ in range(count)]


def append(path: Path, rows: list[dict]) -> None:
    with path.open("a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))


def done(path: Path, *keys) -> set:
    return {tuple(r[k] for k in keys) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()


def check_rows(rows: list[dict], e1: Path) -> dict:
    stored = {(r["dataset"], r["set"], r["target"], r["rung"]): r
              for r in map(json.loads, (e1 / "rows-fixed.jsonl").read_text().splitlines())}  # fmt: skip
    worst = {}
    for r in rows:
        if r["rung"] not in CHECK:
            continue
        s = stored[r["dataset"], r["set"], r["target"], r["rung"]]
        for m, a, b, tol in [("knn10", r["knn"]["10"], s["knn"]["10"], 2e-3), ("cka", r["cka"], s["cka"], 1e-4),
                             ("knn10 null", r["knn10_nullmax"], s["knn10_nullmax"], 2e-3),
                             ("cka null", r["cka_nullmax"], s["cka_nullmax"], 1e-4)]:  # fmt: skip
            d = float(np.abs(np.array(a) - np.array(b)).max())
            worst[m] = max(worst.get(m, 0), d)
            assert d < tol, f"{r['rung']} {m} differs from E1 by {d}: {r['dataset']}/{r['set']}/{r['target']}"
    return worst


def load_texts(prep: Path) -> dict:
    with gzip.open(prep / "texts.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)


def glove_index() -> dict:
    R29 = R36._module("exp029_run", R36.ROOT / "exp-029-ood-word-vectors" / "run.py")
    gv, ge = R29.load_glove()
    m = {}
    for i, w in enumerate(gv[1:]):
        m.setdefault(str(w), i)
    return {"glove": (m, ge[1:])}


def stage_ladder(a, texts, idf, glove) -> None:
    path = a.out / "ladder.jsonl"
    have = done(path, "dataset", "set", "target")
    vocab = set(idf)
    new, cover = {}, {}
    for k, f in VECTORS.items():
        new[k] = read_vectors(a.vectors / f, vocab)
        R36.log(f"{k}: {len(new[k])} of {len(vocab)} words")
    for ds, cset in SETS:
        todo = [k for k in R36.PREP.VISION if (ds, cset, k) not in have]
        if not todo:
            continue
        t0 = time.time()
        tx = texts[f"{ds}/{cset}/intact"]
        feats = ladder_features(tx, idf, glove, new)
        rungs = list(feats)
        rep = Rungs([feats[r] for r in rungs])
        toks = [w for t in tx for w in RF_tokens(t)]
        cover[f"{ds}/{cset}"] = {k: float(np.mean([w in v for w in toks])) for k, v in {**new, "glove": glove["glove"][0]}.items()}
        (a.out / "coverage.json").write_text(json.dumps(cover, indent=1))
        perms = permutations(rep.n, a.perms)
        R36.log(f"{ds}/{cset}: {len(rungs)} rungs ready, {time.time() - t0:.0f}s")
        for key in todo:
            t1 = time.time()
            t, _ = RF.load_target(a.e1 / "data", ds, key)
            res = score(t, rep, perms)
            rows = [R36.grid_row({"dataset": ds, "set": cset, "rung": r, "cells": R36.cells_of(x, t.n)}, t, x, a.perms)
                    for r, x in zip(rungs, res, strict=True)]  # fmt: skip
            worst = check_rows(rows, a.e1)
            append(path, rows)
            f = a.out / "items" / f"{ds}_{cset}_{key}.npz"
            f.parent.mkdir(exist_ok=True)
            np.savez_compressed(f, **{r: x["items"].half().cpu().numpy() for r, x in zip(rungs, res, strict=True) if r not in CHECK})
            R36.log(f"  {key}: {time.time() - t1:.0f}s, GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB, vs E1 {worst}")
            del t, res
            gc.collect()
            torch.cuda.empty_cache()
        del rep, feats
        torch.cuda.empty_cache()


def RF_tokens(text: str) -> list[str]:
    import re

    return re.findall(r"(?u)\b\w\w+\b", text.lower())


def stage_words(a, texts, idf, glove) -> None:
    """Every caption variant x {TF-IDF, GloVe weighted}; 8 variants (16 rungs) at a time."""
    path = a.out / "words.jsonl"
    have = done(path, "dataset", "set", "variant", "target")
    for ds, cset in SETS:
        names = [k.split("/", 2)[2] for k in texts if k.startswith(f"{ds}/{cset}/")]
        targets = {k: RF.load_target(a.e1 / "data", ds, k)[0] for k in ("dinov2g", "cliph")}
        for s in range(0, len(names), 8):
            part = [v for v in names[s : s + 8] if any((ds, cset, v, k) not in have for k in targets)]
            if not part:
                continue
            t0 = time.time()
            feats, keys = [], []
            for v in part:
                f = RF.rung_features(texts[f"{ds}/{cset}/{v}"], idf, glove)
                feats += [f["tfidf_wt"], f["glove_wt"]]
                keys += [(v, "tfidf_wt"), (v, "glove_wt")]
            rep = Rungs(feats)
            perms = permutations(rep.n, a.word_perms)
            for t in targets.values():
                res = score(t, rep, perms)
                append(path, [R36.grid_row({"dataset": ds, "set": cset, "variant": v, "rung": r}, t, x, a.word_perms)
                              for (v, r), x in zip(keys, res, strict=True)])  # fmt: skip
            R36.log(f"words {ds}/{cset} {part[0]}..{part[-1]}: {time.time() - t0:.0f}s, "
                    f"GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
            del rep, feats
            gc.collect()
            torch.cuda.empty_cache()
        del targets
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages")
    p.add_argument("--prep", type=Path, required=True)
    p.add_argument("--e1", type=Path, required=True, help="exp-036 results folder (data/, rows-fixed.jsonl)")
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--word-perms", type=int, default=50, help="null mean only; its SE is sd/sqrt(50)")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    texts = load_texts(a.prep)
    z = json.loads((a.prep / "wikitext103_df.json").read_text())
    idf = RF.wikitext_idf(list(z["df"]), a.prep / "wikitext103_df.json")
    glove = glove_index()
    for s in a.stages.split(","):
        R36.log(f"=== {s}")
        {"ladder": stage_ladder, "words": stage_words}[s](a, texts, idf, glove)


if __name__ == "__main__":
    main()
