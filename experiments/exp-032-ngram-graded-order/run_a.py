"""exp-032 Part A: n-gram baselines (no LM), scored like exp-029 on D2.

Kernels (per caption set, word-level sklearn TF-IDF, l2 rows, idf from the evaluation captions):
- `Un`: unigrams; `N2`: 1- and 2-grams; `N3`: 1- to 3-grams. Grid: stopwords (english / none) x
  sublinear TF (no / yes) x min_df (1 / 2). With English stopwords sklearn removes them *before*
  forming n-grams, so `stop` n-grams are pairs of adjacent content words.
- `N2c`: bigrams only, stopwords removed first (content-word pairs, no unigrams).
- `SV+N2`: static word vectors from general text (exp-029's saved Wwiki-10x / Wweb-10x caption vectors,
  512 / 1024 dimensions) concatenated with an N2 kernel (each block l2-normalised), i.e. the mean of
  the two kernels.

Scoring needs only each kernel's caption x caption Gram matrix. n-gram vocabularies are far too large
for exp-028's dense feature path, so the Gram is computed exactly from the sparse features
(frequent columns dense, the rest sparse) and the scoring object is built from it (`rep_from_gram`,
identical to exp-022's `Rep(ranks=False, hsic=False)`; `tests/test_ngram_floor.py`). Splits, ViT
targets and measures are exp-028's (`stage_score`): all images and halves A / B of seed 0, so rows join
exp-029's F, static and LLM rows. The first scored kernel, `Un__stop__plain__df1`, is exp-029's
`F__word_nostop`; it must reproduce that stored row within 1e-4 or the job stops.

    uv run python experiments/exp-032-ngram-graded-order/run_a.py --out <dir> --exp016 <dir> \\
        --exp029 <dir>
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R28 = _module("exp028_run", ROOT / "exp-028-spectral-lexical-floor" / "run.py")
CAPTIONS = R28.CAPTIONS  # {"orig": "caption", "gemini": "gemini_caption"}
log = R28.log
CHECK = "Un__stop__plain__df1"  # = exp-029 F__word_nostop
SV_FITS = ("Wwiki-10x", "Wweb-10x")
SV_DIMS = (512, 1024)
DENSE_COLS = 4096


def vectorizer(ngram, stop: bool, sublinear: bool, min_df: int):
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        lowercase=True,
        stop_words="english" if stop else None,
        ngram_range=ngram,
        sublinear_tf=sublinear,
        min_df=min_df,
        norm="l2",
        dtype=np.float32,
    )


def ngram_specs() -> dict[str, tuple]:
    out = {}
    for tag, ngram in (("Un", (1, 1)), ("N2", (1, 2)), ("N3", (1, 3))):
        for stop in (True, False):
            for sub in (False, True):
                for df in (1, 2):
                    name = (
                        f"{tag}__{'stop' if stop else 'all'}__{'sub' if sub else 'plain'}__df{df}"
                    )
                    out[name] = (ngram, stop, sub, df)
    for sub in (False, True):
        out[f"N2c__stop__{'sub' if sub else 'plain'}__df2"] = ((2, 2), True, sub, 2)
    return out


def gram(x, dense_cols: int = DENSE_COLS) -> torch.Tensor:
    """Exact X X^T (float64) of a sparse or dense [n, d] matrix."""
    if not sp.issparse(x):
        t = torch.as_tensor(np.asarray(x), dtype=torch.float64)
        return t @ t.T
    x = sp.csc_matrix(x, dtype=np.float64)
    df = np.diff(x.indptr)
    order = np.argsort(-df)
    d, s = order[:dense_cols], order[dense_cols:]
    xd = torch.from_numpy(x[:, d].toarray())
    k = xd @ xd.T
    del xd
    xs = x[:, s].tocsr()
    if xs.nnz:
        k += torch.from_numpy((xs @ xs.T).toarray())
    return k


def rep_from_gram(k: torch.Tensor, name: str, k_max: int, P1):
    """exp-022 `Rep(layers=[x], ranks=False, hsic=False)` built from K = x x^T instead of x."""
    from geoprh import knn_sweep as ksw
    from geoprh import lexical as lex

    r = P1.Rep.__new__(P1.Rep)
    r.names, r.n, r.g, r.tr, r.h = [name], k.shape[0], [], [], []
    c = lex.centred_unit_gram(k)
    r.tr.append(float(c.trace()))
    r.g.append(c.float())
    del c
    kk = k.float().clone()
    kk.fill_diagonal_(float("-inf"))
    idx = kk.topk(k_max, dim=1).indices
    r.sweep = ksw.SweepCache(ranks=None, idx=torch.stack([idx]))
    return r


def parse(name: str) -> dict:
    fam = name.split("__")[0]
    return {"family": fam, "fit": name}


def stage_kernels(args) -> None:
    import pandas as pd

    d2 = pd.read_parquet(args.exp016 / "d2.parquet", columns=list(CAPTIONS.values()))
    d2 = d2.iloc[: args.limit or R28.N_D2]
    kdir = args.scratch
    kdir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "kernels_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for cap, col in CAPTIONS.items():
        path = kdir / f"ngrams_{cap}.npz"
        if path.exists() and cap in meta:
            log(f"kernels {cap}: already saved")
            continue
        t0 = time.time()
        ev = d2[col].fillna("").tolist()
        mats, info = {}, {}
        for name, spec in ngram_specs().items():
            x = vectorizer(*spec).fit_transform(ev).tocsr()
            mats[name] = x
            info[name] = {"vocab": int(x.shape[1]), "nnz": int(x.nnz)}
        np.savez(path, **{f"{n}__{k}": v for n, x in mats.items() for k, v in _csr(x).items()})
        meta[cap] = info
        meta_path.write_text(json.dumps(meta, indent=1))
        log(
            f"kernels {cap}: {len(mats)} n-gram kernels, {time.time() - t0:.0f}s; vocab "
            + ", ".join(f"{n} {v['vocab']}" for n, v in info.items() if n.endswith("__df2"))
        )


def _csr(x) -> dict:
    return {"data": x.data, "indices": x.indices, "indptr": x.indptr, "shape": np.array(x.shape)}


def load_ngrams(path: Path) -> dict:
    z = np.load(path)
    names = sorted({k.rsplit("__", 1)[0] for k in z.files})
    return {
        n: sp.csr_matrix(
            (z[f"{n}__data"], z[f"{n}__indices"], z[f"{n}__indptr"]), shape=tuple(z[f"{n}__shape"])
        )
        for n in names
    }


def stage_score(args) -> None:
    import torch.nn.functional as F

    P1 = _module("exp022_run", ROOT / "exp-022-lexical-validation" / "run.py")
    n = args.limit or R28.N_D2
    perm = np.random.default_rng(0).permutation(n)
    splits = {
        "full": (np.arange(n), list(R28.KS_FULL)),
        "A": (np.sort(perm[: n // 2]), [k // 2 for k in R28.KS_FULL]),
        "B": (np.sort(perm[n // 2 :]), [k // 2 for k in R28.KS_FULL]),
    }
    if args.limit:
        splits = {s: (i, [k for k in ks if k < len(i) // 4]) for s, (i, ks) in splits.items()}
    else:  # the same images as exp-029's rows
        stored = json.loads((args.exp029 / "splits.json").read_text())
        for s, (i, _) in splits.items():
            assert stored[s] == i.tolist(), f"split {s} differs from exp-029"
    path = args.out / "rows.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["split"], r["target"], r["caption"], r["set"]))
    vit = {"dino": P1.DINO, "clip": P1.CLIP}
    targets = {s: {} for s in splits}
    for short, key in vit.items():
        layers, names = P1.load_layers(P1.feature_path(args, key))
        for s, (idx, ks) in splits.items():
            it = torch.as_tensor(idx)
            targets[s][short] = P1.Rep(
                [x[:n][it] for x in layers], names, k_max=max(ks), ranks=True, hsic=False
            )
        del layers
        gc.collect()
    log("targets ready")
    sv_all = None
    if not args.limit:
        sv_all = {
            c: torch.load(args.exp029 / "kernels" / f"kernels_{c}.pt", weights_only=False)
            for c in CAPTIONS
        }
    state = {"checked": bool(args.limit)}
    t0 = time.time()

    def score(cap: str, name: str, k: torch.Tensor) -> None:
        for split, (idx, ks) in splits.items():
            todo = [t for t in vit if (split, t, cap, name) not in done]
            if not todo:
                continue
            it = torch.as_tensor(idx)
            rep = rep_from_gram(k[it][:, it], name, max(ks), P1)
            for t in todo:
                r = P1.measure(targets[split][t], rep, ks, debiased=False)
                row = {"split": split, "target": t, "caption": cap, "set": name, "kind": "kernel"}
                row.update(parse(name))
                row.update(r)
                with path.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                if not state["checked"] and split == "full" and t == "dino" and name == CHECK:
                    check(row, args)
                    state["checked"] = True
            del rep
        log(f"{cap} {name} scored, {time.time() - t0:.0f}s")

    bases = ("N2__stop__sub__df2", "N2__all__sub__df2")  # reused by SV+N2
    for cap in CAPTIONS:
        mats = load_ngrams(args.scratch / f"ngrams_{cap}.npz")
        keep = {}
        for name in sorted(mats, key=lambda m: m != CHECK):  # the check first
            k = gram(mats[name])
            score(cap, name, k)
            if name in bases:
                keep[name] = k
            del k
            gc.collect()
        if sv_all is not None:
            for f in SV_FITS:
                for dim in SV_DIMS:
                    x = F.normalize(sv_all[cap][f"{f}__k{dim}__plain"][:n].double(), dim=-1)
                    ksv = x @ x.T
                    for b in bases:
                        score(
                            cap, f"SV+N2__{f}__k{dim}__{b.split('__', 1)[1]}", 0.5 * (ksv + keep[b])
                        )
                    del ksv, x
                    gc.collect()
        del keep, mats
        gc.collect()
    log("score done")


def check(row: dict, args) -> None:
    ref = next(
        r
        for r in map(json.loads, (args.exp029 / "rows.jsonl").read_text().splitlines())
        if r["split"] == "full"
        and r["target"] == "dino"
        and r["caption"] == row["caption"]
        and r["set"] == "F__word_nostop"
    )
    diff = max(
        float(np.abs(np.array(row["cka"]) - np.array(ref["cka"])).max()),
        float(np.abs(np.array(row["knn"]["10"]) - np.array(ref["knn"]["10"])).max()),
        float(np.abs(np.array(row["knn"]["1000"]) - np.array(ref["knn"]["1000"])).max()),
    )
    (args.out / "checks.json").write_text(json.dumps({"vs_exp029_F_word_nostop": diff}))
    log(f"check vs exp-029 F__word_nostop ({row['caption']}): max abs diff {diff:.2e}")
    assert diff < 1e-4, "the Gram path does not reproduce exp-029's F__word_nostop row"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exp016", type=Path, required=True)
    p.add_argument("--exp018", type=Path, default=Path("/nonexistent"))
    p.add_argument("--exp029", type=Path, required=True)
    p.add_argument("--scratch", type=Path, default=Path("/root/exp032"))
    p.add_argument("--stages", default="kernels,score")
    p.add_argument("--limit", type=int, default=None, help="smoke test: first n D2 rows")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in args.stages.split(","):
        log(f"=== stage {stage}")
        {"kernels": stage_kernels, "score": stage_score}[stage](args)
        log(f"=== stage {stage} done")


if __name__ == "__main__":
    main()
