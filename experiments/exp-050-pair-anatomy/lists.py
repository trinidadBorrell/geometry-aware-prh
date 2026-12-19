"""exp-050 stage 1 (GPU pod): the 10-NN lists behind every mutual 10-NN score of COCO caption 1, for the pair
accounting of `pairs.py`. Rules: `../protocol-acl2027.md`, changelog of 2026-12-19 (exp-050).

Saved under --out, as int16 [.., n, 10] (cosine, self excluded, E1's tie rule):
- vision/{key}.npy [7, n, 10]: every stored layer of the five vision models (E1: no tie seed);
- lexical/{name}.npy [n, 10]: counts, tfidf_wt, glove_mean, glove_wt, fasttext_mean, fasttext_wt (E1's and exp-043's
  features; tie seed 0, built on the GPU as E1 built them);
- llm/{repo}.npz: I{l} [n, 10] intact captions at layer l, S{l} [5, n, 10] shuffled captions (E1's five seeds) at layer
  l, for the layers E1 picked against any vision model (cells knn10), and I0 (embedding layer). LLM features are
  re-extracted with E1's own code (`exp-036 run.llm_layers`).
- cells.json: the knn10 and knn10_l0 cells of E1 and exp-043 for COCO caption 1.
- checks.json: per representation and vision model, the mean per-image overlap from these lists at the stored cell
  against the stored per-image overlaps, and the share of images whose overlap is identical. The job stops if a mean
  differs by more than 0.001 (vision and word-level: same features, same code) or 0.005 (LLMs: bf16 forward passes
  on another GPU).

    uv run python experiments/exp-050-pair-anatomy/lists.py --e1 <exp-036 out> --exp043 <exp-043 out> \\
        --exp029 <dir> --vectors <dir with crawl-300d-2M.vec.zip> --df <wikitext103_df.json> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-036-regime-ladder"))
import run as R36  # noqa: E402
import run_fixed as RF  # noqa: E402
import scorer as SC  # noqa: E402

from geoprh.metrics import knn_indices  # noqa: E402
from geoprh.word_shuffle import shuffle_texts  # noqa: E402

K = 10
LLMS = R36.CORE_LLMS
VISION = list(R36.PREP.VISION)  # dinov2g, maeh, ijepah, augregl, cliph
LEX = ["counts", "tfidf_wt", "glove_mean", "glove_wt", "fasttext_mean", "fasttext_wt"]
FASTTEXT = "crawl-300d-2M.vec.zip"
log = R36.log


def stored_cells(e1: Path, exp043: Path) -> dict:
    """'rung|target' -> {knn10: [text layer, vision layer], knn10_l0: [...]}, COCO caption 1 (E1 rows, exp-043)."""
    out = {}
    for f in [*sorted(e1.glob("rows-*.jsonl")), exp043 / "ladder.jsonl"]:
        for r in map(json.loads, f.read_text().splitlines()):
            if (
                r.get("dataset") != "coco"
                or r.get("set") != "c1"
                or r.get("role", "eval") != "eval"
            ):
                continue
            c = {m: list(r["cells"][m]) for m in ("knn10", "knn10_l0")}
            key = f"{r['rung']}|{r['target']}"
            assert out.setdefault(key, c) == c, f"two different cells for {key}"
    return out


def lists_of(x: torch.Tensor, tie: bool = True) -> np.ndarray:
    """E1's lists from E1's l2-normalised rows (not normalised again, so exact ties stay exact): on the GPU, tie seed 0
    for text (vision: none), first 10 of a stable sort."""
    return (
        knn_indices(x.float().cuda(), K, SC.TIE_SEED if tie else None)
        .cpu()
        .numpy()
        .astype(np.int16)
    )


def overlap(text: np.ndarray, vision: np.ndarray) -> np.ndarray:
    """Per-image mutual 10-NN [n] of [.., n, 10] text lists (mean over leading seeds) with [n, 10] vision lists."""
    t = text.reshape(-1, *text.shape[-2:])
    hits = (t[:, :, :, None] == vision[None, :, None, :]).any(-1).sum(-1) / K
    return hits.mean(0)


# ---------------------------------------------------------------- representations


def vision_lists(a) -> dict:
    M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
    index = json.loads((a.e1 / "data/vision_index.json").read_text())
    out = {}
    for key in VISION:
        layers = M16.prepared_layers(Path(index[f"{key}/coco_eval"]))[0][:7]
        out[key] = np.stack([lists_of(x[: a.limit], tie=False) for x in layers])
        del layers
        gc.collect()
    return out


def lexical_lists(a, texts: list[str]) -> dict:
    """E1's counts, tfidf_wt, glove_mean, glove_wt (`run_fixed.rung_features`) and exp-043's fastText rungs."""
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import CountVectorizer

    R43 = R36._module("exp043_run", ROOT / "exp-043-lexical-ladder" / "run.py")
    idf = RF.wikitext_idf(RF.vocabulary(texts), a.df)
    feats = RF.rung_features(texts, idf, {"glove": RF.load_vectors(a.exp029)["glove"]})
    cv = CountVectorizer(lowercase=True, dtype=np.float32)
    x = cv.fit_transform(texts)
    words = cv.get_feature_names_out()
    w = sp.diags(np.array([idf[t] for t in words], dtype=np.float32))
    feats["fasttext_mean"], feats["fasttext_wt"] = R43.pooled(
        x, w, words, R43.read_vectors(a.vectors / FASTTEXT, set(idf))
    )
    return {r: lists_of(R36._dense_unit(feats[r])) for r in LEX}


def llm_lists(a, repo: str, texts: list[str], layers_i: set[int], layers_s: set[int]) -> dict:
    model, tok = R36.load_llm(repo)
    out = {}
    with torch.no_grad():
        f = R36.llm_layers(model, tok, texts, a.tokens)
        for li in sorted(layers_i | {0}):
            out[f"I{li}"] = lists_of(f[li])
        del f
        seeds = {li: [] for li in layers_s}
        for s in R36.seeds_for("c1"):
            f = R36.llm_layers(model, tok, shuffle_texts(texts, s), a.tokens)
            for li in layers_s:
                seeds[li].append(lists_of(f[li]))
            del f
            gc.collect()
    out |= {f"S{li}": np.stack(v) for li, v in seeds.items()}
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    cache = Path(
        R36._module("exp032_run_b", ROOT / "exp-032-ngram-graded-order" / "run_b.py").SCRATCH_HF
    )
    for c in (cache / "hub", cache):
        shutil.rmtree(
            c / f"models--{repo.replace('/', '--')}", ignore_errors=True
        )  # container disk only
    return out


# ---------------------------------------------------------------- checks


def check(name: str, mine: np.ndarray, stored: np.ndarray, tol: float, out: dict) -> None:
    stored = stored.astype(np.float64)
    gap = abs(mine.mean() - stored.mean())
    out[name] = {"mine": round(float(mine.mean()), 6), "stored": round(float(stored.mean()), 6),
                 "same_items": round(float(np.mean(np.isclose(mine, stored, atol=1e-3))), 4)}  # fmt: skip
    log(
        f"check {name}: {mine.mean():.5f} vs {stored.mean():.5f}, identical on {out[name]['same_items']:.1%} of images"
    )
    if gap > tol:
        raise SystemExit(f"check failed: {name} differs by {gap:.5f} > {tol}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--e1", type=Path, required=True)
    p.add_argument("--exp043", type=Path, required=True)
    p.add_argument("--exp029", type=Path, required=True)
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--df", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llms", type=lambda s: [x for x in s.split(",") if x], default=LLMS)
    p.add_argument(
        "--tokens",
        type=int,
        default=5000,
        help="tokens per forward batch (7-9B: 16,000 runs out on 32 GB)",
    )
    p.add_argument("--limit", type=int, default=None, help="smoke test: first n images, no checks")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    for d in ("vision", "lexical", "llm"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    cells = stored_cells(a.e1, a.exp043)
    (a.out / "cells.json").write_text(json.dumps(cells, indent=1))
    texts = R36.captions(type("A", (), {"data": a.e1 / "data"}), "coco", "eval")["c1"].tolist()[
        : a.limit
    ]
    n = len(texts)
    checks_f = a.out / "checks.json"
    checks = json.loads(checks_f.read_text()) if checks_f.exists() else {}
    items = a.e1 / "items" / "coco_eval" / "c1"

    vis = vision_lists(a)
    for key, v in vis.items():
        np.save(a.out / "vision" / f"{key}.npy", v)
    log(f"n = {n}; vision lists, {time.time() - t0:.0f}s")

    lex = lexical_lists(a, texts)
    for r, x in lex.items():
        np.save(a.out / "lexical" / f"{r}.npy", x)
        if a.limit is None:
            for t in VISION:
                li, vi = cells[f"{r}|{t}"]["knn10"]
                f = (
                    items / f"{r}.npz"
                    if r.startswith(("counts", "tfidf", "glove"))
                    else a.exp043 / "items" / f"coco_c1_{t}.npz"
                )
                z = np.load(f)
                stored = (
                    z[f"{t}__knn"][0, vi]
                    if r.startswith(("counts", "tfidf", "glove"))
                    else z[r][0, vi]
                )
                check(f"{r}|{t}", overlap(x, vis[t][vi]), stored, 0.001, checks)
    checks_f.write_text(json.dumps(checks, indent=1))
    log(f"word-level lists, {time.time() - t0:.0f}s")

    for repo in a.llms:
        f = a.out / "llm" / f"{repo.replace('/', '__')}.npz"
        if f.exists():
            log(f"{repo}: done before")
            continue
        t1 = time.time()
        li = {cells[f"{repo}/intact|{t}"]["knn10"][0] for t in VISION}
        ls = {cells[f"{repo}/shuf|{t}"]["knn10"][0] for t in VISION}
        out = llm_lists(a, repo, texts, li, ls)
        if a.limit is None:
            z = np.load(items / f"{repo.replace('/', '__')}__intact.npz")
            for t in VISION:
                for cond, rung, m in (
                    ("I", "intact", "knn10"),
                    ("S", "shuf", "knn10"),
                    ("E", "intact", "knn10_l0"),
                ):
                    tl, vl = cells[f"{repo}/{rung}|{t}"][m]
                    mine = overlap(out[f"{'S' if cond == 'S' else 'I'}{tl}"], vis[t][vl])
                    check(f"{repo}/{cond}|{t}", mine, z[f"{t}__knn10__{cond}_max"], 0.005, checks)
            checks_f.write_text(json.dumps(checks, indent=1))
        np.savez(f, **out)
        log(f"{repo}: layers I {sorted(li)}, S {sorted(ls)}; {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s), "
            f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")  # fmt: skip
        torch.cuda.reset_peak_memory_stats()
    log(f"done, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
