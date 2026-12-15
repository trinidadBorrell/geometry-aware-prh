"""exp-044: alignment as a function of the neighbourhood size k, at equal fractions k/n.

Same captions, models, features, tie rule and best-layer rule as exp-036 (E1), intact captions only. Mutual kNN at
k/n = 0.1% to 10%, and at k = 10 and 100, which must reproduce E1's stored grids. Word-level readers: word counts,
GloVe, fastText (unweighted), TF-IDF, GloVe and fastText (WikiText weights).

Stored per reader x vision model x k: the grid [text layer, vision layer]; and, for DINOv2, the mean of the null of
the maximum (image permutations). Elsewhere the expected score k / (n - 1) is subtracted.

    uv run python experiments/exp-044-neighbourhood-size/run.py --e1 <dir> --prep <exp-043 prep dir> --vectors <dir> --out <dir>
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

FRACTIONS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
SETS = [("coco", "c1"), ("wit", "orig"), ("docci", "dfull"), ("wit", "gfull")]


def sizes(n: int) -> list[int]:
    return sorted({round(f * n) for f in FRACTIONS} | {10, 100})


def lists(layers, k: int) -> list[torch.Tensor]:
    """Ordered neighbour lists [n, k] (int16, CPU), one per layer, ties broken as in E1."""
    return [SC.knn_indices(R36._dense_unit(x).cuda(), k, SC.TIE_SEED).short().cpu() for x in layers]


@torch.no_grad()
def grid(text: list, vision: list, ks: list[int], perm: torch.Tensor | None = None) -> torch.Tensor:
    """Mutual kNN [ks, text layer, vision layer]. `perm` re-pairs the images."""
    n, k_max = text[0].shape
    order = torch.arange(k_max, dtype=torch.int16, device="cuda").expand(n, k_max)
    cut = torch.tensor(ks, device="cuda")
    out = torch.zeros(len(ks), len(text), len(vision), dtype=torch.float64)
    for v, idx in enumerate(vision):
        idx = idx.cuda().long()
        if perm is not None:  # image perm[i] now belongs to caption i
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(n, device="cuda")
            idx = inv[idx[perm]]
        rank = torch.full((n, n), k_max, dtype=torch.int16, device="cuda").scatter_(1, idx, order)
        for i, t in enumerate(text):
            both = torch.maximum(rank.gather(1, t.cuda().long()), order).flatten().long()  # k at which the pair enters both lists
            hits = torch.bincount(both, minlength=k_max + 1)[:k_max].cumsum(0)
            out[:, i, v] = (hits[cut - 1].double() / (n * cut)).cpu()
    return out


def rows_for(base: dict, text: list, targets: dict, ks: list[int], perms: int) -> list[dict]:
    n, out = text[0].shape[0], []
    for key, vision in targets.items():
        g = grid(text, vision, ks)
        row = {**base, "target": key, "n": n, "ks": ks, "grid": np.round(g.numpy(), 6).tolist()}
        if key == "dinov2g" and perms:
            gen = torch.Generator().manual_seed(0)
            null = torch.stack([grid(text, vision, ks, torch.randperm(n, generator=gen).cuda()).flatten(1).max(1).values for _ in range(perms)])
            row["nullmax"] = null.mean(0).tolist()
        out.append(row)
    return out


def e1_rows(e1: Path) -> dict:
    out = {}
    for f in [*e1.glob("rows-s*.jsonl"), e1 / "rows-fixed.jsonl"]:
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("role", "eval") == "eval":
                out[r["dataset"], r["set"], r["target"], r["rung"]] = r["knn"]
    return out


def check(rows: list[dict], stored: dict) -> float:
    """Largest difference from E1's best scores at k = 10 and 100."""
    worst = 0.0
    for r in rows:
        s = stored.get((r["dataset"], r["set"], r["target"], r["rep"]))
        for k in (10, 100) if s else ():
            worst = max(worst, abs(np.max(r["grid"][r["ks"].index(k)]) - np.max(s[str(k)])))
    return worst


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--e1", type=Path, required=True)
    p.add_argument("--prep", type=Path, required=True)
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--perms", type=int, default=20)
    p.add_argument("--tokens", type=int, default=16000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "rows.jsonl"
    done = {(r["dataset"], r["set"], r["rep"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    stored = e1_rows(a.e1)
    R43 = R36._module("exp043_run", ROOT / "exp-043-lexical-ladder" / "run.py")
    texts = {(ds, c): R36.captions(argparse.Namespace(data=a.e1 / "data"), ds, "eval")[c].tolist() for ds, c in SETS}
    targets = {}
    for ds, c in SETS:
        if (ds, "v") not in targets:
            k = max(sizes(len(texts[ds, c])))
            targets[ds, "v"] = {}
            for key in R36.PREP.VISION:
                t, layers = RF.load_target(a.e1 / "data", ds, key)
                targets[ds, "v"][key] = lists(layers, k)
                del t
                torch.cuda.empty_cache()
            R36.log(f"{ds}: vision lists")

    def save(ds, c, rep, layers, t0):
        ks = sizes(len(texts[ds, c]))
        rows = rows_for({"dataset": ds, "set": c, "rep": rep}, lists(layers, max(ks)), targets[ds, "v"], ks, a.perms)
        worst = check(rows, stored)
        with path.open("a") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        R36.log(f"{ds}/{c} {rep}: {time.time() - t0:.0f}s, largest difference from E1 {worst:.4f}")
        assert worst < 0.004, "does not reproduce E1"

    vocab = json.loads((a.prep / "wikitext103_df.json").read_text())["df"]
    idf = RF.wikitext_idf(list(vocab), a.prep / "wikitext103_df.json")
    fast = R43.read_vectors(a.vectors / R43.VECTORS["fasttext"], set(vocab))
    glove = R43.glove_index()
    for ds, c in SETS:
        feats = None
        for rep in ("counts", "glove_mean", "fasttext_mean", "tfidf_wt", "glove_wt", "fasttext_wt"):
            if (ds, c, rep) not in done:
                feats = feats or R43.ladder_features(texts[ds, c], idf, glove, {"fasttext": fast}, randoms=False)
                save(ds, c, rep, [feats[rep]], time.time())
    for repo in R36.CORE_LLMS:
        todo = [s for s in SETS if (*s, f"{repo}/intact") not in done]
        if not todo:
            continue
        model, tok = R36.load_llm(repo)
        for ds, c in todo:
            t0 = time.time()
            save(ds, c, f"{repo}/intact", R36.llm_layers(model, tok, texts[ds, c], a.tokens), t0)
            gc.collect()
            torch.cuda.empty_cache()
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        for h in (Path("/root/hf-scratch/hub"), Path("/root/hf-scratch")):  # container disk only; links to the volume are kept
            d = h / f"models--{repo.replace('/', '--')}"
            if d.exists() and not d.is_symlink():
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
