"""exp-052 stage 3 (GPU): where the LLMs' neighbours fall in the images' ranking, visual clusters, and mixing with word
counts, on every caption set (exp-049's measures; COCO is repeated as a check of this code against the stored tables).

Representations: word counts, TF-IDF, the larger LLM of each family, each at the best layer pair E1 stored for mutual
10-NN (ranks, clusters, mixing) or CKA. Vision: the four models trained without captions.

    python anatomy.py --e1 .. --exp046 .. --exp029 .. --vectors .. --activations .. --out ..
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import common as C
import numpy as np
import torch
import torch.nn.functional as F
from common import R36, log
from scipy import stats

NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]
LARGER = R36.CORE_LLMS[1::2]


def cells(e1: Path) -> dict:
    out = {}
    for f in [*e1.glob("rows-s*.jsonl"), e1 / "rows-fixed.jsonl"]:
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("role", "eval") == "eval" and "cells" in r:
                out[f"{r['dataset']}/{r['set']}", r["rung"], r["target"]] = (r["cells"]["knn10"], r["cells"]["cka"], float(np.max(r["knn"]["10"])), float(np.max(r["cka"])))
    return out


def full_ranks(sim: torch.Tensor) -> torch.Tensor:
    """[n, n] int32: position of j in i's ranking (0 = nearest, self last)."""
    s = sim.clone().fill_diagonal_(float("-inf"))
    o = s.argsort(dim=1, descending=True, stable=True)
    return torch.empty_like(o, dtype=torch.int32).scatter_(1, o, torch.arange(len(s), device=s.device, dtype=torch.int32).expand_as(o).contiguous())


def fro(a: torch.Tensor, b: torch.Tensor) -> float:
    """||A^T B||^2 through the smaller side."""
    if a.shape[1] * b.shape[1] <= len(a) ** 2:
        return float((a.T @ b).double().pow(2).sum())
    return float(((a @ a.T).double() * (b @ b.T).double()).sum())


def centred(x: torch.Tensor) -> torch.Tensor:
    return x - x.double().mean(0, keepdim=True).float() if x.shape[1] > 8192 else (x.double() - x.double().mean(0, keepdim=True)).float()


def hits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a[:, :, None] == b[:, None, :]).any(-1)


def ks_of(n: int) -> tuple[list, list]:
    return [0, 10, 100, 1000, n // 4, n // 2, n], ["<10", "10-99", "100-999", "1000-n/4", "n/4-n/2", ">=n/2"]


@torch.no_grad()
def main() -> None:
    from sklearn.cluster import KMeans

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for x in ("e1", "exp029", "exp046", "vectors", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--sets", type=lambda s: s.split(","), default=[k for k in C.SETS if k not in C.FIRST])
    a = p.parse_args()
    (a.out / "anatomy").mkdir(parents=True, exist_ok=True)
    cell, tie = cells(a.e1), C.SC.TIE_SEED
    from geoprh.metrics import knn_indices

    for key in a.sets:
        f_out = a.out / "anatomy" / f"{key.replace('/', '_')}.json"
        if f_out.exists():
            continue
        t0 = time.time()
        texts = C.texts_of(a.e1, key)
        idf = json.loads((a.exp046 / "wikitext103_df.json").read_text())
        lex = R36._module("exp036_fixed", C.ROOT / "exp-036-regime-ladder" / "run_fixed.py").rung_features(
            texts, {w: float(np.log((1 + idf["N"]) / (1 + d)) + 1) for w, d in idf["df"].items()}, {})
        feat = {r: R36._dense_unit(lex[r]) for r in ("counts", "tfidf_wt")}
        llm = {}
        for repo in LARGER:
            d = C.feature_dir(a.activations, repo, key) / "features.pt"
            if key == "coco/c1":
                d = a.activations / repo.replace("/", "__") / "coco_eval_5captions" / "features_c0.pt"
            x = torch.load(d, map_location="cpu", mmap=True, weights_only=False)
            llm[repo] = x["features"] if isinstance(x, dict) else x

        def get(r, layer):
            return feat[r].cuda() if r in feat else F.normalize(llm[r][:, layer].float().cuda(), dim=-1)

        n = len(texts)
        edges, labels = ks_of(n)
        rows, checks = [], []
        for v in NOCAP:
            vis = C.vision_layers(a.e1, a.activations, v, key.split("/")[0])[0]
            km, vr = {}, {}
            for r in ["counts", "tfidf_wt", *LARGER]:
                (ti, vi), (tc, vc), want, want_c = cell[key, r if r in feat else f"{r}/intact", v]
                x, y = get(r, ti), vis[vi].cuda()
                if vi not in vr:
                    vr = {vi: (full_ranks(y @ y.T), knn_indices(y, 10))}
                ry, ly = vr[vi]
                sx = x @ x.T
                lx, rx = knn_indices(x, 10, tie), full_ranks(sx)
                h = hits(lx, ly)
                e = {"set": key, "vision": v, "rep": r, "knn10": float(h.double().mean())}
                for nm, pos in (("fwd", ry.gather(1, lx)), ("bwd", rx.gather(1, ly))):
                    pos = pos.cpu().numpy().ravel()
                    e |= {f"{nm} {q}": float(z) for q, z in zip(labels, np.histogram(pos, bins=edges)[0] / pos.size, strict=True)}
                    e[f"{nm} median"] = float(np.median(pos))
                nk = np.bincount(lx.cpu().numpy().ravel(), minlength=n)
                ish = torch.from_numpy(np.isin(lx.cpu().numpy(), np.argsort(-nk)[: n // 100])).cuda()
                e |= {"hub skew": float(stats.skew(nk)), "hub max": int(nk.max()), "confirmed | hub": float(h[ish].double().mean()), "confirmed | other": float(h[~ish].double().mean())}
                if r in llm:  # equal-weight mix of cosine similarities
                    for w in ("counts", "tfidf_wt"):
                        z = feat[w].cuda()
                        s = (z @ z.T + sx).fill_diagonal_(float("-inf"))
                        e[f"mix {w}"] = float(hits(s.topk(10, 1).indices, ly).double().mean())
                        del z, s
                del sx, rx
                cx, cy = centred(get(r, tc)), centred(vis[vc].cuda())
                xx, norm = fro(cx, cx), 0.0
                norm = np.sqrt(xx * fro(cy, cy))
                tot = fro(cx, cy)
                e["cka"] = tot / norm
                for K in (20, 80):
                    for layer in {vi, vc}:
                        if (K, layer) not in km:
                            km[K, layer] = torch.tensor(KMeans(K, n_init=4, random_state=0).fit_predict(vis[layer].numpy())).long().cuda()
                    lab = km[K, vi]
                    inside = lab[lx] == lab[:, None]
                    oh = F.one_hot(km[K, vc], K).float()
                    P = oh / oh.sum(0, keepdim=True)
                    size = oh.sum(0).sqrt()[:, None]
                    px, py = size * (P.T @ cx), size * (P.T @ cy)  # the same products as with every row replaced by its cluster mean
                    b = fro(px, py)
                    e |= {f"K{K} in cluster": float(inside.double().mean()), f"K{K} confirmed | in": float(h[inside].double().mean()),
                          f"K{K} confirmed | out": float(h[~inside].double().mean()), f"K{K} CKA between": b / norm, f"K{K} CKA within": (tot - b) / norm,
                          f"K{K} between share": fro_between(px, cx)}  # fmt: skip
                rows.append(e)
                checks.append([v, r, e["knn10"], want, e["cka"], want_c])
                if abs(e["knn10"] - want) > 0.003 or abs(e["cka"] - want_c) > 0.01:
                    log(f"CHECK: {key} {v} {r}: 10-NN {e['knn10']:.4f} (E1 {want:.4f}), CKA {e['cka']:.4f} (E1 {want_c:.4f})")
                del cx, cy, x
            log(f"{key} {v}: {time.time() - t0:.0f}s")
            torch.cuda.empty_cache()
        f_out.write_text(json.dumps({"rows": rows, "checks": checks, "n": n, "labels": labels}, indent=1))


def fro_between(px: torch.Tensor, cx: torch.Tensor) -> float:
    """||P^T P||^2 / ||X^T X||^2 as exp-049: the share of the squared Gram norm that lies between clusters."""
    return fro(px, px) / fro(cx, cx)


if __name__ == "__main__":
    main()
