"""exp-049 stage 6 (local): the rank and cluster diagnostics of stage 4 at each pair's own best cell (E1's mutual
10-NN cell for neighbour counts, its CKA cell for CKA), as the paper scores every pair. COCO caption 1.

Representations: word counts, tfidf_wt, five LLMs (one per family). Vision: the four models trained without captions.
- Ranks: where the 10 caption neighbours fall in the image's ranking of the other 4,999 images, and the reverse.
- Clusters (k-means of the vision layer, K = 20 and 80, seed 0): share of caption neighbours inside the image's
  cluster, share confirmed among those; CKA's numerator split into between-cluster (cluster-mean features) and
  within-cluster parts, each divided by the CKA norm, and the between-cluster share of the caption side's variance.
- Hubs: k-occurrence skewness and confirmation of hub slots (top 1%).
Checks: mutual 10-NN and CKA at the cells reproduce E1's stored raw maxima (LLM features from exp-039: 1e-3 / 0.01).

    uv run python experiments/exp-049-alignment-anatomy/cells.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anatomy as A  # noqa: E402
import feats as Fe  # noqa: E402

OUT = Fe.RES / "exp-049-alignment-anatomy" / "cells"


def main() -> None:
    from sklearn.cluster import KMeans

    OUT.mkdir(parents=True, exist_ok=True)
    rows = Fe.e1_rows()
    texts = Fe.texts()
    lex = Fe.lexical(texts)
    M16 = Fe._module("exp016_measure", Fe.ROOT / "experiments" / "exp-016-positive-controls" / "measure.py")
    vis = {v: M16.prepared_layers(Fe.FEAT / f"vision__{v}.pt")[0][:7] for v in Fe.NOCAP}
    llm = {}
    for s, repo in Fe.LLMS.items():
        f = torch.load(Fe.FEAT / f"llm__{repo.replace('/', '__')}.pt", weights_only=False)
        llm[s] = {i: f["layers"][:, j].float() for j, i in enumerate(f["layer_idx"])}
    names = ["counts", "tfidf_wt", *Fe.LLMS]
    rung = lambda r: r if r in lex else f"{Fe.LLMS[r]}/intact"  # noqa: E731
    feat = lambda r, i: lex[r] if r in lex else llm[r][i]  # noqa: E731
    edges = [0, 10, 100, 1000, 2500, 5000]
    res, checks = {}, []
    km = {(v, K, l): None for v in Fe.NOCAP for K in (20, 80) for l in range(7)}
    for v in Fe.NOCAP:
        for r in names:
            row = rows[rung(r), v]
            (ti, vi), (tc, vc) = row["cells"]["knn10"], row["cells"]["cka"]
            x, y = feat(r, ti), vis[v][vi]
            lx, ly = Fe.knn(x, 10), Fe.knn(y, 10)
            hit = Fe.mutual(lx, ly)
            want = max(max(q) for q in row["knn"]["10"])
            checks.append((r, v, float(hit.mean()), want))
            fwd = A.ranks_of(y.double()).gather(1, lx).numpy().ravel()
            bwd = A.ranks_of(x.double()).gather(1, ly).numpy().ravel()
            e = res.setdefault(r, {})
            for nm, pos in (("fwd", fwd), ("bwd", bwd)):
                h = np.histogram(pos, bins=edges)[0] / pos.size
                for lab, val in zip(["<10", "10-99", "100-999", "1000-2499", ">=2500"], h):
                    e.setdefault(f"{nm} {lab}", []).append(val)
                e.setdefault(f"{nm} median", []).append(float(np.median(pos)))
            # clusters
            hits = np.array([[j in s for j in a] for a, s in zip(lx.tolist(), map(set, ly.tolist()))], dtype=float)
            nk = np.bincount(lx.numpy().ravel(), minlength=len(texts))
            hubs = np.argsort(-nk)[: len(texts) // 100]
            ish = np.isin(lx.numpy(), hubs)
            e.setdefault("hub skew", []).append(stats.skew(nk))
            e.setdefault("confirmed | hub", []).append(hits[ish].mean())
            e.setdefault("confirmed | other", []).append(hits[~ish].mean())
            cx, cy = A.centred64(feat(r, tc)), A.centred64(vis[v][vc])
            norm = np.sqrt(A.fro(cx, cx) * A.fro(cy, cy))
            tot = A.fro(cx, cy)
            e.setdefault("cka", []).append(tot / norm)
            for K in (20, 80):
                for layer, key in ((vi, "knn"), (vc, "cka")):
                    if km[v, K, layer] is None:
                        km[v, K, layer] = torch.tensor(KMeans(K, n_init=4, random_state=0).fit_predict(vis[v][layer].numpy())).long()
                lab = km[v, K, vi]
                inside = (lab[lx] == lab[:, None]).numpy()
                e.setdefault(f"K{K} in cluster", []).append(inside.mean())
                e.setdefault(f"K{K} confirmed | in", []).append(hits[inside].mean())
                e.setdefault(f"K{K} confirmed | out", []).append(hits[~inside].mean())
                oh = F.one_hot(km[v, K, vc], K).double()
                P = oh / oh.sum(0, keepdim=True)
                px, py = oh @ (P.T @ cx), oh @ (P.T @ cy)
                b = A.fro(px, py)
                e.setdefault(f"K{K} CKA between", []).append(b / norm)
                e.setdefault(f"K{K} CKA within", []).append((tot - b) / norm)
                e.setdefault(f"K{K} between share", []).append(A.fro(px, px) / A.fro(cx, cx))
            print(v, r, f"10-NN {hit.mean():.4f} (E1 {want:.4f})", flush=True)
    bad = [c for c in checks if abs(c[2] - c[3]) > (5e-4 if c[0] in lex else 1e-3)]
    assert not bad, bad
    summary = {r: {k: [float(np.mean(v)), float(np.min(v)), float(np.max(v))] for k, v in e.items()} for r, e in res.items()}
    llm_mean = {k: [float(np.mean([summary[s][k][0] for s in Fe.LLMS])), float(min(summary[s][k][0] for s in Fe.LLMS)),
                    float(max(summary[s][k][0] for s in Fe.LLMS))] for k in summary["counts"]}  # fmt: skip
    summary["LLM (5)"] = llm_mean
    (OUT / "cells.json").write_text(json.dumps({"checks": checks, "summary": summary}, indent=1))
    keys = list(summary["counts"])
    lines = ["| quantity | counts | tfidf_wt | LLM mean (min..max) |", "|---|---:|---:|---:|"]
    for k in keys:
        lines.append(f"| {k} | {summary['counts'][k][0]:.4f} | {summary['tfidf_wt'][k][0]:.4f} | "
                     f"{llm_mean[k][0]:.4f} ({llm_mean[k][1]:.4f}..{llm_mean[k][2]:.4f}) |")  # fmt: skip
    (OUT / "cells.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
