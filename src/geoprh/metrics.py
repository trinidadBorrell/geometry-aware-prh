"""Canonical alignment metrics for the ACL experiments (E0): linear CKA and mutual kNN.

Numerics. Everything that sums over n or n^2 entries accumulates in float64. float32 Gram
products on the CPU lose up to 29% of CKA at n = 10240 depending on the thread count (see
`layer_calibration.scores`); the feature-space form below never builds an n x n matrix.

Definitions (checked against platonic-rep's `AlignmentMetrics` in tests/test_metrics.py):
- linear CKA (biased HSIC, Kornblith et al. 2019) = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F),
  with Xc, Yc column-centred features; equal to <HKH, HLH>_F / (||HKH|| ||HLH||) for K = X X^T.
- its exact mean under a random pairing of rows: tr(Kc) tr(Lc) / ((n - 1) ||Kc|| ||Lc||)
  (paper appendix "Chance Levels"); tr(Kc) = ||Xc||_F^2 and ||Kc||_F = ||Xc^T Xc||_F.
- mutual kNN (Huh et al. 2024): per item, the share of its k nearest neighbours (cosine, self
  excluded) that the two spaces share; the score is the mean, its null k / (n - 1).
"""

from __future__ import annotations

import torch


def _centred64(x: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return x - x.mean(0, keepdim=True)


def _cka_parts(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(<Kc, Lc>, ||Kc||, ||Lc||, tr Kc, tr Lc), float64, from features or via the Gram if d > n."""
    xc, yc = _centred64(x), _centred64(y)
    n = xc.shape[0]
    if max(xc.shape[1], yc.shape[1]) > n:  # sparse/wide features: n x n is the smaller side
        k, l = xc @ xc.T, yc @ yc.T
        return (k * l).sum(), k.norm(), l.norm(), k.trace(), l.trace()
    return (
        (xc.T @ yc).norm() ** 2,
        (xc.T @ xc).norm(),
        (yc.T @ yc).norm(),
        (xc * xc).sum(),
        (yc * yc).sum(),
    )


def cka_linear(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA of [n, d1] and [n, d2] features (rows paired), float64."""
    kl, kk, ll, _, _ = _cka_parts(x, y)
    return float(kl / (kk * ll))


def cka_null(x: torch.Tensor, y: torch.Tensor) -> float:
    """Exact mean of linear CKA over random pairings of the rows."""
    _, kk, ll, tk, tl = _cka_parts(x, y)
    return float(tk * tl / ((x.shape[0] - 1) * kk * ll))


def cka_calibrated(x: torch.Tensor, y: torch.Tensor) -> float:
    """Calibrated score: CKA minus its exact null mean (one pass over the features)."""
    kl, kk, ll, tk, tl = _cka_parts(x, y)
    return float((kl - tk * tl / (x.shape[0] - 1)) / (kk * ll))


def knn_indices(x: torch.Tensor, k: int, tie_seed: int | None = None, chunk: int = 4096) -> torch.Tensor:
    """[n, k] cosine nearest neighbours of l2-normalised rows, self excluded.

    Ties are broken in a fixed random order (`tie_seed`) instead of by row index, so exact ties
    (common for sparse word vectors of short captions) do not follow the dataset's order.
    Use the same seed for both spaces of a pair."""
    n = x.shape[0]
    perm = torch.arange(n, device=x.device)
    if tie_seed is not None:
        g = torch.Generator().manual_seed(tie_seed)
        perm = torch.randperm(n, generator=g).to(x.device)
    xp = x[perm]
    out = torch.empty(n, k, dtype=torch.long, device=x.device)
    for s in range(0, n, chunk):
        sim = xp[s : s + chunk] @ xp.T
        rows = torch.arange(s, min(s + chunk, n), device=x.device)
        sim[rows - s, rows] = float("-inf")
        # stable sort keeps the permuted order among exact ties
        out[s : s + chunk] = sim.sort(dim=1, descending=True, stable=True).indices[:, :k]
    res = torch.empty_like(out)
    res[perm] = perm[out]  # permuted row i is original row perm[i]; map back rows and entries
    return res


def mutual_knn_items(
    x: torch.Tensor, y: torch.Tensor, k: int = 10, tie_seed: int | None = None
) -> torch.Tensor:
    """Per-item share of shared k-NN, [n] float64. Its mean is mutual kNN (Huh et al. 2024)."""
    a, b = knn_indices(x, k, tie_seed), knn_indices(y, k, tie_seed)
    hit = (a[:, :, None] == b[:, None, :]).any(-1).sum(1)
    return hit.double() / k


def mutual_knn(x: torch.Tensor, y: torch.Tensor, k: int = 10, tie_seed: int | None = None) -> float:
    return float(mutual_knn_items(x, y, k, tie_seed).mean())


def mutual_knn_null(n: int, k: int) -> float:
    return k / (n - 1)
