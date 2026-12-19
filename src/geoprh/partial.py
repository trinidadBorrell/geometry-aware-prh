"""Partial alignment: the agreement between X and Y that a third representation Z does not account for.

Both of the paper's measures are correlations over pairs of items, so their partial version is the partial correlation

    partial(X, Y | Z) = (r_xy - r_xz r_yz) / sqrt((1 - r_xz^2) (1 - r_yz^2)).

- **Linear CKA** is the cosine between unit-norm centred Gram matrices G = HKH / ||HKH||_F (K = X X^T). Each row of
  HKH sums to 0, so the entries of G have mean 0 and the cosine is also the Pearson correlation over the n^2 entries.
  The partial is the cosine of the residuals left after projecting G_z out of G_x and G_y: Cui et al.'s (2022)
  regression on the confounder's similarity matrix, applied to centred Grams, without their step that clips negative
  eigenvalues. The residual "kernels" need not be positive semi-definite; the score can be negative.
- **Mutual kNN** m with k neighbours: the directed kNN adjacency A (A_ij = 1 if j is among i's k nearest neighbours,
  i != j) has mean c = k / (n - 1) over its n(n - 1) off-diagonal entries. Its covariance with another such adjacency
  is (m c - c^2) and its variance c (1 - c), so Pearson(A_x, A_y) = (m - c) / (1 - c) (`knn_corr`). The partial is the
  partial correlation of the off-diagonal entries.

Permutations re-pair captions with images: caption item i is paired with image p[i]. X and Z are both read from the
captions, so r_xz does not change; r_xy and r_yz do.

    r = knn_corr(knn_overlap(lists_x, member(lists_y)), n, k)
    g = unit_gram(features)            # [n, n] float32
    c = gram_dots(gx, gy)              # [Lx, Ly] linear CKA
    s = partial(c_xy, c_xz, c_yz)
"""

from __future__ import annotations

import torch


def partial(xy, xz, yz):
    """Partial correlation of x and y given z, from the three pairwise correlations (broadcasts)."""
    return (xy - xz * yz) / ((1 - xz**2) * (1 - yz**2)) ** 0.5


def knn_corr(m, n: int, k: int):
    """Pearson correlation of two directed k-NN adjacencies whose mutual kNN score is m."""
    c = k / (n - 1)
    return (m - c) / (1 - c)


# ---------------------------------------------------------------- CKA through Gram matrices


def unit_gram(x: torch.Tensor) -> torch.Tensor:
    """Centred Gram HKH / ||HKH||_F of features x [n, d]: centring and norm in float64, stored as float32."""
    c = x.double()
    c = c - c.mean(0, keepdim=True)
    k = (
        c.float() @ c.float().T if x.is_cuda else c @ c.T
    )  # float32 GEMM on the GPU; float64 on the CPU
    return (k.double() / k.double().norm()).float()


def gram_dots(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 22) -> torch.Tensor:
    """[La, n, n] x [Lb, n, n] -> [La, Lb] Frobenius products: float32 chunks summed in float64."""
    a, b = a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)
    out = torch.zeros(a.shape[0], b.shape[0], dtype=torch.float64, device=a.device)
    for s in range(0, a.shape[1], chunk):
        out += (a[:, s : s + chunk] @ b[:, s : s + chunk].T).double()
    return out


def permuted_grams(g: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Image-side Grams [L, n, n] re-indexed so that row/column i is image p[i], the image paired with caption i."""
    return g[:, p][:, :, p]


# ---------------------------------------------------------------- mutual kNN through neighbour lists


def member(lists: torch.Tensor, k: int) -> torch.Tensor:
    """[L, n, n] bool adjacency from neighbour lists [L, n, >= k]: is j among i's k nearest neighbours?"""
    L, n, _ = lists.shape
    m = torch.zeros(L, n, n, dtype=torch.bool, device=lists.device)
    return m.scatter_(2, lists[:, :, :k].long(), True)


def knn_overlap(
    a: torch.Tensor, mb: torch.Tensor, k: int, p: torch.Tensor | None = None
) -> torch.Tensor:
    """Mutual kNN [La, Lb] (float64) between caption-side lists a [La, n, >= k] and adjacencies mb [Lb, n, n].

    With p, caption i is paired with image p[i] and mb is the image side. Items are indexed by image u: its caption
    is inv[u], whose neighbours (caption indices) become image indices through p."""
    La, n, _ = a.shape
    x = a[:, :, :k].long()
    if p is not None:
        inv = torch.empty_like(p)
        inv[p] = torch.arange(n, device=p.device)
        x = p[x[:, inv]]
    flat = x.permute(1, 0, 2).reshape(n, La * k)
    hits = torch.stack([m.gather(1, flat).view(n, La, k).sum((0, 2)) for m in mb])  # [Lb, La]
    return hits.T.double() / (n * k)
