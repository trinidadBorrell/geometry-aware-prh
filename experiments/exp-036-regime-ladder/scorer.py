"""exp-036 (E1) scorer: one text representation (a layer grid, possibly several shuffle seeds)
against one vision model's 7 stored layers, as `experiments/protocol-acl2027.md` §4-§7 fix it.

For every (text layer, vision layer) cell:
- mutual kNN at k = 10 and 100 (cosine, self excluded, text-side ties broken with tie_seed = 0
  through `geoprh.metrics.knn_indices`; vision features have no ties);
- linear CKA (feature space: ||Xc^T Yc||^2 / (||Xc^T Xc|| ||Yc^T Yc||)) and its exact null.
A representation with several seeds (word shuffles) is the mean over seeds, per item for mutual
kNN and per cell for CKA.

Null of the max (Groger et al. Algorithm 2): one permutation of the images is applied to every
cell of every seed; the statistic is the max over cells of the seed-mean score; 200 permutations
for both measures. The same permutations also give the null of the max over the first text layer
only (`emb`: LLM layer 0 is the input-embedding rung).

Permutations are applied without recomputing features, as `knn_sweep` (exp-017) and
`layer_calibration` (exp-016) do: mutual kNN permutes the text side's neighbour lists; CKA
reindexes unit-norm centred Gram matrices (Kc[p][:, p]) and takes all text x vision layer dot
products as one float32 matrix product per 4M-entry chunk, summed in float64 (6e-8 from
float64 CKA at n = 10240, tests/test_exp036_scorer.py and the 2026-12-10 check).

Per-item outputs (for paired bootstraps, protocol §7) are written by the caller from `items`,
the per-item overlaps of every cell, [ks, Lt, Lv, n] float32 on the device.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from geoprh.metrics import knn_indices

KS = (10, 100)
TIE_SEED = 0


def _centred64(x: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return x - x.mean(0, keepdim=True)


@dataclass
class Target:
    """One vision model: A-side ranks for mutual kNN and centred features for CKA."""

    short: str
    names: list[str]
    ranks: torch.Tensor  # [Lv, n, n] int16: rank of j among i's neighbours (k_max if beyond)
    yc: list[torch.Tensor]  # Lv x [n, d] float32, centred in float64 first
    tr: list[float] = field(default_factory=list)  # ||Yc||_F^2
    nrm: list[float] = field(default_factory=list)  # ||Yc^T Yc||_F

    @property
    def n(self) -> int:
        return self.ranks.shape[1]

    @classmethod
    def build(cls, short: str, layers: list[torch.Tensor], names, dev, k_max: int = max(KS), grams=True):
        n = layers[0].shape[0]
        ranks = torch.full((len(layers), n, n), k_max, dtype=torch.int16, device=dev)
        order = torch.arange(k_max, dtype=torch.int16, device=dev).expand(n, k_max)
        yc, tr, nrm = [], [], []
        for li, x in enumerate(layers):
            x = x.to(dev)
            idx = knn_indices(x.float(), k_max)  # vision side: no ties to break
            ranks[li].scatter_(1, idx, order)
            c = _centred64(x)
            tr.append(float((c * c).sum()))
            nrm.append(float(_gram_norm(c)))
            yc.append(c.float())
        t = cls(short, list(names), ranks, yc, tr, nrm)
        t.grams = torch.stack([unit_gram(c) for c in yc]) if grams else None  # [Lv, n, n]
        return t

    @property
    def ycat(self) -> torch.Tensor:  # [n, sum d]: all layers side by side, one GEMM per text layer
        if not hasattr(self, "_ycat"):
            self._ycat = torch.cat(self.yc, 1)
            self._splits = [y.shape[1] for y in self.yc]
        return self._ycat


class TextRep:
    """Text side of one representation: per seed, per layer, neighbour lists (on `dev`) and centred
    features (kept on `keep`, the CPU by default, and moved to `dev` one layer at a time: at
    n = 10240 a 9B LLM's seeds take 6 GB each). `seeds` may be a generator, so only one seed's raw
    features need to exist at a time."""

    def __init__(self, seeds, dev, k_max: int = max(KS), keep="cpu", idx=None):
        """idx: precomputed [S, Lt, n, k_max] neighbour lists (then `seeds` serve CKA only)."""
        self.dev = dev
        lists, self.xc, self.tr, self.nrm = [], [], [], []
        for s in seeds:
            ii, xs, ts, ns = [], [], [], []
            for x in s:
                x = x.to(dev)
                if idx is None:
                    ii.append(knn_indices(x.float(), k_max, TIE_SEED))
                c = _centred64(x)
                ts.append(float((c * c).sum()))
                ns.append(float(_gram_norm(c)))
                xs.append(c.float().to(keep))
                del c, x
            if idx is None:
                lists.append(torch.stack(ii))
            self.xc.append(xs)
            self.tr.append(ts)
            self.nrm.append(ns)
        self.idx = idx.to(dev) if idx is not None else torch.stack(lists)  # [S, Lt, n, k_max]
        self.S, self.L = len(self.xc), len(self.xc[0])
        self.n = self.xc[0][0].shape[0]


def _gram_norm(c: torch.Tensor) -> torch.Tensor:
    """||Xc^T Xc||_F, via the n x n side when d > n. The product is a float32 GEMM (blocked
    accumulation on the GPU; checked against float64 in the run's first-cell check), its
    squared sum float64."""
    c = c.float()
    g = (c @ c.T) if c.shape[1] > c.shape[0] else (c.T @ c)
    return g.double().norm()


def unit_gram(c: torch.Tensor) -> torch.Tensor:
    """Centred Gram Kc / ||Kc||_F (float32; the norm in float64). c: centred features."""
    c = c.float()
    k = c @ c.T
    return (k / k.double().norm()).float()


def gram_dots(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 22) -> torch.Tensor:
    """[La, n, n] x [Lb, n, n] -> [La, Lb] Frobenius products, float32 chunks summed in float64."""
    a, b = a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)
    out = torch.zeros(a.shape[0], b.shape[0], dtype=torch.float64, device=a.device)
    for s in range(0, a.shape[1], chunk):
        out += (a[:, s : s + chunk] @ b[:, s : s + chunk].T).double()
    return out


def cka_null_max(t: Target, r: TextRep, perms: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Per permutation: max over cells, and over the first text layer, of the seed-mean CKA."""
    acc = torch.zeros(len(perms), r.L, t.grams.shape[0], dtype=torch.float64, device=t.grams.device)
    for s in range(r.S):
        tg = torch.stack([unit_gram(x.to(t.grams.device)) for x in r.xc[s]])  # [Lt, n, n]
        for j, p in enumerate(perms):
            acc[j] += gram_dots(tg, t.grams[:, p][:, :, p])
        del tg
    acc /= r.S
    return acc.flatten(1).max(1).values, acc[:, 0].max(1).values


def knn_items(t: Target, r: TextRep, perm: torch.Tensor | None = None) -> torch.Tensor:
    """Seed-mean per-item overlaps [ks, Lt, Lv, n]. Text item i is paired with image perm[i].

    Items are indexed by image u (text item perm^-1[u]); the vision rank matrix is read in place
    and the text side carries the permutation (no n x n copy per permutation)."""
    n, km, lv = r.n, r.idx.shape[-1], t.ranks.shape[0]
    if perm is None:
        mapped = r.idx
    else:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n, device=perm.device)
        mapped = perm[r.idx[:, :, inv]]  # row u: text item inv[u]'s neighbours, as image indices
    out = torch.zeros(len(KS), r.L, lv, n, device=r.idx.device)
    for s in range(r.S):
        flat = mapped[s].permute(1, 0, 2).reshape(n, r.L * km)  # [n, Lt*km]
        for v in range(lv):
            ra = t.ranks[v].gather(1, flat).view(n, r.L, km)  # vision rank of each text neighbour
            for j, k in enumerate(KS):
                out[j, :, v] += (ra[:, :, :k] < k).sum(-1).T.float() / k
    return out / r.S


def cka_grid(t: Target, r: TextRep, perm: torch.Tensor | None = None) -> torch.Tensor:
    """Seed-mean CKA [Lt, Lv] float64 (perm: text item i paired with image perm[i])."""
    out = torch.zeros(r.L, len(t.yc), dtype=torch.float64, device=t.ranks.device)
    y = t.ycat if perm is None else t.ycat[perm]
    tn = torch.tensor(t.nrm, dtype=torch.float64, device=out.device)
    for s in range(r.S):
        for i, x in enumerate(r.xc[s]):
            parts = (x.to(y.device).T @ y).split(t._splits, dim=1)
            sq = torch.stack([(c.double() ** 2).sum() for c in parts])
            out[i] += sq / (r.nrm[s][i] * tn)
    return out / r.S


def cka_null_grid(t: Target, r: TextRep) -> torch.Tensor:
    """Seed-mean exact null [Lt, Lv]."""
    out = torch.zeros(r.L, len(t.yc), dtype=torch.float64)
    for s in range(r.S):
        for i in range(r.L):
            for v in range(len(t.yc)):
                out[i, v] += r.tr[s][i] * t.tr[v] / ((r.n - 1) * r.nrm[s][i] * t.nrm[v])
    return out / r.S


@torch.no_grad()
def score(t: Target, r: TextRep, p_knn: int = 200, p_cka: int = 200, seed: int = 0) -> dict:
    """Grids, nulls of the max, and per-item overlaps of one representation x one target."""
    assert t.n == r.n
    dev = t.ranks.device
    items = knn_items(t, r)
    knn = items.mean(-1)  # [ks, Lt, Lv]
    cka = cka_grid(t, r)
    gen = torch.Generator().manual_seed(seed)
    perms = [torch.randperm(r.n, generator=gen).to(dev) for _ in range(max(p_knn, p_cka))]
    knn_max, knn_max0 = [], []
    for p in perms[:p_knn]:
        g = knn_items(t, r, p).mean(-1)
        knn_max.append(g.flatten(1).max(1).values)
        knn_max0.append(g[:, 0].max(1).values)
    cka_max, cka_max0 = cka_null_max(t, r, perms[:p_cka]) if p_cka else (torch.zeros(0), torch.zeros(0))
    return {
        "items": items,
        "knn": knn.cpu(),
        "cka": cka.cpu(),
        "cka_mu0": cka_null_grid(t, r),
        "knn_mu0": torch.tensor([k / (r.n - 1) for k in KS], dtype=torch.float64),
        "knn_nullmax": torch.stack(knn_max).cpu() if knn_max else torch.zeros(0, len(KS)),  # [P, ks]
        "knn_nullmax0": torch.stack(knn_max0).cpu() if knn_max0 else torch.zeros(0, len(KS)),
        "cka_nullmax": cka_max.cpu(),  # [P]
        "cka_nullmax0": cka_max0.cpu(),
    }


@torch.no_grad()
def cka_jackknife(t: Target, r: TextRep, cells: list[tuple[int, int]], blocks: int = 20, seed: int = 0):
    """Delete-one-block jackknife of the seed-mean calibrated CKA at the given cells.
    Returns {cell: [blocks] leave-block-out calibrated values} (float64)."""
    n = r.n
    gen = torch.Generator().manual_seed(seed)
    block = torch.randperm(n, generator=gen) % blocks
    out = {c: [] for c in cells}
    for b in range(blocks):
        keep = (block != b).nonzero().squeeze(1).to(t.ranks.device)
        m = len(keep)
        for i, v in cells:
            y = _centred64(t.yc[v][keep])
            ly, ny = (y * y).sum(), _gram_norm(y)
            acc = 0.0
            for s in range(r.S):
                x = _centred64(r.xc[s][i].to(keep.device)[keep])
                cross = (x.float().T @ y.float()).double()
                lx, nx = (x * x).sum(), _gram_norm(x)
                acc += float(((cross * cross).sum() - lx * ly / (m - 1)) / (nx * ny))
            out[(i, v)].append(acc / r.S)
    return out
