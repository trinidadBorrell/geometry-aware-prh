"""exp-048 validity check on exp-030's binding toy: does each measure read 0 when the text model knows only words?

beta = image-relevant order information (colour-object binding), gamma = order information without binding. At beta = 0
the text model has nothing beyond its bag of words. Control Z: TF-IDF of the caption, or the same model's mean over 8
word shuffles. Scores: calibrated (raw minus the mean of 20 re-pairings of captions with images); deconfounded CKA
(Cui et al. 2022: regression on the control's similarity matrix, negative eigenvalues clipped) for comparison.

    uv run python experiments/exp-048-partial-alignment/toy.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from geoprh import partial as P
from geoprh.metrics import knn_indices

spec = importlib.util.spec_from_file_location(
    "toy", Path(__file__).resolve().parent.parent / "exp-030-deconfounded-trend" / "toy.py"
)
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)
N, K, PERMS = 2000, 10, 20


def unit(a) -> torch.Tensor:
    a = torch.as_tensor(a, dtype=torch.float64)
    return torch.nn.functional.normalize(a - a.mean(0), dim=1)


def side(a):
    u = unit(a)
    lists = knn_indices(u.float(), K, tie_seed=0)[None]
    return lists, P.member(lists, K), P.unit_gram(u)[None]


def psd(g: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh(g.double())
    h = (v * w.clamp(min=0)) @ v.T
    return (h / h.norm()).float()


def _knn(a, mb, p=None) -> float:
    return float(P.knn_corr(P.knn_overlap(a, mb, K, p)[0, 0], N, K))


def _cka(a, b, p=None) -> float:
    return float(P.gram_dots(a, b if p is None else P.permuted_grams(b, p))[0, 0])


def measures(x, y, z, perms) -> dict:
    (lx, _, gx), (_, my, gy), (lz, mz, gz) = x, y, z
    knn, cka = _knn, _cka
    # X is the text model, Y the image side (re-paired by p), Z the control (caption side)
    out = {}
    xz_k, xz_c = knn(lx, mz), cka(gx, gz)
    obs_k = P.partial(knn(lx, my), xz_k, knn(lz, my))
    obs_c = P.partial(cka(gx, gy), xz_c, cka(gz, gy))
    out["CKA"] = cka(gx, gy) - np.mean([cka(gx, gy, p) for p in perms])
    out["partial CKA"] = obs_c - np.mean(
        [P.partial(cka(gx, gy, p), xz_c, cka(gz, gy, p)) for p in perms]
    )
    a, b = float((gx * gz).sum()), float((gy * gz).sum())
    dx, dy = psd(gx[0] - a * gz[0])[None], psd(gy[0] - b * gz[0])[None]
    out["deconfounded CKA"] = cka(dx, dy) - np.mean([cka(dx, dy, p) for p in perms])
    out["mutual kNN"] = knn(lx, my) - np.mean([knn(lx, my, p) for p in perms])
    out["partial mutual kNN"] = obs_k - np.mean(
        [P.partial(knn(lx, my, p), xz_k, knn(lz, my, p)) for p in perms]
    )
    return out


def main() -> None:
    res = {}
    for seed in range(2):
        rng = np.random.default_rng(seed)
        c1, c2, k1, k2, bg, caps = toy.world(N, rng)
        y = side(toy.vision(c1, c2, k1, k2, bg, np.random.default_rng(1000 + seed)))
        hw = np.random.default_rng(2000 + seed).standard_normal((len(toy.VOCAB) ** 2, 16))
        shuffles = [[list(rng.permutation(t)) for t in caps] for _ in range(8)]
        tfidf = side(toy.tfidf(caps))
        perms = [
            torch.randperm(N, generator=torch.Generator().manual_seed(seed * 100 + i))
            for i in range(PERMS)
        ]
        for beta in (0.0, 1.0, 2.0):
            for gamma in (0.0, 1.0):

                def f(c, beta=beta, gamma=gamma, hw=hw, seed=seed):
                    return toy.mlp(
                        toy.text_features(c, beta, gamma, hw), np.random.default_rng(3000 + seed)
                    )

                x = side(f(caps))
                for zn, z in (
                    ("TF-IDF", tfidf),
                    ("own shuffles", side(np.mean([f(s) for s in shuffles], 0))),
                ):
                    if zn == "own shuffles" and beta == gamma == 0:
                        continue  # the model is then a function of the bag: x equals its own shuffle mean
                    for k, v in measures(x, y, z, perms).items():
                        res.setdefault((zn, beta, gamma), {}).setdefault(k, []).append(v)
    print("| control | beta | gamma | " + " | ".join(next(iter(res.values()))) + " |")
    print("|---|---:|---:|" + "---:|" * len(next(iter(res.values()))))
    for (zn, beta, gamma), v in res.items():
        print(
            f"| {zn} | {beta:.0f} | {gamma:.0f} | "
            + " | ".join(f"{np.mean(q):.3f}" for q in v.values())
            + " |"
        )


if __name__ == "__main__":
    main()
