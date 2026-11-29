"""Deconfounded alignment: how well the part of a representation that a baseline cannot predict
aligns with another representation.

`residualise(y, b)` removes from y everything a ridge map from the baseline b predicts, with
cross-fitting: the map is fitted on k - 1 folds and the residual is taken on the held-out fold,
so a high-dimensional baseline cannot absorb y by overfitting. `deconfounded(x, y, b)` scores
those residuals against x with mutual kNN and linear CKA (`geoprh.prh_alignment`), and gives a
permutation null on the residuals. Scores are never subtracted: the baseline is removed from the
features, not from the score.

    res = residualise(y, b)          # [n, d_y]
    out = deconfounded(x, y, b)      # {"mknn": ..., "cka": ..., "mknn_null": ..., ...}
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV

from geoprh import prh_alignment as pa

ALPHAS = np.logspace(-3, 5, 17)
MIN_RESIDUAL_SHARE = 0.01


def residualise(
    y: np.ndarray, b: np.ndarray, folds: int = 5, alphas=ALPHAS, seed: int = 0
) -> np.ndarray:
    """Cross-fitted ridge residuals of y given b, both [n, d]; returns float64 [n, d_y]."""
    y = np.asarray(y, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = y.shape[0]
    order = np.random.default_rng(seed).permutation(n)
    res = np.empty_like(y)
    for test in np.array_split(order, folds):
        train = np.setdiff1d(order, test, assume_unique=True)
        my, mb = y[train].mean(0), b[train].mean(0)
        model = RidgeCV(alphas=alphas, fit_intercept=False).fit(b[train] - mb, y[train] - my)
        res[test] = (y[test] - my) - model.predict(b[test] - mb)
    return res


def _layer(x: np.ndarray) -> pa.Layer:
    t = torch.as_tensor(np.asarray(x, dtype=np.float32))
    return pa.Layer(F.normalize(t - t.mean(0), dim=1), cknna_kmax=pa.KNN_K)


def scores(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Mutual 10-NN and linear CKA between two [n, d] arrays (rows centred and l2-normalised)."""
    a, b = _layer(x), _layer(y)
    return {"mknn": pa.mutual_knn(a, b), "cka": pa.cka(a, b)}


def null(x: np.ndarray, y: np.ndarray, permutations: int = 50, seed: int = 0) -> dict[str, float]:
    """Mean and std of the scores with the rows of x permuted (pairing broken)."""
    rng = np.random.default_rng(seed)
    b = _layer(y)
    vals = {"mknn": [], "cka": []}
    for _ in range(permutations):
        a = _layer(x[rng.permutation(len(x))])
        vals["mknn"].append(pa.mutual_knn(a, b))
        vals["cka"].append(pa.cka(a, b))
    return {f"{m}_null": float(np.mean(v)) for m, v in vals.items()} | {
        f"{m}_null_sd": float(np.std(v)) for m, v in vals.items()
    }


def conditional_null(
    x: np.ndarray, y: np.ndarray, strata: np.ndarray, permutations: int = 50, seed: int = 0
) -> dict[str, float]:
    """Scores with the pairing broken only within strata (Berrett et al. 2020, conditional
    permutation): rows of x are permuted among items with the same stratum label, e.g. the same
    bag of words. Everything any function of the stratum could explain stays in the null."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    groups = [g for g in groups if len(g) > 1]
    b = _layer(y)
    vals = {"mknn": [], "cka": []}
    for _ in range(permutations):
        idx = np.arange(len(x))
        for g in groups:
            idx[g] = rng.permutation(g)
        a = _layer(x[idx])
        vals["mknn"].append(pa.mutual_knn(a, b))
        vals["cka"].append(pa.cka(a, b))
    return {f"{m}_cnull": float(np.mean(v)) for m, v in vals.items()} | {
        f"{m}_cnull_sd": float(np.std(v)) for m, v in vals.items()
    }


def deconfounded(
    x: np.ndarray,
    y: np.ndarray,
    b: np.ndarray,
    permutations: int = 50,
    folds: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Alignment of x with the part of y that b cannot predict, with its permutation null."""
    res = residualise(y, b, folds=folds, seed=seed)
    out = scores(x, res) | null(x, res, permutations=permutations, seed=seed)
    share = float((res**2).sum() / ((y - y.mean(0)) ** 2).sum())
    out["residual_share"] = share
    # If b predicts y almost exactly, the residual is ridge shrinkage inside b's span, and row
    # normalisation makes it look aligned. Scores are meaningless below this share.
    out["degenerate"] = share < MIN_RESIDUAL_SHARE
    return out
