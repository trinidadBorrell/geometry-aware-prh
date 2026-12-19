"""geoprh.partial against direct computations: the identities the pilot's scores rest on."""

import numpy as np
import torch

from geoprh import metrics as M
from geoprh import partial as P

N, K = 300, 10


def _feats(seed: int, shared: np.ndarray | None = None, d: int = 40) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, d))
    if shared is not None:
        x[:, : shared.shape[1]] += shared
    return torch.tensor(x)


def _three():
    rng = np.random.default_rng(0)
    common, words = rng.standard_normal((N, 6)), rng.standard_normal((N, 6))
    x = _feats(1, np.hstack([common, words]))
    y = _feats(2, common)
    z = _feats(3, words)
    return x, y, z


def _unit(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x.double(), dim=1)


def _adjacency(lists: torch.Tensor) -> np.ndarray:
    a = np.zeros((N, N))
    a[np.arange(N)[:, None], lists.numpy()] = 1
    return a[~np.eye(N, dtype=bool)]  # off-diagonal entries


def test_partial_is_the_cosine_of_residuals():
    rng = np.random.default_rng(0)
    x, y, z = (
        v / np.linalg.norm(v) for v in rng.standard_normal((3, 50)) + rng.standard_normal(50)
    )
    rx, ry = x - (x @ z) * z, y - (y @ z) * z
    want = rx @ ry / np.linalg.norm(rx) / np.linalg.norm(ry)
    assert np.isclose(P.partial(x @ y, x @ z, y @ z), want)


def test_cka_from_grams_is_linear_cka_and_a_pearson_correlation():
    x, y, _ = _three()
    gx, gy = P.unit_gram(_unit(x)), P.unit_gram(_unit(y))
    cka = float(P.gram_dots(gx[None], gy[None])[0, 0])
    assert np.isclose(cka, M.cka_linear(_unit(x), _unit(y)), atol=1e-6)
    assert abs(float(gx.sum())) < 1e-4  # entries of a centred Gram have mean 0
    assert np.isclose(cka, np.corrcoef(gx.flatten().numpy(), gy.flatten().numpy())[0, 1], atol=1e-6)


def test_partial_cka_is_the_cka_of_residual_grams():
    x, y, z = _three()
    g = [P.unit_gram(_unit(v)).double().flatten().numpy() for v in (x, y, z)]
    c = lambda a, b: float(a @ b)  # noqa: E731
    res = [v - c(v, g[2]) * g[2] for v in g[:2]]  # regression on G_z (no intercept needed: mean 0)
    want = c(*res) / np.linalg.norm(res[0]) / np.linalg.norm(res[1])
    got = P.partial(c(g[0], g[1]), c(g[0], g[2]), c(g[1], g[2]))
    assert np.isclose(got, want, atol=1e-6)
    assert got < c(g[0], g[1])  # z carries part of the agreement here


def test_mutual_knn_is_a_pearson_correlation_of_adjacencies_and_its_partial_a_partial_correlation():
    x, y, z = _three()
    lists = [M.knn_indices(_unit(v).float(), K, tie_seed=0) for v in (x, y, z)]
    m = [
        float(P.knn_overlap(a[None], P.member(b[None], K), K)[0, 0])
        for a, b in ((lists[0], lists[1]), (lists[0], lists[2]), (lists[1], lists[2]))
    ]
    assert np.isclose(m[0], M.mutual_knn(_unit(x).float(), _unit(y).float(), K, tie_seed=0))
    ax, ay, az = (_adjacency(v) for v in lists)
    r = [P.knn_corr(v, N, K) for v in m]
    assert np.allclose(r, [np.corrcoef(a, b)[0, 1] for a, b in ((ax, ay), (ax, az), (ay, az))])
    design = np.column_stack(
        [np.ones_like(az), az]
    )  # partial correlation: correlate the residuals on [1, A_z]
    res = [v - design @ np.linalg.lstsq(design, v, rcond=None)[0] for v in (ax, ay)]
    assert np.isclose(P.partial(*r), np.corrcoef(*res)[0, 1])


def test_permuted_pairing_equals_rescoring_the_permuted_images():
    """Caption i paired with image p[i]: the fast paths equal scoring x against y[p] from scratch."""
    x, y, _ = _three()
    p = torch.randperm(N, generator=torch.Generator().manual_seed(1))
    lx = M.knn_indices(_unit(x).float(), K, tie_seed=0)
    ly = M.knn_indices(_unit(y).float(), K, tie_seed=0)
    fast = float(P.knn_overlap(lx[None], P.member(ly[None], K), K, p)[0, 0])
    assert np.isclose(fast, M.mutual_knn(_unit(x).float(), _unit(y)[p].float(), K, tie_seed=0))
    gx, gy = P.unit_gram(_unit(x))[None], P.unit_gram(_unit(y))[None]
    fast = float(P.gram_dots(gx, P.permuted_grams(gy, p))[0, 0])
    assert np.isclose(fast, M.cka_linear(_unit(x), _unit(y)[p]), atol=1e-6)


def test_grids_cover_every_layer_pair():
    x, y, z = _three()
    xs, ys = [x, x + z], [y, z, y + z]
    lx = torch.stack([M.knn_indices(_unit(v).float(), K, tie_seed=0) for v in xs])
    ly = torch.stack([M.knn_indices(_unit(v).float(), K, tie_seed=0) for v in ys])
    grid = P.knn_overlap(lx, P.member(ly, K), K)
    assert grid.shape == (2, 3)
    for i, a in enumerate(xs):
        for j, b in enumerate(ys):
            assert np.isclose(
                grid[i, j], M.mutual_knn(_unit(a).float(), _unit(b).float(), K, tie_seed=0)
            )
    g = P.gram_dots(
        torch.stack([P.unit_gram(_unit(v)) for v in xs]),
        torch.stack([P.unit_gram(_unit(v)) for v in ys]),
    )
    for i, a in enumerate(xs):
        for j, b in enumerate(ys):
            assert np.isclose(g[i, j], M.cka_linear(_unit(a), _unit(b)), atol=1e-6)
