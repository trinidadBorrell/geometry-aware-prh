"""exp-046's CPU scores against a direct computation."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from geoprh import metrics as M

pytest.importorskip("numba")
P = Path(__file__).resolve().parents[1] / "experiments/exp-046-unimodal/cpu.py"
spec = importlib.util.spec_from_file_location("exp046_cpu", P)
C = importlib.util.module_from_spec(spec)
sys.modules["exp046_cpu"] = C
spec.loader.exec_module(C)


def data(n=150):
    g = torch.Generator().manual_seed(1)
    base = torch.randn(n, 12, generator=g)
    make = lambda ss: [torch.nn.functional.normalize(base + s * torch.randn(n, 12, generator=g), dim=-1) for s in ss]  # noqa: E731
    return make((2.0, 0.5, 1.0)), make((1.0, 0.4))


def test_calibrated_equals_direct_maximum_and_null():
    a, b = data()
    A, B = (np.stack([C.knn(x, 20, t) for x in v]) for v, t in ((a, True), (b, False)))
    ps = C.perms(150, 4)
    r = C.calibrated(A, B, ps)
    grid = lambda bb: np.array([[M.mutual_knn(x, y, 10, 0) for y in bb] for x in a])  # noqa: E731
    obs = grid(b)
    assert r["raw"] == pytest.approx(obs.max())
    assert tuple(r["cell"]) == np.unravel_index(obs.argmax(), obs.shape)
    # item inv[r] of a is paired with item r of b, so item i of a with item p[i] of b
    assert r["null"] == pytest.approx(np.mean([grid([y[p] for y in b]).max() for p, _ in ps]))


def test_several_sizes_at_once():
    a, b = data()
    A, B = (np.stack([C.knn(x, 40, False) for x in v]) for v in (a, b))
    one, ks = np.arange(150), np.array([5, 10, 40])
    g = C._counts_ks(A, B, one, one, ks) / (150 * ks)
    for j, k in enumerate(ks):
        assert g[:, :, j] == pytest.approx(np.array([[M.mutual_knn(x, y, int(k), 0) for y in b] for x in a]))


def test_neighbours_within_allowed():
    a, _ = data()
    sim = (a[0] @ a[0].T).numpy()
    allowed = np.random.default_rng(0).random((150, 150)) < 0.6
    np.fill_diagonal(allowed, False)
    p = np.random.default_rng(1).permutation(150)
    got = C._top_allowed(sim, allowed, p, 10)
    q = np.where(allowed, sim[p][:, p], -np.inf)
    assert (got == np.argsort(-q, 1)[:, :10]).all()
