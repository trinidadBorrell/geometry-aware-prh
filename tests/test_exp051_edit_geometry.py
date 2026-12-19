"""exp-051: rows of each item's edits, the local metric G, and the readouts R1 and R2."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def run():
    return _load("exp051_run", ROOT / "experiments/exp-051-edit-geometry/run.py")


@pytest.fixture(scope="module")
def an():
    return _load("exp051_analyze", ROOT / "experiments/exp-051-edit-geometry/analyze.py")


def _data():
    five = [[f"c{j} img{i}" for i in range(3)] for j in range(5)]
    items = [
        {"P1": "c0 img0", "N": "n0", "P2": "p0", "D": "d0", "O": [1, 2, 3, 4], "image": 0},
        {"P1": "c1 img2", "N": "n1", "P2": "p1", "D": None, "O": [0, 2, 3, 4], "image": 1},
    ]
    uniq = sorted({"c0 img0", "c1 img2", "n0", "p0", "d0", "n1", "p1"})
    return SimpleNamespace(
        uniq=uniq, row={t: i for i, t in enumerate(uniq)}, items=items, five=five, pool=[0, 2]
    )


def test_rows(run):
    d = _data()
    texts, base, dirs = run.rows(d)
    assert texts[: len(d.uniq)] == d.uniq and len(set(texts)) == len(texts)
    assert [texts[b] for b in base] == ["c0 img0", "c1 img2"]
    assert [texts[k] for k in dirs[0]] == [
        "n0",
        "p0",
        "d0",
        "c1 img0",
        "c2 img0",
        "c3 img0",
        "c4 img0",
    ]
    assert dirs[1, 2] == -1
    assert [texts[k] for k in dirs[1, 3:]] == ["c0 img2", "c2 img2", "c3 img2", "c4 img2"]


def test_gram(run):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(9, 5, generator=g, dtype=torch.float64)
    base, dirs = np.array([0, 1]), np.array([[2, 3, 4, 5, 6, 7, 8], [2, 3, -1, 5, 6, 7, 8]])
    G = run.gram(x, base, dirs, chunk=1).numpy()
    for i in range(2):
        D = np.stack([(x[k] - x[base[i]]).numpy() if k >= 0 else np.zeros(5) for k in dirs[i]])
        np.testing.assert_allclose(G[i], D @ D.T, atol=1e-12)
    assert np.all(G[1, 2] == 0) and np.all(G[1, :, 2] == 0)


def test_ratios(an):
    G = np.zeros((1, 7, 7))
    G[0, range(7), range(7)] = [
        4.0,
        1.0,
        9.0,
        1.0,
        1.0,
        4.0,
        4.0,
    ]  # N 2, P2 1, D 3, O rms sqrt(2.5)
    r = an.ratios(G)
    assert r["NP"][0] == pytest.approx(1.0)
    assert r["NO"][0] == pytest.approx(np.log2(2 / np.sqrt(2.5)))
    assert r["DN"][0] == pytest.approx(np.log2(1.5))
    G[0, 0, 0] = 0  # same words: no ratio with N
    r = an.ratios(G)
    assert np.isnan(r["NP"][0]) and np.isfinite(r["PO"][0])


def test_spectral(an):
    rng = np.random.default_rng(0)
    D = rng.normal(size=(3, 7, 20))
    GA = D @ D.transpose(0, 2, 1)
    Q = np.linalg.qr(rng.normal(size=(20, 20)))[0]
    GB = 3.0 * (D @ Q) @ (D @ Q).transpose(0, 2, 1)  # rotated and scaled: distance 0
    d, _, _ = an.spectral(GA, GB, list(range(7)))
    np.testing.assert_allclose(d, 0, atol=1e-6)
    S = np.diag([4.0, 1, 1, 1, 1, 1, 1])  # B puts edit 0 four times as far
    d, _, _ = an.spectral(GA, S @ GA @ S, list(range(7)))
    assert np.all(d > 0.1)
    d, _, _ = an.spectral(GA, GA * 0, list(range(7)))  # singular: left out
    assert np.all(np.isnan(d))
    # brute force: generalized eigenvalues from scipy
    from scipy.linalg import eigh

    GB2 = GA[::-1].copy()
    d, _, _ = an.spectral(GA, GB2, [0, 1, 3, 4, 5])
    for i in range(3):
        idx = [0, 1, 3, 4, 5]
        lam = eigh(GA[i][np.ix_(idx, idx)], GB2[i][np.ix_(idx, idx)], eigvals_only=True)
        assert d[i] == pytest.approx(1 - np.sqrt(lam.min() / lam.max()), rel=1e-6)
