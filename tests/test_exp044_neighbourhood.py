"""exp-044: the rank-based grid equals mutual kNN computed directly, with and without a re-pairing."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from geoprh.metrics import mutual_knn

EXP = Path(__file__).resolve().parents[1] / "experiments" / "exp-044-neighbourhood-size" / "run.py"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="scorer runs on the GPU")
def test_grid_equals_mutual_knn():
    spec = importlib.util.spec_from_file_location("exp044_run", EXP)
    M = importlib.util.module_from_spec(spec)
    sys.modules["exp044_run"] = M
    spec.loader.exec_module(M)
    n, ks = 300, [3, 10, 30]
    g = torch.Generator().manual_seed(1)
    z = torch.randn(n, 6, generator=g)
    unit = lambda x: torch.nn.functional.normalize(x, dim=1)  # noqa: E731
    text = [unit(z @ torch.randn(6, 20, generator=g) + torch.randn(n, 20, generator=g)) for _ in range(3)]
    vision = [unit(z @ torch.randn(6, 25, generator=g) + torch.randn(n, 25, generator=g)) for _ in range(2)]
    tl, vl = M.lists(text, max(ks)), M.lists(vision, max(ks))
    perm = torch.randperm(n, generator=g)
    for p in (None, perm):
        out = M.grid(tl, vl, ks, None if p is None else p.cuda())
        for a, k in enumerate(ks):
            for i, x in enumerate(text):
                for j, y in enumerate(vision):
                    y2 = y if p is None else y[p]
                    assert out[a, i, j].item() == pytest.approx(mutual_knn(x.cuda(), y2.cuda(), k, M.SC.TIE_SEED), abs=1e-6)


def test_sizes_hold_the_fraction_and_the_checks():
    spec = importlib.util.spec_from_file_location("exp044_run2", EXP)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    assert M.sizes(5000) == [5, 10, 25, 50, 100, 250, 500]
    assert M.sizes(10240) == [10, 20, 51, 100, 102, 205, 512, 1024]
