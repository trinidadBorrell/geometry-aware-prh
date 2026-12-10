"""exp-036 scorer against the canonical float64 metrics (geoprh.metrics), on small CPU data."""

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from geoprh import metrics as M

spec = importlib.util.spec_from_file_location(
    "exp036_scorer", Path(__file__).parents[1] / "experiments" / "exp-036-regime-ladder" / "scorer.py"
)
S = importlib.util.module_from_spec(spec)
sys.modules["exp036_scorer"] = S
spec.loader.exec_module(S)


def _data(n=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 8, generator=g)
    vis = [F.normalize(z @ torch.randn(8, 24, generator=g) + 0.5 * torch.randn(n, 24, generator=g), dim=-1) for _ in range(3)]
    txt = [[F.normalize(z @ torch.randn(8, 16, generator=g) + torch.randn(n, 16, generator=g), dim=-1) for _ in range(2)] for _ in range(2)]
    return vis, txt


def test_grids_match_metrics():
    vis, txt = _data()
    t = S.Target.build("v", vis, ["0", "1", "2"], "cpu")
    r = S.TextRep(txt, "cpu")
    out = S.score(t, r, p_knn=3, p_cka=2)
    for i in range(2):
        for v in range(3):
            for j, k in enumerate(S.KS):
                want = sum(M.mutual_knn(txt[s][i], vis[v], k, tie_seed=0) for s in range(2)) / 2
                assert abs(float(out["knn"][j, i, v]) - want) < 1e-6
            want = sum(M.cka_linear(txt[s][i], vis[v]) for s in range(2)) / 2
            assert abs(float(out["cka"][i, v]) - want) < 1e-5
            want = sum(M.cka_null(txt[s][i], vis[v]) for s in range(2)) / 2
            assert abs(float(out["cka_mu0"][i, v]) - want) < 1e-5


def test_permuted_pairing():
    vis, txt = _data(seed=1)
    t = S.Target.build("v", vis, ["0", "1", "2"], "cpu")
    r = S.TextRep(txt[:1], "cpu")
    perm = torch.randperm(300, generator=torch.Generator().manual_seed(3))
    got = S.knn_items(t, r, perm).mean(-1)
    cka = S.cka_grid(t, r, perm)
    for i in range(2):
        for v in range(3):
            assert abs(float(got[0, i, v]) - M.mutual_knn(txt[0][i], vis[v][perm], 10, tie_seed=0)) < 1e-6
            assert abs(float(cka[i, v]) - M.cka_linear(txt[0][i], vis[v][perm])) < 1e-5


def test_jackknife_blocks():
    vis, txt = _data(seed=2)
    t = S.Target.build("v", vis, ["0", "1", "2"], "cpu")
    r = S.TextRep(txt[:1], "cpu")
    jk = S.cka_jackknife(t, r, [(1, 2)], blocks=5)
    block = torch.randperm(300, generator=torch.Generator().manual_seed(0)) % 5
    keep = (block != 0).nonzero().squeeze(1)
    assert abs(jk[(1, 2)][0] - M.cka_calibrated(txt[0][1][keep], vis[2][keep])) < 1e-5


def test_cka_null_max_gram_path():
    vis, txt = _data(seed=4)
    t = S.Target.build("v", vis, ["0", "1", "2"], "cpu")
    r = S.TextRep(txt, "cpu")
    g = torch.Generator().manual_seed(5)
    perms = [torch.randperm(300, generator=g) for _ in range(3)]
    mx, mx0 = S.cka_null_max(t, r, perms)
    for j, p in enumerate(perms):
        grid = S.cka_grid(t, r, p)
        assert abs(float(mx[j]) - float(grid.max())) < 1e-6
        assert abs(float(mx0[j]) - float(grid[0].max())) < 1e-6


def test_knn_null_matches_knn_sweep():
    """Permuted mutual kNN equals exp-017's knn_sweep (which pairs A's i with B's pi[i])."""
    from geoprh import knn_sweep as ksw

    vis, txt = _data(seed=6)
    t = S.Target.build("v", vis, ["0", "1", "2"], "cpu")
    r = S.TextRep(txt[:1], "cpu")
    a = ksw.build_sweep_cache(vis, 100)
    b = ksw.build_sweep_cache(txt[0], 100)
    perm = torch.randperm(300, generator=torch.Generator().manual_seed(7))
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(300)
    got = S.knn_items(t, r, perm).mean(-1)  # [ks, Lt, Lv]
    want = ksw.scores(a, b, list(S.KS), inv).transpose(1, 2)  # image u <-> text inv[u]
    assert torch.allclose(got, want, atol=1e-6)
