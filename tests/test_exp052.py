"""exp-052: restricted neighbours with ties, the shared-permutation scorer against exp-040's, noun-disjoint candidates, cluster split."""

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

X = Path(__file__).resolve().parent.parent / "experiments"
sys.path.insert(0, str(X / "exp-052-word-disjoint"))
import common as C  # noqa: E402

from geoprh.metrics import knn_indices  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_knn_without_restriction_is_e1s():
    x = F.normalize((torch.randn(400, 6) > 0.5).float() + 1e-3, dim=-1).to(DEV)  # many exact ties
    assert torch.equal(C.knn_within(x, ~torch.eye(400, dtype=torch.bool, device=DEV), 100), knn_indices(x, 100, 0))


def test_knn_within_brute_force():
    x, m = F.normalize(torch.randn(300, 8), dim=-1).to(DEV), torch.rand(300, 300, device=DEV) < 0.6
    m.fill_diagonal_(False)
    got, s = C.knn_within(x, m, 100, chunk=77), x @ x.T
    for i in range(0, 300, 37):
        c = m[i].nonzero().squeeze(1)
        assert got[i].tolist() == c[s[i, c].argsort(descending=True)][:100].tolist()


def test_scores_equal_exp040(monkeypatch):
    monkeypatch.setattr(C, "MIN_CANDIDATES", 1)  # exp-040 counts every caption
    R40 = C.R36._module("exp040", X / "exp-040-beyond-words" / "beyond_words.py")
    n, g = 500, torch.Generator().manual_seed(1)
    z = torch.randn(n, 10, generator=g)
    vis = [F.normalize(z + 0.8 * torch.randn(n, 10, generator=g), dim=-1).to(DEV) for _ in range(3)]
    m = torch.rand(n, n, generator=g).to(DEV) < 0.7
    m.fill_diagonal_(False)
    reps = {r: torch.stack([C.knn_within(F.normalize(z + e * torch.randn(n, 10, generator=g), dim=-1).to(DEV), m) for e in (0.5, 1.0)]) for r in "ab"}
    want = R40.restricted_scores(reps, vis, m, 6)
    idx = torch.cat([reps["a"], reps["b"]]).short()
    got = C.score_all(idx, vis, m, 6)
    for i, r in enumerate("ab"):
        for j, k in enumerate(C.KS):
            grid, null = got["grid"][j, 2 * i : 2 * i + 2], got["null"][:, j, 2 * i : 2 * i + 2].max(1).values
            assert float(grid.max()) == pytest.approx(want[r][k]["raw"], abs=1e-6)
            assert float(null.mean()) == pytest.approx(want[r][k]["null"], abs=1e-6)
            t, v = divmod(int(grid.argmax()), 3)
            items = C.overlaps(idx[2 * i + t], C.ranks_of(vis[v] @ vis[v].T, m), k)
            assert torch.allclose(items.cpu(), torch.from_numpy(want[r][k]["items"]).float(), atol=1e-3)


def test_noun_candidates_and_generic_nouns(tmp_path):
    caps = [["view", "cat"], ["view", "dog"], ["view", "cat", "sofa"], ["view", "tree"], ["paris"]]
    for i in range(2):  # two interleaved parts, as tag.py writes them
        (tmp_path / f"x_y_{i}of2.json").write_text(json.dumps([{"NOUN": c, "PROPN": []} for c in caps[i::2]]))
    C.GENERIC["test"], C.GENERIC["strict"] = 0.8, 1.01
    m, strict = (C.allowed_for("x/y", ["t"] * 5, c, tmp_path) for c in ("test", "strict"))
    assert C.noun_sets(tmp_path, "x/y", 0.8)[1] == ["view"]
    assert m[0].tolist() == [False, True, False, True, True] and torch.equal(m, m.T) and not m.diagonal().any()
    assert strict[0].tolist() == [False, False, False, False, True]


def test_captions_with_few_candidates_do_not_count():
    n = 300
    m = ~torch.eye(n, dtype=torch.bool, device=DEV)
    m[:50, 60:] = False  # 59 candidates: too few at k = 10, where 100 are needed
    ok = C.enough(m)
    assert ok[0].tolist() == [False] * 50 + [True] * 250 and int(ok[1].sum()) == 250
    x = F.normalize(torch.randn(n, 8), dim=-1).to(DEV)
    idx, r = C.knn_within(x, m)[None].short(), C.ranks_of(x @ x.T, m)
    idx[0, :50] = 0  # broken lists of captions that must not matter
    assert float(C.grids(idx, r, ok)[0, 0]) == pytest.approx(1.0)


def test_function_words_removed():
    assert C.without_function_words(["A cat on the sofa.", "of the"]) == ["cat sofa", "of the"]


def test_cluster_split_equals_mean_replacement():
    import anatomy as A

    x, y, lab = torch.randn(60, 200), torch.randn(60, 7), torch.arange(60) % 5
    oh = F.one_hot(lab, 5).float()
    P, size = oh / oh.sum(0), oh.sum(0).sqrt()[:, None]
    want = float(((oh @ (P.T @ x)).T @ (oh @ (P.T @ y))).pow(2).sum())
    assert A.fro(size * (P.T @ x), size * (P.T @ y)) == pytest.approx(want, rel=1e-4)
    assert A.fro(x, y) == pytest.approx(float((x.T @ y).pow(2).sum()), rel=1e-4)
