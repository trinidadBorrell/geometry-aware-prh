"""exp-053: many-k overlaps against exp-052's scorer, feature-space CKA against the Gram form."""

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

X = Path(__file__).resolve().parent.parent / "experiments"
s = importlib.util.spec_from_file_location("exp053_run", X / "exp-053-trend-breakdown/run.py")
R = importlib.util.module_from_spec(s)
s.loader.exec_module(R)
C = R.C
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_overlap_equals_exp052():
    n, g = 1200, torch.Generator().manual_seed(1)
    z = torch.randn(n, 10, generator=g)
    vis = [F.normalize(z + 0.8 * torch.randn(n, 10, generator=g), dim=-1).to(DEV) for _ in range(3)]
    m = (torch.rand(n, n, generator=g) < 0.9).to(DEV)
    m.fill_diagonal_(False)
    lists = torch.stack([C.knn_within(F.normalize(z + e * torch.randn(n, 10, generator=g), dim=-1).to(DEV), m) for e in (0.5, 1.0)]).short()
    ks, valid = R.usable(m, [10, 50, 100])
    assert ks == [10, 50, 100] and torch.equal(valid[[0, 2]], C.enough(m))
    want = C.score_all(lists, vis, m, 2)
    got = R.overlap(lists.cpu(), R.vision_buckets(vis, m, ks), ks, valid).cpu()
    assert torch.allclose(got[[0, 2]], want["grid"], atol=1e-9)
    p = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(DEV)
    null = R.overlap(lists.cpu(), R.vision_buckets(vis, m, ks, p), ks, valid).cpu()
    assert torch.allclose(null[[0, 2]].max(-1).values, want["null"][0], atol=1e-9)
    a, b = lists[0, :, :50].long(), vis[1] @ vis[1].T  # k = 50 by hand
    nb = b.masked_fill(~m, float("-inf")).topk(50, 1).indices
    ok = valid[1].nonzero().squeeze(1).tolist()
    assert float(got[1, 0, 1]) == pytest.approx(sum(len(set(a[i].tolist()) & set(nb[i].tolist())) for i in ok) / 50 / len(ok), abs=1e-9)


@pytest.mark.skipif(DEV == "cpu", reason="cuda")
def test_cka_feature_form():
    x, y = torch.randn(400, 30), torch.randn(400, 50)
    y[:, :20] += x[:, :20]
    p = torch.randperm(400).cuda()
    got = R.cka_row(R.centred(x), torch.cat([R.centred(y), R.centred(x)], 1), [50, 30], [p])
    h = lambda q: (lambda c: c @ c.T)(R.SC._centred64(F.normalize(q, dim=-1).cuda()))  # noqa: E731
    k, q = h(x), h(y)
    cos = lambda a, b: float((a * b).sum() / a.norm() / b.norm())  # noqa: E731
    assert got[0].tolist() == pytest.approx([cos(k, q), 1.0], abs=1e-5)
    assert float(got[1, 0]) == pytest.approx(cos(k, q[p][:, p]), abs=1e-5)
