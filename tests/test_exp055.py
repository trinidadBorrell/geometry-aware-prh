"""exp-055: overlap, equal pools, the pooled scorer against brute force, and a whole caption set on synthetic features."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

X = Path(__file__).resolve().parent.parent / "experiments/exp-055-overlap-frontier"
s = importlib.util.spec_from_file_location("exp055_run", X / "run.py")
R = importlib.util.module_from_spec(s)
s.loader.exec_module(R)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def captions(n, words, g):
    return (torch.rand(n, words, generator=g) < torch.linspace(0.4, 0.01, words)).float().to(DEV)


def test_overlap_is_weighted_jaccard():
    g = torch.Generator().manual_seed(0)
    x, w = captions(60, 30, g), torch.rand(30, generator=g) + 1
    x[3] = x[4] = 0
    j = R.overlap(x, w, chunk=17)
    for a, b in ((0, 1), (5, 40), (3, 4), (3, 7)):
        p, q = set(x[a].nonzero().flatten().tolist()), set(x[b].nonzero().flatten().tolist())
        want = sum(float(w[i]) for i in p & q) / max(sum(float(w[i]) for i in p | q), 1e-9)
        assert float(j[a, b]) == pytest.approx(want, abs=1e-6)
    none = (x @ x.T) == 0
    assert torch.equal((j == 0) | torch.eye(60, dtype=torch.bool, device=DEV), none | torch.eye(60, dtype=torch.bool, device=DEV))


def test_pools_are_allowed_distinct_and_nested():
    n, m = 200, 40
    allowed = torch.rand(n, n, device=DEV) < 0.5
    allowed.fill_diagonal_(False)
    allowed[:10, 30:] = False  # too few candidates
    keys = torch.rand(n, n, device=DEV).clamp_(1e-7)
    p, ok = R.pools(allowed, m, keys)
    assert not ok[:10].any() and ok[10:].all()
    for i in range(10, n, 23):
        assert allowed[i, p[i].long()].all() and len(set(p[i].tolist())) == m
    looser = torch.ones(n, n, dtype=torch.bool, device=DEV).fill_diagonal_(False)
    q, _ = R.pools(looser, m, keys)
    kept = [v for v in q[50].tolist() if allowed[50, v]]  # the looser draw's allowed items are in the stricter pool too
    assert set(kept) <= set(p[50].tolist())


@pytest.mark.parametrize("k", [10, 30])
def test_score_against_brute_force(k):
    n, m, g = 150, 60, torch.Generator().manual_seed(1)
    z = torch.randn(n, 6, generator=g)
    sims = [(lambda u: u @ u.T)(F.normalize(z + e * torch.randn(n, 6, generator=g), dim=-1).to(DEV)) for e in (0.3, 0.6, 0.9, 1.2, 1.5)]
    pool, _ = R.pools(~torch.eye(n, dtype=torch.bool, device=DEV), m, torch.rand(n, n, device=DEV).clamp_(1e-7))
    text, vis = torch.stack([R.nearest(s, pool, k, t) for s, t in zip(sims[:3], (True, False, True), strict=True)]), torch.stack(sims[3:])
    perm = torch.randperm(n, generator=g).to(DEV)
    masks = torch.stack([torch.ones(n, dtype=torch.bool), torch.arange(n) % 3 == 0]).to(DEV)
    got = R.score(text, pool, vis, [perm], masks, k, block=37)
    for a, p in enumerate((torch.arange(n, device=DEV), perm)):
        for t in range(3):
            for v in range(2):
                per = []
                for i in range(n):
                    c = pool[i].long()
                    mine = set(c[sims[t][i, c].argsort(descending=True)[:k]].tolist())
                    images = set(c[vis[v][p[i], p[c]].argsort(descending=True)[:k]].tolist())
                    per.append(len(mine & images))
                per = np.array(per)
                assert float(got[0, a, t, v]) == per.sum() and float(got[1, a, t, v]) == per[::3].sum()
                if a == 0:
                    assert np.allclose(R.items(text[t], pool, vis[v], k).cpu().numpy() * k, per, atol=1e-4)


def test_doc_freq_counts_a_lemma_once_per_text():
    df = R.doc_freq(["Dogs and a dog", "the cats", "nothing", "Cat, dog"], ["cat", "cats", "dog", "dogs"], np.array([0, 0, 1, 1]), 2)
    assert df.tolist() == [2, 2]


def test_whole_set(tmp_path, monkeypatch):
    n, g, key = 900, torch.Generator().manual_seed(2), "docci/dfull"
    x = captions(n, 80, g)
    topic = torch.randn(80, 12, generator=g).to(DEV)
    z = x @ topic
    u = lambda e: F.normalize(z + e * torch.randn(n, 12, device=DEV), dim=-1)  # noqa: E731
    texts, vis, llm = [str(i) for i in range(n)], [u(4.0), u(6.0)], [u(3.0), u(5.0)]
    j = {}

    def sources(a, key, texts, main):
        j["main"] = main
        yield "lexical/overlap", 1, lambda i: main, True
        yield "llm/m", 2, lambda i: llm[i] @ llm[i].T, False

    monkeypatch.setattr(R, "sources", sources)
    monkeypatch.setattr(R, "vision", lambda a, v, k: torch.stack([w @ w.T for w in vis]))
    monkeypatch.setattr(R, "incidence", lambda a, k: (x, np.arange(80)))
    monkeypatch.setattr(R, "weights", lambda a, k, used: {"wikitext": torch.linspace(1, 6, 80), "none": torch.ones(80)})
    monkeypatch.setattr(R.C, "texts_of", lambda *a: texts)
    a = SimpleNamespace(e1=None, limit=None, pool=100, draws=2, perms=3, device=DEV, vision=["v"], block=256, layers=2, out=tmp_path, taus=[0.05, 0.1, 0.3])
    R.run_set(a, key)
    rows = {(r["condition"], r["rep"], r["k"]): r for r in map(json.loads, (tmp_path / "docci_dfull.jsonl").read_text().splitlines())}
    info = np.load(tmp_path / "docci_dfull.npz")
    J = j["main"].cpu()
    for t in (0.05, 0.1, 0.3):
        full = (J.le(t).fill_diagonal_(False).sum(1) >= 100).numpy()
        if full.sum() < 45:
            continue
        r = rows[f"tau{t:g}", "llm/m", 10]
        assert r["counted"] == full.sum() == (info["need|wikitext"] <= t).sum()
        per = info[f"items|tau{t:g}|v|llm/m"].astype(float)
        assert per[full].mean() == pytest.approx(r["raw"], abs=2e-3) and 0.07 < r["null"] < 0.14
        if not full.all():
            assert rows[f"free@tau{t:g}", "llm/m", 10]["counted"] == full.sum()
    assert rows["free", "llm/m", 10]["raw"] > rows["free", "llm/m", 10]["null"] + 0.05
    assert ("free", "llm/m", 100) in rows and rows["none@0.5", "llm/m", 10]["counted"] >= 450
