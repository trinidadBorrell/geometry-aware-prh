"""exp-058: independent ties, every pair scored on a synthetic set, layer chunks, and one pair against brute force."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

s = importlib.util.spec_from_file_location("exp058_run", Path(__file__).resolve().parent.parent / "experiments/exp-058-unimodal-disjoint/run.py")
R = importlib.util.module_from_spec(s)
s.loader.exec_module(R)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def settings(tmp_path, **k):
    return SimpleNamespace(**{**dict(e1=None, limit=None, pool=100, draws=2, perms=4, device=DEV, chunk=8, block=100, layers=400, out=tmp_path, llms=["a", "b"], vision=["v", "w"]), **k})


def test_ties_are_broken_independently():
    n = 600
    pool, _ = R.X55.pools(~torch.eye(n, dtype=torch.bool, device=DEV), 200, torch.rand(n, n, device=DEV).clamp_(1e-7))
    flat = torch.zeros(n, n, device=DEV)
    a, b = (R.X55.nearest(R.jitter(flat, q), pool, 10, False).long() for q in (0, 1))
    agree = (a[:, :, None] == b[:, None]).any(2).float().mean()
    assert float(agree) == pytest.approx(10 / 200, abs=0.012)


def test_pairs(tmp_path, monkeypatch):
    n, g = 700, torch.Generator().manual_seed(0)
    x = (torch.rand(n, 60, generator=g) < 0.02).float().to(DEV)
    z = torch.randn(n, 8, generator=g).to(DEV)
    u = lambda e: F.normalize(z + e * torch.randn(n, 8, generator=g).to(DEV), dim=-1)  # noqa: E731
    f = {"llm/a": [u(1), u(0.5), u(2)], "llm/b": [u(0.6), u(3)], "lexical/counts": [u(2)], "vision/v": [u(1), u(2)], "vision/w": [u(1)]}
    rep = lambda r: (len(f[r]), lambda i: f[r][i] @ f[r][i].T)  # noqa: E731
    monkeypatch.setattr(R.C, "texts_of", lambda *a: [str(i) for i in range(n)])
    monkeypatch.setattr(R.X55, "incidence", lambda a, k: (x, None))
    monkeypatch.setattr(R, "llm", lambda a, r, k: rep(f"llm/{r}"))
    monkeypatch.setattr(R, "vision", lambda a, v, k: rep(f"vision/{v}"))
    monkeypatch.setattr(R, "lexical", lambda a, t: {"lexical/counts": rep("lexical/counts")})
    out = {}
    for chunk in (1, 8):
        a = settings(tmp_path / str(chunk), chunk=chunk)
        a.out.mkdir()
        for part in ("models", "lexical"):
            R.run_set(a, "coco/c1", part)
        out[chunk] = [json.loads(q) for part in ("models", "lexical") for q in (a.out / f"coco_c1_{part}.jsonl").read_text().splitlines()]
    assert out[1] == out[8] and len(out[1]) == 2 * 10
    per = dict(np.load(tmp_path / "1/coco_c1_models.npz")) | dict(np.load(tmp_path / "1/coco_c1_lexical.npz"))
    for r in out[1]:
        assert per[f"{r['condition']}|{r['a']}|{r['b']}"].astype(float).mean() == pytest.approx(r["raw"], abs=2e-3)
        assert r["raw"] > r["null"] + 0.015 and 0.08 < r["null"] < 0.13
    # one pair by hand, in the same pools
    a = settings(tmp_path)
    allowed = {"tau0": ((x @ x.T) == 0).fill_diagonal_(False), "free": ~torch.eye(n, dtype=torch.bool, device=DEV)}
    pool, want = R.draw_pools(a, allowed, n), []
    sa, sb = (f["llm/b"][0] @ f["llm/b"][0].T).cpu(), (f["vision/w"][0] @ f["vision/w"][0].T).cpu()
    for d in range(2):
        p = pool["tau0", d].long().cpu()
        assert bool(allowed["tau0"].cpu().gather(1, p).all())
        for i in range(n):
            want.append(len(set(p[i][sa[i, p[i]].topk(10).indices].tolist()) & set(p[i][sb[i, p[i]].topk(10).indices].tolist())) / 10)
    r = next(r for r in out[1] if (r["condition"], r["a"], r["b"]) == ("tau0", "llm/b", "vision/w"))
    assert r["cell"] == [0, 0] and r["raw"] == pytest.approx(np.mean(want), abs=1e-6)
