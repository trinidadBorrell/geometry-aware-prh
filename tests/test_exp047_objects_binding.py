import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from geoprh import metrics as M

HERE = Path(__file__).resolve().parents[1] / "experiments/exp-047-objects-binding"


def load(name):
    s = importlib.util.spec_from_file_location(f"exp047_{name}", HERE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    sys.modules[s.name] = m
    s.loader.exec_module(m)
    return m


R = load("run")


def rand(n, d, seed):
    return F.normalize(torch.randn(n, d, generator=torch.Generator().manual_seed(seed)), dim=-1)


def test_pool_knn_matches_the_usual_neighbours_with_ties():
    x = (rand(80, 4, 0) > 0).float()  # integer products: many exact ties
    assert torch.equal(R.pool_knn(x, x, torch.arange(80), 10), M.knn_indices(x, 10, R.TIE))


def test_calibrated_matches_mutual_knn():
    a, b = [rand(120, 8, s) for s in range(3)], [rand(120, 8, s) for s in range(1, 3)]
    mb = R.member(torch.stack([M.knn_indices(x, 10, 0) for x in b]), 10)
    idx = torch.stack([M.knn_indices(x, 10, 0) for x in a])
    perms = [torch.randperm(120, generator=torch.Generator().manual_seed(s)) for s in range(20)]
    r, obs = R.calibrated(idx, mb, perms)
    g = [[float(M.mutual_knn(x, y, 10, tie_seed=0)) for x in a] for y in b]
    assert torch.allclose(obs.double().mean(1) / 10, torch.tensor(g, dtype=torch.float64), atol=1e-6)
    assert r["raw"] == pytest.approx(1.0) and r["cell"] in ([1, 0], [2, 1])
    p = perms[0]
    want = max(float(M.mutual_knn(x, y[p], 10, tie_seed=0)) for x in a for y in b)
    assert R.calibrated(idx, mb, [p])[0]["null"] == pytest.approx(want, abs=1e-6)


def test_same_caption_gives_no_loss_and_profile_is_a_correlation():
    pool, v, own = rand(60, 8, 0), rand(60, 8, 1), torch.tensor([3, 3, 7])
    k = R.pool_knn(pool[own], pool, own, 10)
    assert torch.equal(k[0], k[1]) and not (k == own[:, None]).any()
    s = R.profile_score(pool[own], pool, v, own)
    keep = torch.arange(60) != 7
    want = torch.corrcoef(torch.stack([(pool[7] @ pool.T)[keep], (v[7] @ v.T)[keep]]))[0, 1]
    assert float(s[2]) == pytest.approx(float(want), abs=1e-5)


def test_edits():
    spacy = pytest.importorskip("spacy")
    P = load("prepare")
    nlp = spacy.load("en_core_web_sm")
    e = P.edit(nlp("A red car near a dog."), nlp("A red car near an elephant."))
    assert (e["from"], e["to"], e["n_changed"], e["D"]) == (["dog"], ["elephant"], 1, "A red car near a .")
    e = P.edit(nlp("A purple laptop and an orange pen."), nlp("An orange laptop and a purple pen"))
    assert e["same_words"] and not e["identical"] and e["n_changed"] == 2
    assert P.edit(nlp("A dog runs"), nlp("a dog runs."))["identical"]
