"""exp-043: Gram-based rung scoring equals exp-036's scorer; vector reading; random projection."""

import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

EXP = Path(__file__).resolve().parents[1] / "experiments" / "exp-043-lexical-ladder"


def _load(name, f):
    spec = importlib.util.spec_from_file_location(name, EXP / f)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_class_texts_keep_the_number_of_words():
    P = _load("exp043_prepare", "prepare.py")
    docs = [[("A ", True, "DET"), ("red ", True, "ADJ"), ("tram", True, "NOUN"), (". ", False, "PUNCT"), ("Stop", True, "NOUN")], [("go", True, "VERB")]]
    out = P.class_texts(docs)
    assert out["only_noun"] == ["tram Stop", ""]
    for s in P.SEEDS:
        assert [len(x.split()) for x in out[f"control_noun_{s}"]] == [2, 0]


def test_read_vectors_prefers_exact_lowercase(tmp_path):
    R = _load("exp043_run", "run.py")
    f = tmp_path / "v.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("v.txt", "4 2\nTram 1 1\nTRAM 9 9\ntram 2 2\nParis 3 3\nPARIS 8 8\nnope 5 5\n")
    v = R.read_vectors(f, {"tram", "paris"}, dim=2)
    assert set(v) == {"tram", "paris"}
    assert v["tram"].tolist() == [2, 2] and v["paris"].tolist() == [3, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="scorer runs on the GPU")
def test_score_equals_exp036():
    R = _load("exp043_run", "run.py")
    import run_fixed as RF
    import scorer as SC

    g = torch.Generator().manual_seed(1)
    z = torch.randn(400, 8, generator=g)
    layers = [torch.nn.functional.normalize(z @ torch.randn(8, 30, generator=g) + torch.randn(400, 30, generator=g), dim=1) for _ in range(3)]
    feats = [(z @ torch.randn(8, d, generator=g) + torch.randn(400, d, generator=g)).numpy() for d in (20, 600)]
    t = SC.Target.build("t", layers, list("abc"), "cuda")
    old = RF.score_rungs(t, SC.TextRep([[R.R36._dense_unit(x) for x in feats]], "cuda"), 20)
    new = R.score(t, R.Rungs(feats), R.permutations(400, 20))
    for a, b in zip(old, new, strict=True):
        for k in ("knn", "cka", "cka_mu0", "knn_nullmax", "cka_nullmax"):
            assert torch.allclose(a[k].double(), b[k].double(), atol=1e-6), k


def test_random_vectors_approach_word_counts():
    rng = np.random.default_rng(0)
    x = rng.poisson(0.05, (200, 500)).astype(np.float32) + np.eye(200, 500, dtype=np.float32)
    def unit(m):
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    cos = unit(x) @ unit(x).T
    err = []
    for d in (64, 4096):
        p = unit(x @ rng.standard_normal((500, d)))
        err.append(np.abs(p @ p.T - cos).mean())
    assert err[1] < err[0] / 4 and err[1] < 0.02
