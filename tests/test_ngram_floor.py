"""exp-032 Part A: the Gram path must score exactly like exp-022's feature path."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1] / "experiments"


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RA = _module("exp032_run_a", ROOT / "exp-032-ngram-graded-order" / "run_a.py")
P1 = _module("exp022_run", ROOT / "exp-022-lexical-validation" / "run.py")


def test_gram_is_exact_for_sparse_input():
    rng = np.random.default_rng(0)
    x = sp.random(300, 5000, density=0.01, random_state=1, format="csr", dtype=np.float64)
    x[:, :20] = rng.random((300, 20))  # some frequent columns
    k = RA.gram(x, dense_cols=64)
    ref = torch.from_numpy((x @ x.T).toarray())
    assert torch.allclose(k, ref, atol=1e-12)


def test_rep_from_gram_scores_like_the_feature_path():
    rng = np.random.default_rng(1)
    n, ks = 400, [5, 20]
    target = P1.Rep(
        [F.normalize(torch.randn(n, 32), dim=-1) for _ in range(2)],
        ["0", "1"],
        k_max=max(ks),
        ranks=True,
        hsic=False,
    )
    x = sp.random(n, 3000, density=0.02, random_state=2, format="csr", dtype=np.float32)
    shared = sp.csr_matrix((rng.random((n, 1)) > 0.5).astype(np.float32))  # ties, a frequent column
    x = sp.hstack([x, shared]).tocsr()
    xt = F.normalize(torch.from_numpy(x.toarray()), dim=-1)
    ref = P1.measure(
        target, P1.Rep([xt], ["k"], k_max=max(ks), ranks=False, hsic=False), ks, debiased=False
    )
    k = RA.gram(sp.csr_matrix(xt.numpy()))
    ours = P1.measure(target, RA.rep_from_gram(k, "k", max(ks), P1), ks, debiased=False)
    assert np.allclose(ours["cka"], ref["cka"], atol=1e-6)
    assert np.allclose(ours["cka_mu0"], ref["cka_mu0"], atol=1e-6)
    for key in ref["knn"]:
        assert np.allclose(ours["knn"][key], ref["knn"][key], atol=1e-6)


def test_stopword_ngrams_are_content_word_pairs():
    v = RA.vectorizer((2, 2), stop=True, sublinear=False, min_df=1).fit(
        ["a red tram on the street"]
    )
    assert set(v.get_feature_names_out()) == {"red tram", "tram street"}
