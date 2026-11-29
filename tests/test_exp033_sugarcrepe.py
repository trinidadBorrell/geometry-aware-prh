"""exp-033: item selection, lexical features, bootstrap measures."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("sklearn")
ROOT = Path(__file__).resolve().parents[1] / "experiments"


def _module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def R():
    return _module("exp033_run", ROOT / "exp-033-meaning-reorder" / "run.py")


def test_select_items_one_per_image(R, tmp_path):
    rows = {
        "0": {"id": 0, "filename": "a.jpg", "caption": "p1a", "caption2": "p2a", "negative_caption": "na"},
        "1": {"id": 1, "filename": "a.jpg", "caption": "p1b", "caption2": "p2b", "negative_caption": "nb"},
        "2": {"id": 2, "filename": "b.jpg", "caption": "p1c", "caption2": "p2c", "negative_caption": "nc"},
    }
    (tmp_path / "s1.json").write_text(json.dumps(rows))
    (tmp_path / "s2.json").write_text(json.dumps({"0": {**rows["2"], "id": 7}}))
    it = R.select_items(tmp_path, ["s1", "s2"])
    assert [x["filename"] for x in it] == ["a.jpg", "b.jpg"]
    assert it[0]["P1"] == "p1a" and it[0]["N"] == "na"  # lowest id wins


def test_lexical_blind_to_word_swaps(R):
    texts = {
        "P1": ["a purple laptop and an orange pen", "a red car near a white van", "a dog on a sofa"],
        "N": ["an orange laptop and a purple pen", "a white car near a red van", "a sofa on a dog"],
    }
    f = R.lexical_by_condition(texts, "tfidf")
    assert torch.allclose(f["P1"], f["N"])  # same words -> same vector
    rep = {c: v + v for c, v in texts.items()}  # every bigram in >= 2 captions
    g = R.lexical_by_condition(rep, "ngram")
    assert not torch.allclose(g["P1"], g["N"])  # "purple laptop" vs "orange laptop"
    assert R.same_bag_share(texts["P1"], texts["N"]) == 1.0


def test_bootstrap_measures(R):
    from geoprh import lexical as lex

    g = torch.Generator().manual_seed(0)
    x = torch.nn.functional.normalize(torch.randn(60, 8, generator=g), dim=-1)
    r = torch.arange(60)
    # identical spaces: every neighbour shared
    assert R.mutual_knn(x, x, r, 5) == pytest.approx(1 - 5 / 59)
    # a resample with copies: copies are never each other's neighbours
    rr = torch.cat([r, r[:10]])
    nn = R._knn(x, rr, 5)
    for i in range(len(rr)):
        assert all(rr[j] != rr[i] for j in nn[i].tolist())
    # CKA of a space with itself is 1 minus its null
    c = R.cka(x, x, r, lex)
    a = lex.centred_unit_gram(x @ x.T)
    assert c == pytest.approx(1 - float(a.trace()) ** 2 / 59, abs=1e-5)


def test_contrast(R):
    a, b = np.array([0.5, 0.4, 0.6, 0.5]), np.array([0.3, 0.3, 0.3, 0.3])
    c = R.contrast(a, b)
    assert c["est"] == pytest.approx(0.2) and c["ci"][0] < 0.2 < c["ci"][1]
