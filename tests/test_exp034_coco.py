"""exp-034: COCO preparation helpers and the ladder's lexical rung."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "exp-034-coco-replication"


def _module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_captions_by_image_orders_by_annotation_id(tmp_path):
    P = _module("exp034_prepare", ROOT / "prepare.py")
    ann = {"annotations": [
        {"id": 9, "image_id": 1, "caption": "second  caption "},
        {"id": 3, "image_id": 1, "caption": "first caption"},
        {"id": 5, "image_id": 2, "caption": "only one"},
    ]}  # fmt: skip
    f = tmp_path / "a.json"
    f.write_text(json.dumps(ann))
    caps = P.captions_by_image(f)
    assert caps[1] == ["first caption", "second caption"] and caps[2] == ["only one"]


def test_coco1024_is_fixed_and_sorted():
    P = _module("exp034_prepare", ROOT / "prepare.py")
    a, b = P.coco1024(list(range(5000))), P.coco1024(list(range(5000)))
    assert a == b and a == sorted(a) and len(a) == 1024 and len(set(a)) == 1024


def test_ladder_lexical_configs():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    L = _module("exp034_ladder", ROOT / "ladder.py")
    texts = ["a red tram on a street", "a red bus on a street", "two dogs on a beach", "a dog on sand"] * 2
    f = L.lexical(texts)
    assert {"tfidf__stop__plain", "tfidf__all__sub", "ngram__stop__sub", "ngram__all__sub"} <= set(f)
    for x in f.values():
        assert x.shape[0] == len(texts)
