"""exp-032 Part B / exp-033: word shuffles, condition bookkeeping, relational-sentence finder."""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from geoprh.word_shuffle import shuffle_texts, shuffle_words

ROOT = Path(__file__).resolve().parents[1] / "experiments"


def _module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


TEXTS = [
    "A red tram stands next to a grey stone building.",
    "Map",
    "",
    "Samuel W. Gould, US Representative from Maine",
    "a b c d e f g h",
]


def test_shuffle_keeps_words_and_is_keyed_by_row():
    out = shuffle_texts(TEXTS, 0)
    for a, b in zip(TEXTS, out, strict=True):
        assert Counter(a.split()) == Counter(b.split())
    assert out == shuffle_texts(TEXTS, 0)  # deterministic
    assert out[1] == "Map" and out[2] == ""  # nothing to shuffle
    assert shuffle_texts(TEXTS, 1) != out  # seed matters
    # a caption's shuffle depends on its row, not on its position in the list
    sub = shuffle_texts([TEXTS[4]], 0, rows=[4])
    assert sub[0] == out[4]


def test_shuffle_matches_exp031():
    src =(ROOT / "exp-031-shuffled-capability" / "extract.py").read_text()
    ns: dict = {"np": np}
    start = src.index("def shuffle_words")
    end = src.index("def parse_transform")
    exec(src[start:end], ns)
    for i, t in enumerate(TEXTS):
        assert shuffle_words(t, np.random.default_rng([3, i])) == ns["shuffle_words"](
            t, np.random.default_rng([3, i])
        )


def test_conditions_and_seeds():
    rb = pytest.importorskip("torch") and _module(
        "exp032_run_b", ROOT / "exp-032-ngram-graded-order" / "run_b.py"
    )
    assert rb.conditions("gemrel") == ["intact", "wshuf0", "wshuf1"]
    assert rb.conditions("orig") == [
        "intact", "nofunc", "wshuf0", "wshuf1", "nofunc_wshuf0", "nofunc_wshuf1",
    ]  # fmt: skip
    assert rb.base_and_seed("nofunc_wshuf1") == ("nofunc", 1)
    assert rb.base_and_seed("wshuf0") == ("intact", 0)
    assert rb.base_and_seed("nofunc") == ("nofunc", None)
    h = rb.halves(11)
    assert len(h["A"]) == 5 and len(h["B"]) == 6
    assert sorted(np.concatenate([h["A"], h["B"]]).tolist()) == list(range(11))


@pytest.fixture(scope="module")
def nlp():
    spacy = pytest.importorskip("spacy")
    pytest.importorskip("nltk")
    from nltk.corpus import wordnet as wn

    try:
        wn.synsets("dog")
        return spacy.load("en_core_web_sm")
    except (LookupError, OSError):
        pytest.skip("en_core_web_sm or WordNet data missing")


def test_relational_finder(nlp):
    rel = _module("exp033_relational", ROOT / "exp-033-meaning-reorder" / "relational.py")

    def found(t):
        return {k for k, v in rel.relations(next(nlp(t).sents)).items() if v}

    assert "agent_patient" in found("A boy chases a brown dog across the lawn.")
    assert "attribute_object" in found("A red tram stands beside a grey stone building.")
    assert "spatial" in found("A bicycle leans against a brick wall beside a wooden bench.")
    assert "spatial" in found("A woman holds a child in front of a church in the old town.")
    assert "spatial_lr" in found("A small dog sits to the left of a large wooden chair.")
    assert not found("The image shows a view of the city at night.")
    assert not found("Portrait of Johann Strauss II, Austrian composer, around 1870.")
    doc = nlp("This photograph shows a museum hall. A man in a red coat holds a small dog on a leash.")
    r = rel.first_relational(doc)
    assert r is not None and r["sentence_index"] == 1 and r["sentence"].startswith("A man")
