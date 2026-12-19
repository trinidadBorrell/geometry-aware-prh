"""exp-050 pair accounting: pair classes, exact identities, and the whole analysis on synthetic lists."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent.parent / "experiments" / "exp-050-pair-anatomy"
sys.path.insert(0, str(HERE))
import pairs as PA  # noqa: E402

CAPS = [
    "A dog runs on the beach.",
    "Two dogs playing in the sand.",
    "A dog sitting on a couch.",
    "There is a cat on the table.",
    "Giraffes eating leaves.",
]


def rand_lists(rng, n, s=None):
    """[n, 10] (or [s, n, 10]) neighbour lists: distinct, self excluded."""

    def one():
        out = np.empty((n, PA.K), dtype=np.int64)
        for i in range(n):
            out[i] = rng.choice(np.delete(np.arange(n), i), PA.K, replace=False)
        return out

    return one() if s is None else np.stack([one() for _ in range(s)])


def test_classes_and_first_word():
    tx = PA.Text(CAPS)
    li = np.zeros((5, PA.K), dtype=np.int64)
    li[0] = [2, 1, 3, 4, 2, 1, 3, 4, 2, 1]
    cl = tx.classes(li)[0, :4]
    assert [PA.CLASSES[c] for c in cl] == [
        "content word",
        "stem only",
        "function words only",
        "no word",
    ]
    assert tx.pair_class(0, 1) == "stem only"
    sf = tx.same_first(li)[0, :4]  # first content stems: dog, dog ("two" is a stop word), dog, cat
    assert sf.tolist() == [True, True, False, False]


def brute(tx, v, lex, i_list, e_list, s_lists):
    """Independent loop over pairs with Python sets."""
    n = v.shape[0]
    gain, lost = np.zeros(4), np.zeros(4)
    ladder = np.zeros(5)
    for i in range(n):
        V, C, In = set(v[i]), set(lex["counts"][i]), set(i_list[i])
        T, F, E = set(lex["tfidf_wt"][i]), set(lex["fasttext_wt"][i]), set(e_list[i])
        for j in In:
            if j in V and j not in C:
                gain[tx.classes(np.full((n, PA.K), j))[i, 0]] += 1
                if j in T:
                    ladder[0] += 1
                elif j in F:
                    ladder[1] += 1
                elif j in E:
                    ladder[2] += 1
                else:
                    f = np.mean([j in set(s[i]) for s in s_lists])
                    ladder[3] += f
                    ladder[4] += 1 - f
        for j in C:
            if j in V and j not in In:
                lost[tx.classes(np.full((n, PA.K), j))[i, 0]] += 1
    return gain, lost, ladder


def test_cell_identities_against_loop():
    rng = np.random.default_rng(0)
    words = [
        "dog",
        "cat",
        "man",
        "woman",
        "beach",
        "couch",
        "table",
        "sand",
        "red",
        "big",
        "on",
        "the",
        "a",
        "in",
        "with",
    ]
    caps = [" ".join(rng.choice(words, 6)) for _ in range(40)]
    tx = PA.Text(caps)
    n = len(caps)
    v = rand_lists(rng, n)
    lex = {r: rand_lists(rng, n) for r in PA.LEX}
    # make the LLM lists overlap the others, so every rung of the ladder is used
    i_list = np.where(rng.random((n, PA.K)) < 0.5, v, lex["counts"])
    i_list = np.array(
        [
            list(dict.fromkeys([*row, *rand_lists(rng, n)[k]]))[: PA.K]
            for k, row in enumerate(i_list)
        ]
    )
    e_list, s_lists = rand_lists(rng, n), rand_lists(rng, n, 5)
    s_lists = np.stack(
        [
            [list(dict.fromkeys([*i_list[k, :5], *row]))[: PA.K] for k, row in enumerate(s)]
            for s in s_lists
        ]
    )
    out = PA.cell(tx, v, lex, i_list, e_list, s_lists)
    gain, lost, ladder = brute(tx, v, lex, i_list, e_list, s_lists)
    assert out["gain"] == gain.tolist() and out["lost"] == lost.tolist()
    np.testing.assert_allclose([sum(x) for x in out["ladder"]], ladder, atol=1e-9)
    o = lambda x: np.mean([[j in set(v[i]) for j in x[i]] for i in range(n)])  # noqa: E731
    assert (sum(out["gain"]) - sum(out["lost"])) / (PA.K * n) == pytest.approx(
        o(i_list) - o(lex["counts"])
    )
    a, r = out["order"]["added"][1], out["order"]["removed"][1]
    assert (a - r) / (PA.K * n) == pytest.approx(o(i_list) - np.mean([o(s) for s in s_lists]))


def test_main_on_synthetic_lists(tmp_path):
    rng = np.random.default_rng(1)
    words = [
        "dog",
        "cat",
        "man",
        "woman",
        "beach",
        "couch",
        "table",
        "sand",
        "red",
        "big",
        "on",
        "the",
        "a",
        "in",
        "with",
    ]
    n = 30
    caps = [" ".join(rng.choice(words, 5)) for _ in range(n)]
    pd.DataFrame({"c1": caps}).to_parquet(tmp_path / "caps.parquet")
    lists = tmp_path / "lists"
    for d in ("vision", "lexical", "llm"):
        (lists / d).mkdir(parents=True)
    cells = {}
    for t in [*PA.NOCAP, PA.CLIP]:
        np.save(
            lists / "vision" / f"{t}.npy",
            np.stack([rand_lists(rng, n) for _ in range(7)]).astype(np.int16),
        )
        for r in PA.LEX:
            cells[f"{r}|{t}"] = {"knn10": [0, 3], "knn10_l0": [0, 3]}
    for r in PA.LEX:
        np.save(lists / "lexical" / f"{r}.npy", rand_lists(rng, n).astype(np.int16))
    for m in PA.LLMS:
        np.savez(
            lists / "llm" / f"{m.replace('/', '__')}.npz",
            I0=rand_lists(rng, n),
            I5=rand_lists(rng, n),
            S2=rand_lists(rng, n, 5),
        )
        for t in [*PA.NOCAP, PA.CLIP]:
            cells[f"{m}/intact|{t}"] = {"knn10": [5, 3], "knn10_l0": [0, 3]}
            cells[f"{m}/shuf|{t}"] = {"knn10": [2, 3], "knn10_l0": [0, 3]}
    (lists / "cells.json").write_text(json.dumps(cells))
    sys.argv = [
        "pairs.py",
        "--lists",
        str(lists),
        "--captions",
        str(tmp_path / "caps.parquet"),
        "--out",
        str(tmp_path / "out"),
    ]
    PA.main()
    res = json.loads((tmp_path / "out" / "analysis.json").read_text())
    by = res["by_class"]
    assert sum(by[c]["net"][0] for c in PA.CLASSES) == pytest.approx(by["all"]["net"][0])
    comp = res["composition"]
    assert by["all"]["net"][0] == pytest.approx(comp["I"]["o"] - comp["counts"]["o"])
    assert sum(x["share"] for x in res["ladder"].values()) == pytest.approx(1)
