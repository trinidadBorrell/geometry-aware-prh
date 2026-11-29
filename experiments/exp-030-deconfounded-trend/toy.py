"""exp-030 toy: does deconfounding on a model's own shuffled-input representation isolate
order-dependent, image-relevant structure?

Binding world. Each scene has two objects (category, colour) and a background the caption never
mentions. The "vision" network sees which colour belongs to which object. A caption names both
objects in order ("a red dog and a blue ball"), so its bag of words loses the binding.

The "text model" reads a caption as three feature groups, then applies a fixed random 2-layer net:
- the bag of words;
- beta x counts of adjacent (colour, category) bigrams. With intact order these are the true
  bindings; with shuffled tokens they are random pairs. This is order-dependent and image-relevant;
- gamma x counts of all other adjacent token pairs (colour -> category excluded), hashed to random
  features. This is order-dependent but carries no binding, a stand-in for syntax.

Readouts, excess over the permutation null (mutual 10-NN and linear CKA):
- the intact model I, the same model on shuffled tokens S, and the TF-IDF lexical baseline B;
- I deconfounded on S, which should track beta and be about 0 at beta = 0, whatever gamma;
- I deconfounded on B (linear), which may stay above 0 at beta = 0, because a nonlinear function
  of the bag of words is not removed by a linear baseline. That is why S is the right baseline.

    uv run python experiments/exp-030-deconfounded-trend/toy.py --out results/exp-030-deconfounded-trend
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from geoprh.deconfound import deconfounded, null, scores

N_CAT, N_COL, N_BG = 8, 6, 6
CATS = [f"cat{i}" for i in range(N_CAT)]
COLS = [f"col{i}" for i in range(N_COL)]
VOCAB = CATS + COLS + ["a", "and"]
WID = {w: i for i, w in enumerate(VOCAB)}


def mlp(x: np.ndarray, rng: np.random.Generator, width: int = 256, out: int = 128) -> np.ndarray:
    w1 = rng.standard_normal((x.shape[1], width)) / np.sqrt(x.shape[1])
    w2 = rng.standard_normal((width, out)) / np.sqrt(width)
    return np.tanh(x @ w1) @ w2


def world(n: int, rng: np.random.Generator):
    c1 = rng.integers(N_CAT, size=n)
    c2 = (c1 + 1 + rng.integers(N_CAT - 1, size=n)) % N_CAT  # a different category
    k1, k2 = rng.integers(N_COL, size=n), rng.integers(N_COL, size=n)
    bg = rng.integers(N_BG, size=n)
    caps = [
        ["a", COLS[a], CATS[b], "and", "a", COLS[c], CATS[d]]
        for a, b, c, d in zip(k1, c1, k2, c2, strict=True)
    ]
    return c1, c2, k1, k2, bg, caps


def vision(c1, c2, k1, k2, bg, rng, w_bg: float = 1.0, private: float = 0.5) -> np.ndarray:
    n = len(c1)
    v = np.zeros((n, N_CAT * N_COL + N_BG))
    v[np.arange(n), c1 * N_COL + k1] += 1
    v[np.arange(n), c2 * N_COL + k2] += 1
    v[np.arange(n), N_CAT * N_COL + bg] += w_bg
    z = mlp(v, rng)
    return z + private * z.std() * rng.standard_normal(z.shape)


def text_features(
    caps: list[list[str]], beta: float, gamma: float, hashw: np.ndarray
) -> np.ndarray:
    n = len(caps)
    bow = np.zeros((n, len(VOCAB)))
    bind = np.zeros((n, N_CAT * N_COL))
    pairs = np.zeros((n, hashw.shape[1]))
    for i, toks in enumerate(caps):
        for t in toks:
            bow[i, WID[t]] += 1
        for a, b in pairwise(toks):
            if a in COLS and b in CATS:  # binding: order-dependent and image-relevant
                bind[i, CATS.index(b) * N_COL + COLS.index(a)] += 1
            else:  # every other adjacent pair: order-dependent, no binding ("syntax")
                pairs[i] += hashw[WID[a] * len(VOCAB) + WID[b]]
    return np.hstack([bow, beta * bind, gamma * pairs])


def tfidf(caps: list[list[str]]) -> np.ndarray:
    n = len(caps)
    c = np.zeros((n, len(VOCAB)))
    for i, toks in enumerate(caps):
        for t in toks:
            c[i, WID[t]] += 1
    w = np.log((1 + n) / (1 + (c > 0).sum(0))) + 1
    z = (c / c.sum(1, keepdims=True)) * w
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def excess(x: np.ndarray, y: np.ndarray, perms: int, seed: int) -> dict:
    s, nl = scores(x, y), null(x, y, permutations=perms, seed=seed)
    return {m: s[m] - nl[f"{m}_null"] for m in ("mknn", "cka")} | {
        f"{m}_sd": nl[f"{m}_null_sd"] for m in ("mknn", "cka")
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--perms", type=int, default=30)
    p.add_argument("--shuffles", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        c1, c2, k1, k2, bg, caps = world(a.n, rng)
        x = vision(c1, c2, k1, k2, bg, np.random.default_rng(1000 + seed))
        shufs = [[list(rng.permutation(t)) for t in caps] for _ in range(a.shuffles)]
        b = tfidf(caps)
        hashw = np.random.default_rng(2000 + seed).standard_normal((len(VOCAB) ** 2, 16))
        perm = np.random.default_rng(4000 + seed).permutation(a.n)
        for beta in (0.0, 0.5, 1.0, 2.0):
            for gamma in (0.0, 1.0, 2.0):
                # the same fixed "LM" (weights from one seed) for every input
                yi = mlp(
                    text_features(caps, beta, gamma, hashw), np.random.default_rng(3000 + seed)
                )
                ys = [
                    mlp(text_features(s, beta, gamma, hashw), np.random.default_rng(3000 + seed))
                    for s in shufs
                ]
                ybar = np.mean(ys, axis=0)  # the LM's order-free part: a function of the bag only
                diff = yi - ybar  # the effect of order, no regression
                share = float((diff**2).sum() / ((yi - yi.mean(0)) ** 2).sum())
                r = {"seed": seed, "beta": beta, "gamma": gamma, "order_share": share}
                r["I"] = excess(x, yi, a.perms, seed)
                r["S, one shuffle"] = excess(x, ys[0], a.perms, seed)
                r["S, shuffle mean"] = excess(x, ybar, a.perms, seed)
                r["B"] = excess(x, b, a.perms, seed)
                r["I - shuffle mean"] = (
                    excess(x, diff, a.perms, seed) if share > 1e-6 else {"mknn": 0.0, "cka": 0.0}
                )
                r["I - shuffle mean, pairing broken"] = (
                    excess(x[perm], diff, a.perms, seed)
                    if share > 1e-6
                    else {"mknn": 0.0, "cka": 0.0}
                )
                for name, base in (
                    ("I|S one shuffle (ridge)", ys[0]),
                    ("I|[shuffle mean, B] (ridge)", np.hstack([ybar, b])),
                    ("I|B (ridge)", b),
                ):
                    d = deconfounded(x, yi, base, permutations=a.perms, seed=seed)
                    r[name] = (
                        {m: d[m] - d[f"{m}_null"] for m in ("mknn", "cka")}
                        | {f"{m}_sd": d[f"{m}_null_sd"] for m in ("mknn", "cka")}
                        | {"residual_share": d["residual_share"], "degenerate": d["degenerate"]}
                    )
                rows.append(r)
                print(
                    json.dumps(
                        {
                            k: (round(v["mknn"], 3), round(v["cka"], 3))
                            if isinstance(v, dict)
                            else v
                            for k, v in r.items()
                        }
                    ),
                    flush=True,
                )
    (a.out / "toy.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
