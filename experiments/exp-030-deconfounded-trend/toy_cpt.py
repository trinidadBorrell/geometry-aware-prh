"""Conditional permutation within identical bags of words, on the exp-030 binding toy."""

import importlib.util

import numpy as np

from geoprh.deconfound import conditional_null, null, scores

spec = importlib.util.spec_from_file_location(
    "toy", "experiments/exp-030-deconfounded-trend/toy.py"
)
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)
for seed in range(2):
    rng = np.random.default_rng(seed)
    c1, c2, k1, k2, bg, caps = toy.world(2000, rng)
    x = toy.vision(c1, c2, k1, k2, bg, np.random.default_rng(1000 + seed))
    bags = np.array(["|".join(sorted(t)) for t in caps])
    _, strata = np.unique(bags, return_inverse=True)
    sizes = np.bincount(strata)
    hashw = np.random.default_rng(2000 + seed).standard_normal((len(toy.VOCAB) ** 2, 16))
    b = toy.tfidf(caps)
    print(
        f"seed {seed}: {len(sizes)} bags, {np.mean(sizes[strata] > 1):.0%} of items share their bag"
    )
    for beta in (0.0, 0.5, 1.0, 2.0):
        for gamma in (0.0, 1.0, 2.0):
            y = toy.mlp(
                toy.text_features(caps, beta, gamma, hashw), np.random.default_rng(3000 + seed)
            )
            s, nl, cn = scores(x, y), null(x, y, 20, seed), conditional_null(x, y, strata, 20, seed)
            out = [
                f"{m}: excess {s[m] - nl[m + '_null']:.3f}, beyond bag {s[m] - cn[m + '_cnull']:+.4f} (sd {cn[m + '_cnull_sd']:.4f})"
                for m in ("mknn", "cka")
            ]
            print(f"  beta {beta} gamma {gamma} | " + " | ".join(out))
    sb, cb = scores(x, b), conditional_null(x, b, strata, 20, seed)
    print(
        "  TF-IDF baseline beyond bag:",
        {m: round(sb[m] - cb[m + "_cnull"], 4) for m in ("mknn", "cka")},
    )
