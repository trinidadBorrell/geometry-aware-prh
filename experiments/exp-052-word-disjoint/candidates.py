"""exp-052 (local, CPU): how many captions are left as neighbours under each exclusion rule.
    uv run python experiments/exp-052-word-disjoint/candidates.py [set ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

T = Path("results/exp-052-word-disjoint/tags")


def tags(key):
    fs = sorted(T.glob(f"{key.replace('/', '_')}_*of*.json"), key=lambda f: int(f.stem.split("_")[-1].split("of")[0]))
    parts = [json.loads(f.read_text(encoding="utf-8")) for f in fs]
    out = [None] * sum(map(len, parts))
    for i, p in enumerate(parts):
        out[i :: len(parts)] = p
    return out


def left(sets):
    b = CountVectorizer(analyzer=lambda s: s, binary=True, dtype=np.float32).fit_transform(sets)
    m = (b @ b.T).toarray() == 0
    np.fill_diagonal(m, False)
    return m.sum(1)


if __name__ == "__main__":
    for key in sys.argv[1:] or ["coco/c1", "wit/orig", "docci/dfull"]:
        t = tags(key)
        n = len(t)
        common = [set(x["NOUN"]) for x in t]
        both = [set(x["NOUN"]) | set(x["PROPN"]) for x in t]
        df = Counter(w for s in common for w in s)
        print(f"\n{key} n={n}; common nouns per caption: median {np.median([len(s) for s in common]):.0f}; most shared:", " ".join(f"{w}:{c / n:.2f}" for w, c in df.most_common(45)))
        rules = {"common nouns": common, "common+proper nouns": both}
        for q in (.2, .1, .05, .02, .01):
            rules[f"common nouns in <{q:.0%} of captions"] = [{w for w in s if df[w] < q * n} for s in common]
        for name, s in rules.items():
            c = left(s)
            print(f"  {name:38s} pairs {c.mean() / (n - 1):.4f} | left: min {c.min()} 5% {np.percentile(c, 5):.0f} median {np.median(c):.0f} | under 100: {(c < 100).mean():.1%}, under 10: {(c < 10).mean():.1%}, no noun: {np.mean([not x for x in s]):.1%}")
