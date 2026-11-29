"""Word-level shuffles of captions (exp-031, exp-032 Part B, exp-033).

Words are whitespace-separated tokens. Punctuation moves with its word, multi-token words stay
whole, and the multiset of words is unchanged. The rng is keyed by (seed, row), so a caption's
shuffle does not depend on which other captions are in the set.
"""

from __future__ import annotations

import numpy as np


def shuffle_words(text: str, rng: np.random.Generator) -> str:
    """Permute the whitespace-separated words of a caption (identical to exp-031's)."""
    words = text.split()
    if len(words) < 2:
        return " ".join(words)
    return " ".join(words[i] for i in rng.permutation(len(words)))


def shuffle_texts(texts: list[str], seed: int, rows: list[int] | None = None) -> list[str]:
    """Shuffle each text with rng (seed, row); `rows` are the dataset rows (default: positions)."""
    rows = list(range(len(texts))) if rows is None else rows
    return [shuffle_words(t, np.random.default_rng([seed, r])) for t, r in zip(texts, rows, strict=True)]
