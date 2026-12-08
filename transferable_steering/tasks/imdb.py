"""
IMDb rating task (Stanford aclImdb v1, https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz).

Concepts are the star ratings present in the labelled data: 1, 2, 3, 4 (neg/) and 7, 8, 9, 10 (pos/); 5 and 6 were
excluded by the dataset authors. The rating is read from the file name `<id>_<rating>.txt`. Each rating is its own
concept, so it gets its own centroid; the ground-truth graph is the chain 1-2-3-4-7-8-9-10.

The linear baseline is a single difference-of-means direction, mean(pos reviews) - mean(neg reviews)
(linear_groups), not a per-rating centroid difference.

Answers are scored by the first token of the rating as a WORD (" one" ... " ten"). Digits would collide: Llama-3 /
cl100k tokenise " 1" and " 10" as " " + digits, and Qwen splits "10" into "1", "0".
"""

import os
import re
from pathlib import Path

import numpy as np

RATINGS = [1, 2, 3, 4, 7, 8, 9, 10]
RATING_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
PROMPT_TEMPLATE = ("Review: {}\n"
                   "Q: On a scale from one to ten, what rating did the reviewer give this movie?\n"
                   "A:")

# rho-CCA's experiments/fetch_datasets.py stores the archive here.
DEFAULT_DIRS = [Path.home() / ".cache" / "rho-cca" / "datasets" / "imdb"]

# Task settings. Edit here (run_steering.py has no IMDb options), or pass overrides to get_task(**kwargs).
CONFIG = dict(
    data_dir=None,       # aclImdb directory or its parent. None: $IMDB_DIR, then DEFAULT_DIRS
    n_per_rating=32,     # reviews sampled per rating; balanced, since the driver needs equal prompts per concept
    max_words=200,       # truncate each review to this many words (keeps the prefix cache small)
    split="train",       # "train" or "test"
    seed=0,              # review sampling seed
)


def resolve_imdb_dir(data_dir=None):
    """Return the aclImdb directory. Accepts aclImdb itself or its parent; falls back to $IMDB_DIR, then the cache."""
    candidates = [Path(data_dir)] if data_dir else []
    if os.environ.get("IMDB_DIR"):
        candidates.append(Path(os.environ["IMDB_DIR"]))
    if not data_dir:
        candidates += DEFAULT_DIRS
    for c in candidates:
        for p in (c, c / "aclImdb"):
            if (p / "train" / "pos").is_dir():
                return p
    raise FileNotFoundError(
        f"aclImdb not found in {[str(c) for c in candidates]}. Download and extract "
        "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz and set CONFIG['data_dir'] or IMDB_DIR "
        "(rho-CCA: python experiments/fetch_datasets.py --only imdb --download).")


def clean_review(text, max_words=None):
    text = re.sub(r"<br\s*/?>", " ", text)
    words = text.split()
    if max_words is not None and len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


def load_reviews(root, split="train"):
    """[(rating, text_path)] for every labelled review in `split`, sorted by path for determinism."""
    out = []
    for polarity in ("neg", "pos"):
        for p in sorted((Path(root) / split / polarity).glob("*.txt")):
            out.append((int(p.stem.rsplit("_", 1)[1]), p))
    return out


def get_imdb_dataset(data_dir=None, n_per_rating=32, max_words=200, split="train", seed=0):
    """
    Balanced sample: n_per_rating reviews for each rating in RATINGS (the driver needs equal prompts per concept).
    Returns texts, answers (index into RATINGS) and the sampled ratings.
    """
    root = resolve_imdb_dir(data_dir)
    reviews = load_reviews(root, split)
    rng = np.random.default_rng(seed)
    texts, answers = [], []
    for ci, r in enumerate(RATINGS):
        paths = [p for rr, p in reviews if rr == r]
        if len(paths) < n_per_rating:
            raise ValueError(f"only {len(paths)} {split} reviews with rating {r}; lower CONFIG['n_per_rating']")
        for i in sorted(rng.choice(len(paths), size=n_per_rating, replace=False)):
            body = clean_review(paths[i].read_text(encoding="utf-8"), max_words)
            texts.append(PROMPT_TEMPLATE.format(body))
            answers.append(ci)
    return texts, answers


def get_task(**overrides):
    """Build the task from CONFIG; keyword overrides replace individual CONFIG entries."""
    from tasks import Task, abs_distance

    unknown = set(overrides) - set(CONFIG)
    if unknown:
        raise TypeError(f"unknown imdb config keys {sorted(unknown)}; known: {sorted(CONFIG)}")
    cfg = {**CONFIG, **overrides}
    texts, answers = get_imdb_dataset(**cfg)
    n = len(RATINGS)
    chain = np.zeros((n, n), dtype=np.uint8)
    for i in range(n - 1):
        chain[i, i + 1] = chain[i + 1, i] = 1
    ang = np.linspace(np.pi, 0, n)   # rating 1 on the left, 10 on the right, along an upper arc
    return Task(
        name="imdb",
        labels=[str(r) for r in RATINGS],
        short_labels=[str(r) for r in RATINGS],
        answer_strings=[" " + RATING_WORDS[r] for r in RATINGS],
        texts=texts,
        answers=answers,
        graph=chain,
        graph_name="chain",
        layout=np.stack([np.cos(ang), np.sin(ang)], 1),
        positions=np.array(RATINGS, dtype=np.float64),   # star values: 4 -> 7 is 3 stars, not one step
        distance=abs_distance,
        periodic=False,
        k=2,
        linear_groups=([i for i, r in enumerate(RATINGS) if r <= 4], [i for i, r in enumerate(RATINGS) if r >= 7]),
    )
