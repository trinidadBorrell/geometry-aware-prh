"""
IMDb rating task (Stanford aclImdb v1, https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz).

Concepts are the star ratings present in the labelled data: 1, 2, 3, 4 (neg/) and 7, 8, 9, 10 (pos/); 5 and 6 were
excluded by the dataset authors. The rating is read from the file name `<id>_<rating>.txt`. Each rating is its own
concept, so it gets its own centroid; the ground-truth graph is the chain 1-2-3-4-7-8-9-10.

The linear baseline is a single difference-of-means direction, mean(pos reviews) - mean(neg reviews)
(linear_groups), not a per-rating centroid difference.

Answers are scored by the first token of the rating as a WORD (" one" ... " ten"). Digits would collide: Llama-3 /
cl100k tokenise " 1" and " 10" as " " + digits, and Qwen splits "10" into "1", "0".

Zero-shot, base models put almost no mass on the rating words (they start a digit answer with a bare " " or a sentence
with " The"): ~2-9% concept-token mass vs ~40-70% on months. CONFIG["n_shots"] prepends that many worked examples
answered in words, so the answer format is unambiguous. The examples are short reviews from the OTHER split (held out
from the steering prompts) and the same prefix is shared by every prompt, so prompts differ only in the review.
"""

import os
import re
from pathlib import Path

import numpy as np

RATINGS = [1, 2, 3, 4, 7, 8, 9, 10]
RATING_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
QUESTION = "Q: On a scale from one to ten, what rating did the reviewer give this movie?"
PROMPT_TEMPLATE = "Review: {}\n" + QUESTION + "\nA:"
# Ratings used for the few-shot examples, in this order: alternates sides of the scale and avoids a run of one answer.
SHOT_RATING_ORDER = [8, 2, 10, 3, 7, 1, 9, 4]

# rho-CCA's experiments/fetch_datasets.py stores the archive here.
DEFAULT_DIRS = [Path.home() / ".cache" / "rho-cca" / "datasets" / "imdb"]

# Task settings. Edit here (run_steering.py has no IMDb options), or pass overrides to get_task(**kwargs).
CONFIG = dict(
    data_dir=None,       # aclImdb directory or its parent. None: $IMDB_DIR, then DEFAULT_DIRS
    n_per_rating=32,     # reviews sampled per rating; balanced, since the driver needs equal prompts per concept
    max_words=200,       # truncate each review to this many words (keeps the prefix cache small)
    split="train",       # "train" or "test"
    seed=0,              # review sampling seed
    n_shots=2,           # worked examples (answered in words) prepended to every prompt; 0 = the zero-shot prompt
    shot_max_words=60,   # prefer examples at most this long (truncated if none are)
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


def few_shot_prefix(root, n_shots, split="train", max_words=60, seed=0):
    """
    n_shots worked examples, one per rating in SHOT_RATING_ORDER (cycled), each answered with the rating word.
    Drawn from the split NOT used for the steering prompts, so no prompt review appears as an example. Short reviews
    (<= max_words words) are preferred so the prefix stays small; if a rating has none, a review is truncated.
    """
    if n_shots <= 0:
        return ""
    other = "test" if split == "train" else "train"
    reviews = load_reviews(root, other)
    rng = np.random.default_rng(seed + 1)
    by_rating = {}
    shots = []
    for k in range(n_shots):
        r = SHOT_RATING_ORDER[k % len(SHOT_RATING_ORDER)]
        if r not in by_rating:
            by_rating[r] = [clean_review(p.read_text(encoding="utf-8")) for rr, p in reviews if rr == r]
        texts = by_rating[r]
        if not texts:
            raise FileNotFoundError(f"no {other} reviews with rating {r} under {root}/{other} for the few-shot "
                                    "examples; extract the full aclImdb archive or set CONFIG['n_shots'] = 0")
        short = [t for t in texts if len(t.split()) <= max_words]
        body = short[rng.integers(len(short))] if short else clean_review(texts[rng.integers(len(texts))], max_words)
        shots.append(PROMPT_TEMPLATE.format(body) + " " + RATING_WORDS[r] + "\n\n")
    return "".join(shots)


def get_imdb_dataset(data_dir=None, n_per_rating=32, max_words=200, split="train", seed=0, n_shots=0,
                     shot_max_words=60):
    """
    Balanced sample: n_per_rating reviews for each rating in RATINGS (the driver needs equal prompts per concept).
    Each prompt is the few-shot prefix (n_shots examples, shared by all prompts) followed by the review and question.
    Returns texts and answers (index into RATINGS).
    """
    root = resolve_imdb_dir(data_dir)
    reviews = load_reviews(root, split)
    prefix = few_shot_prefix(root, n_shots, split, shot_max_words, seed)
    rng = np.random.default_rng(seed)
    texts, answers = [], []
    for ci, r in enumerate(RATINGS):
        paths = [p for rr, p in reviews if rr == r]
        if len(paths) < n_per_rating:
            raise ValueError(f"only {len(paths)} {split} reviews with rating {r}; lower CONFIG['n_per_rating']")
        for i in sorted(rng.choice(len(paths), size=n_per_rating, replace=False)):
            body = clean_review(paths[i].read_text(encoding="utf-8"), max_words)
            texts.append(prefix + PROMPT_TEMPLATE.format(body))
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
