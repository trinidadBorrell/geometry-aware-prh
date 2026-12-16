"""exp-047, local part: every SugarCrepe++ item with its edit, the five COCO captions, and word-class masks of COCO.

Writes <out>/texts.json.gz:
    files   [5000]      COCO-5k image files, in the order of the stored vision features
    five    [5][5000]   COCO captions 1-5
    masks   {name: [5000]}  caption 1 with word classes kept or removed, and random controls (2 draws)
    pool    [1542]      index into `files`; pool_text: the original caption that stands for each image
    items   [4757]      cat, image (pool index), P1, N, P2 (the dataset's paraphrase of P1), D (P1 without the edited words, replace sets), O (4 indices into
                        `five`), n_changed, clean (only words of the expected class change), same_words

    uv run python experiments/exp-047-objects-binding/prepare.py --out results/exp-047-objects-binding
"""

from __future__ import annotations

import argparse
import difflib
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("exp026_masks", ROOT / "experiments/exp-026-word-masking/masks.py")
MK = importlib.util.module_from_spec(_s)
_s.loader.exec_module(MK)

CATS = ["replace_obj", "replace_att", "replace_rel", "swap_att", "swap_obj"]
EXPECTED = {"replace_obj": {"NOUN", "PROPN"}, "replace_att": {"ADJ", "NUM"}, "replace_rel": {"VERB", "ADP", "ADV", "PART", "SCONJ"}}
NOUN, ATT, REL = {"NOUN"}, {"ADJ", "NUM"}, {"VERB", "ADP"}
KEEP = {"nouns": NOUN, "nouns_att": NOUN | ATT, "nouns_rel": NOUN | REL}
DROP = {"no_nouns": NOUN, "no_att": ATT, "no_rel": REL}
ARTICLES = {"a", "an", "the"}


def words_of(doc) -> list:
    return [t for t in doc if any(c.isalnum() for c in t.text)]


def edit(p, n) -> dict:
    """What separates two parsed captions, ignoring case, punctuation and articles."""
    a, b = words_of(p), words_of(n)
    low = lambda ts: ["a" if t.lower_ == "an" else t.lower_ for t in ts]  # noqa: E731
    ops = [o for o in difflib.SequenceMatcher(None, low(a), low(b), autojunk=False).get_opcodes() if o[0] != "equal"]
    x = [t for o in ops for t in a[o[1] : o[2]] if t.lower_ not in ARTICLES]
    y = [t for o in ops for t in b[o[3] : o[4]] if t.lower_ not in ARTICLES]
    drop = {t.i for t in x}
    return {"from": [t.lower_ for t in x], "to": [t.lower_ for t in y], "pos": sorted({t.pos_ for t in x + y}),
            "n_changed": max(len(x), len(y)), "same_words": sorted(low(a)) == sorted(low(b)), "identical": low(a) == low(b),
            "D": MK.norm("".join(t.text_with_ws for t in p if t.i not in drop)) if drop else None}  # fmt: skip


def masks(docs: list[list]) -> dict[str, list[str]]:
    """docs: [(text_with_ws, is_alpha, pos)] per caption, as exp-026."""
    out = {k: [MK.only_class(d, tags) for d in docs] for k, tags in KEEP.items()}
    out |= {k: [MK.remove_class(d, tags) for d in docs] for k, tags in DROP.items()}
    for s in (0, 1):
        rng = np.random.default_rng(470 + s)
        for k, tags in KEEP.items():
            out[f"rand{s}_{k}"] = [MK.keep_random(d, MK.count_class(d, tags), rng) for d in docs]
        for k, tags in DROP.items():
            out[f"rand{s}_{k}"] = [MK.remove_random(d, MK.count_class(d, tags), rng) for d in docs]
    return out


def main() -> None:
    import spacy

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    d = pd.read_parquet(ROOT / "results/exp-034-coco-replication/d2.parquet", columns=["file", "caption", *[f"caption_{i}" for i in range(2, 6)]])
    files = [Path(f).name for f in d["file"]]
    five = [[" ".join(t.split()) for t in d[c]] for c in d.columns[1:]]
    where = {f: i for i, f in enumerate(files)}
    raw = []
    for cat in CATS:
        z = json.loads((ROOT / f"data/external/sugarcrepe_pp/{cat}.json").read_text(encoding="utf-8"))
        raw += [{"cat": cat, **x} for x in (z.values() if isinstance(z, dict) else z)]
    P, N, P2 = (list(nlp.pipe([MK.norm(x[k]) for x in raw])) for k in ("caption", "negative_caption", "caption2"))
    used = sorted({where[x["filename"]] for x in raw})
    pos, pool_text, items = {f: i for i, f in enumerate(used)}, [None] * len(used), []
    for x, dp, dn, d2 in zip(raw, P, N, P2, strict=True):
        f, e = where[x["filename"]], edit(dp, dn)
        q = edit(dp, d2)
        caps = [five[j][f] for j in range(5)]
        own = max(range(5), key=lambda j: difflib.SequenceMatcher(None, caps[j].lower(), dp.text.lower()).ratio())
        if pool_text[pos[f]] is None:
            pool_text[pos[f]] = dp.text
        if x["cat"].startswith("swap"):
            e["D"], e["clean"] = None, e["same_words"]
        else:
            e["clean"] = set(e["pos"]) <= EXPECTED[x["cat"]]
        if e["D"] is not None and not any(c.isalnum() for c in e["D"]):
            e["D"] = None
        items.append({"cat": x["cat"], "id": x["id"], "image": pos[f], "P1": dp.text, "N": dn.text, "P2": d2.text, "P2_changed": q["n_changed"], "P2_identical": q["identical"], "O": [j for j in range(5) if j != own], **e})
    docs = [[(t.text_with_ws, t.is_alpha, t.pos_) for t in q] for q in nlp.pipe(five[0], batch_size=256)]
    out = {"files": files, "five": five, "masks": masks(docs), "pool": used, "pool_text": pool_text, "items": items}
    with gzip.open(a.out / "texts.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(out, fh)
    t = pd.DataFrame(items)
    print(t.groupby("cat").agg(items=("id", "size"), images=("image", "nunique"), identical=("identical", "sum"), same_words=("same_words", "sum"),
                               clean=("clean", "sum"), one_word=("n_changed", lambda v: (v == 1).sum()), no_D=("D", lambda v: v.isna().sum())))  # fmt: skip
    print({k: (round(np.mean([len(x.split()) for x in v]), 1), sum(not x.strip() for x in v)) for k, v in out["masks"].items()})


if __name__ == "__main__":
    main()
