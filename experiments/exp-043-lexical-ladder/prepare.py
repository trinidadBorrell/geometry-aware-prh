"""exp-043, CPU part: masked captions, word-class captions and WikiText document frequencies.

Writes <out>/texts.json.gz {name: [caption]} and <out>/wikitext103_df.json. Names:
    <ds>/<set>/intact                          the captions as scored in E1
    <ds>/<set>/{nofunc,nouns,nonouns,ctrl_*}   masks of exp-026 (same code and seed)
    <ds>/<set>/only_<class>                    the alphabetic words of one class (exp-024 classes)
    <ds>/<set>/control_<class>_<seed>          as many random words of the same caption (exp-026's rule; exp-024
                                               matched word types by caption frequency instead)
WIT masks are compared with exp-026's stored samples and statistics (mask_check.json).

    uv run python experiments/exp-043-lexical-ladder/prepare.py --out results/exp-043-lexical-ladder/prep
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent.parent
ROOT = EXP.parent
SETS = {"wit": {"orig": "orig", "gfull": "gemini"}, "coco": {"c1": None}, "docci": {"dfull": None}}
SEEDS = range(5)
POS = {"noun": {"NOUN"}, "proper": {"PROPN"}, "adj": {"ADJ"}, "verb": {"VERB"}, "adv": {"ADV"}, "number": {"NUM"},
       "function": {"DET", "ADP", "PRON", "AUX", "CCONJ", "SCONJ", "PART"}}  # exp-024


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def tag(texts: list[str], processes: int) -> list[list]:
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    nlp.max_length = max(nlp.max_length, max(map(len, texts)) + 1)
    return [[(t.text_with_ws, t.is_alpha, t.pos_) for t in d] for d in nlp.pipe(texts, batch_size=64, n_process=processes)]


def class_texts(docs: list[list]) -> dict[str, list[str]]:
    """Words of one class, and as many random words of the same caption, in order (5 seeds)."""
    words = [[(t.strip(), pos) for t, alpha, pos in d if alpha] for d in docs]
    out = {}
    for cls, tags in POS.items():
        out[f"only_{cls}"] = [" ".join(w for w, p in d if p in tags) for d in words]
        n = [sum(p in tags for _, p in d) for d in words]
        for s in SEEDS:
            rng = np.random.default_rng(1000 + s)  # exp-026's own control uses seed 0
            out[f"control_{cls}_{s}"] = [
                " ".join(d[i][0] for i in np.sort(rng.choice(len(d), size=k, replace=False))) if k else ""
                for d, k in zip(words, n, strict=True)
            ]
    return out


def check_masks(name: str, masks: dict[str, list[str]], exp026: Path) -> dict:
    """Difference from exp-026 per mask. Exact on Linux; on Windows spaCy tags ~2 words in 100k
    differently, which also shifts the random draws of later captions."""
    samples = json.loads((exp026 / "mask_samples.json").read_text(encoding="utf-8"))[name]
    stats = json.loads((exp026 / "mask_stats.json").read_text())[name]
    out = {}
    for k, v in masks.items():
        words = sum(len(x.split()) for x in v) - round(stats[k]["words_mean"] * len(v))
        empty = sum(1 for x in v if not x.strip()) - stats[k]["empty"]
        out[k] = {"words": words, "empty": empty, "samples_equal": [x[:300] for x in v[:4]] == samples[k]}
        assert abs(words) < 1e-3 * stats[k]["words_mean"] * len(v) and abs(empty) < 5, f"{name}/{k}: {out[k]}"
    exact = all(d == {"words": 0, "empty": 0, "samples_equal": True} for d in out.values())
    print(f"{name}: masks {'equal' if exact else 'DIFFER SLIGHTLY from'} exp-026: {out}", flush=True)
    return {"exact": exact, **out}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "results/exp-036-regime-ladder/data")
    p.add_argument("--exp026", type=Path, default=ROOT / "results/exp-026-word-masking")
    p.add_argument("--processes", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    MK = module("exp026_masks", EXP / "exp-026-word-masking" / "masks.py")
    texts, checks = {}, {}
    for ds, sets in SETS.items():
        caps = pd.read_parquet(a.data / f"captions_{ds}_eval.parquet")
        for cset, old in sets.items():
            t0 = time.time()
            raw = caps[cset].tolist()
            docs = tag(raw, a.processes)
            masks = MK.build(docs, raw)
            if old:
                checks[old] = check_masks(old, masks, a.exp026)
            for k, v in {**masks, **class_texts(docs)}.items():
                texts[f"{ds}/{cset}/{k}"] = v
            print(f"{ds}/{cset}: {time.time() - t0:.0f}s", flush=True)
    (a.out / "mask_check.json").write_text(json.dumps(checks, indent=1))
    with gzip.open(a.out / "texts.json.gz", "wt", encoding="utf-8", compresslevel=5) as fh:
        json.dump(texts, fh)
    sys.path.insert(0, str(EXP / "exp-036-regime-ladder"))
    import run_fixed as RF

    vocab = RF.vocabulary(*[v for v in texts.values() if any(x.strip() for x in v)])
    idf = RF.wikitext_idf(vocab, a.out / "wikitext103_df.json")
    print(f"{len(texts)} caption sets, {len(idf)} words", flush=True)


if __name__ == "__main__":
    main()
