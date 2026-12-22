"""exp-055 (local, CPU): content-word lemmas of every caption, and how surface forms map to lemmas.

    uv run python experiments/exp-055-overlap-frontier/lemmas.py <dataset>/<set> [part parts]
Content words: nouns, proper nouns, verbs, adjectives and adverbs (spaCy en_core_web_sm) that are not stop words.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import spacy

POS = ("NOUN", "PROPN", "VERB", "ADJ", "ADV")
OUT = Path("results/exp-055-overlap-frontier/lemmas")

if __name__ == "__main__":
    key, part, parts = sys.argv[1], *(int(x) for x in (sys.argv[2:4] or (0, 1)))
    ds, c = key.split("/")
    texts = pd.read_parquet(f"results/exp-036-regime-ladder/data/captions_{ds}_eval.parquet")[c].tolist()[part::parts]
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    nlp.max_length = max(nlp.max_length, max(map(len, texts)) + 1)
    caps, forms = [], Counter()
    for d in nlp.pipe(texts, batch_size=32):
        own = set()
        for t in d:
            if t.pos_ in POS and not t.is_stop and any(x.isalnum() for x in t.text):
                own.add(t.lemma_.lower())
                forms[t.lower_, t.lemma_.lower()] += 1
        caps.append(sorted(own))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"lem_{ds}_{c}_{part}.json").write_text(json.dumps({"caps": caps, "sf": [[a, b, n] for (a, b), n in forms.items()]}))
