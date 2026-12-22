"""exp-052 (local, CPU): lemmas of the nouns of every caption (spaCy en_core_web_sm; common and proper nouns apart).

    uv run python experiments/exp-052-word-disjoint/tag.py <dataset>/<set> [part parts]
"""

import json
import sys
from pathlib import Path

import pandas as pd
import spacy

key, part, parts = sys.argv[1], *(int(x) for x in (sys.argv[2:4] or (0, 1)))
ds, c = key.split("/")
texts = pd.read_parquet(f"results/exp-036-regime-ladder/data/captions_{ds}_eval.parquet")[c].tolist()[part::parts]
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
nlp.max_length = max(nlp.max_length, max(map(len, texts)) + 1)
out = []
for d in nlp.pipe(texts, batch_size=16):
    out.append({p: sorted({t.lemma_.lower() for t in d if t.pos_ == p and any(x.isalnum() for x in t.text)}) for p in ("NOUN", "PROPN")})
Path("results/exp-052-word-disjoint/tags").mkdir(parents=True, exist_ok=True)
Path(f"results/exp-052-word-disjoint/tags/{ds}_{c}_{part}of{parts}.json").write_text(json.dumps(out), encoding="utf-8")
