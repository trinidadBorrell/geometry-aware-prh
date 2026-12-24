"""exp-058 (local, CPU): content-word lemmas of two people's captions of the same COCO images, as exp-055 defines them.

    uv run python experiments/exp-058-unimodal-disjoint/prep.py
Writes results/exp-058-unimodal-disjoint/coco_two.json: the second captions, and per image the lemmas of both captions.
"""

import json
import sys
from pathlib import Path

import spacy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-055-overlap-frontier"))
from lemmas import POS  # noqa: E402

OUT = Path("results/exp-058-unimodal-disjoint")


def lemmas(texts: list[str]) -> list[set]:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    keep = lambda t: t.pos_ in POS and not t.is_stop and any(x.isalnum() for x in t.text)  # noqa: E731
    return [{t.lemma_.lower() for t in d if keep(t)} for d in nlp.pipe(texts, batch_size=64)]


if __name__ == "__main__":
    five = json.loads(Path("results/exp-046-unimodal/coco_five.json").read_text(encoding="utf-8"))
    both = [sorted(a | b) for a, b in zip(lemmas(five[0]), lemmas(five[1]), strict=True)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coco_two.json").write_text(json.dumps({"first": five[0], "second": five[1], "lemmas": both}), encoding="utf-8")
    print(len(both), "images,", sum(map(len, both)) / len(both), "lemmas per pair of captions")
