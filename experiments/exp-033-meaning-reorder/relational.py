"""exp-033: find one visually relational sentence per Gemini caption ("Gemini-rel").

A sentence qualifies if it relates two different concrete nouns in one of three ways (spaCy
dependency parse, `en_core_web_sm`):

- agent_patient:    a verb with a nominal subject and a direct object, both concrete
                    ("a man holds a flag"); verbs that only describe the picture are excluded;
- attribute_object: two different concrete nouns, each with a visual adjective (colour, material,
                    size, shape), the adjectives different ("a red car beside a white van");
- spatial:          a spatial preposition whose object is concrete and whose head is a concrete
                    noun, or a verb with a concrete subject ("a lamp on a table"); multi-word
                    "in front of", "next to", "on top of" and "to the left/right of" included.
                    Left/right phrases are tagged `lr` (the ViTs' flip augmentation).

A noun is concrete if one of its three most frequent WordNet senses lies under physical_entity.n.01
("church" is first an institution, second a building) and it is not a word about the photograph
itself (META). A verb's subject is its `nsubj`, or else the closest noun before it that the parser
attached to it (`en_core_web_sm` sometimes tags "A bicycle leans" as a compound). The finder is tuned for recall; precision comes later from
the rewriter's "unsuitable" answer and the automatic checks.
"""

from __future__ import annotations

from functools import lru_cache

MIN_WORDS, MAX_WORDS = 6, 40
META = {
    "photograph", "photo", "image", "picture", "scene", "view", "shot", "frame", "foreground",
    "background", "composition", "lighting", "light", "detail", "side", "part", "top", "bottom",
    "centre", "center", "left", "right", "edge", "corner", "area", "section", "portion", "camera",
    "viewer", "angle", "perspective", "focus", "setting", "atmosphere", "color", "colour", "tone",
    "shade", "texture", "pattern", "surface", "rest", "front", "back", "middle",
}  # fmt: skip
DEPICT = {
    "show", "depict", "feature", "capture", "display", "include", "contain", "portray",
    "illustrate", "present", "highlight", "showcase", "reveal", "frame", "suggest", "appear",
    "seem", "have", "be",
}  # fmt: skip
VISUAL_ADJ = {
    # colours
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white",
    "grey", "gray", "golden", "gold", "silver", "beige", "tan", "dark", "pale", "bright",
    "turquoise", "maroon", "navy", "crimson", "cream",
    # materials
    "wooden", "metal", "metallic", "stone", "brick", "glass", "concrete", "marble", "plastic",
    "leather", "steel", "iron", "bronze", "granite", "paper", "woolen", "wool", "cotton",
    "ceramic", "copper", "brass", "straw", "rusty", "velvet", "silk",
    # size and shape
    "large", "small", "tall", "short", "big", "tiny", "huge", "round", "square", "rectangular",
    "circular", "long", "narrow", "wide", "thin", "thick", "flat", "curved", "massive",
    "striped", "spotted",
}  # fmt: skip
SPATIAL_PREP = {
    "on", "under", "above", "below", "beneath", "behind", "beside", "atop", "inside", "over",
    "against", "between", "underneath", "onto", "across", "along", "around", "among",
}  # fmt: skip
# multi-word prepositions: (word that heads the "of"/"to", its own head) -> name
MULTI = {("front", "in"): "in front of", ("next", None): "next to", ("top", "on"): "on top of"}
LR = {"left", "right"}


@lru_cache(maxsize=None)
def concrete(lemma: str) -> bool:
    from nltk.corpus import wordnet as wn

    if lemma in META:
        return False
    syns = wn.synsets(lemma, pos=wn.NOUN)
    if not syns:
        return False
    return any(
        h.name() == "physical_entity.n.01" for syn in syns[:3] for p in syn.hypernym_paths() for h in p
    )


def _noun(tok) -> bool:
    return tok.pos_ in ("NOUN", "PROPN") and concrete(tok.lemma_.lower())


def _subject(verb):
    subj = next((c for c in verb.children if c.dep_ == "nsubj"), None)
    if subj is None:
        before = [c for c in verb.lefts if c.pos_ in ("NOUN", "PROPN")]
        subj = before[-1] if before else None
    return subj


def agent_patient(sent) -> list[str]:
    out = []
    for v in sent:
        if v.pos_ != "VERB" or v.lemma_.lower() in DEPICT:
            continue
        subj = _subject(v)
        obj = next((c for c in v.children if c.dep_ == "dobj"), None)
        if subj is not None and obj is not None and _noun(subj) and _noun(obj):
            if subj.lemma_.lower() != obj.lemma_.lower():
                out.append(f"{subj.text} {v.text} {obj.text}")
    return out


def attribute_object(sent) -> list[str]:
    pairs = {}
    for n in sent:
        if not _noun(n):
            continue
        adjs = [c.lemma_.lower() for c in n.children if c.dep_ == "amod"]
        adjs = [a for a in adjs if a in VISUAL_ADJ]
        if adjs:
            pairs.setdefault(n.lemma_.lower(), set()).update(adjs)
    found = []
    items = sorted(pairs.items())
    for i, (n1, a1) in enumerate(items):
        for n2, a2 in items[i + 1 :]:
            if a1 != a2:
                found.append(f"{'/'.join(sorted(a1))} {n1} | {'/'.join(sorted(a2))} {n2}")
    return found


def _prep_name(prep) -> tuple[str | None, bool]:
    """(name of the spatial relation, left/right) for a preposition token, or (None, False)."""
    word = prep.lower_
    if word in SPATIAL_PREP:
        return word, False
    head = prep.head
    if word in ("of", "to"):
        if head.lower_ in LR:
            return f"to the {head.lower_} of", True
        for (w, h), name in MULTI.items():
            if head.lower_ == w and (h is None or head.head.lower_ == h):
                return name, False
    return None, False


def _anchor(prep):
    """The thing the prepositional phrase is attached to (a noun, or a verb's subject)."""
    head = prep.head
    # climb out of "in front of" / "next to" / "to the left of" to the real attachment
    while head.lower_ in {"front", "next", "top", "left", "right", "in", "on", "to"} and head.dep_ in (
        "pobj",
        "prep",
        "advmod",
        "npadvmod",
    ):
        head = head.head
    if head.pos_ == "VERB" or head.pos_ == "AUX":
        return _subject(head)
    return head


def spatial(sent) -> list[tuple[str, bool]]:
    out = []
    for p in sent:
        if p.dep_ != "prep":
            continue
        name, lr = _prep_name(p)
        if name is None:
            continue
        obj = next((c for c in p.children if c.dep_ == "pobj"), None)
        anchor = _anchor(p)
        if obj is None or anchor is None or not (_noun(obj) and _noun(anchor)):
            continue
        if anchor.lemma_.lower() != obj.lemma_.lower():
            out.append((f"{anchor.text} {name} {obj.text}", lr))
    return out


def relations(sent) -> dict:
    """{pattern: [matches]} for one spaCy sentence span; spatial split into spatial / spatial_lr."""
    sp = spatial(sent)
    return {
        "agent_patient": agent_patient(sent),
        "attribute_object": attribute_object(sent),
        "spatial": [m for m, lr in sp if not lr],
        "spatial_lr": [m for m, lr in sp if lr],
    }


def n_words(sent) -> int:
    return sum(1 for t in sent if t.is_alpha)


def first_relational(doc) -> dict | None:
    """The first sentence of a caption with at least one relation, or None."""
    for i, s in enumerate(doc.sents):
        if not MIN_WORDS <= n_words(s) <= MAX_WORDS:
            continue
        rel = relations(s)
        if any(rel.values()):
            return {
                "sentence": " ".join(s.text.split()),
                "sentence_index": i,
                "types": [k for k, v in rel.items() if v],
                "matches": {k: v for k, v in rel.items() if v},
            }
    return None
