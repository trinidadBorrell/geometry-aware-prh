"""exp-035 (E3): build P3, a same-word, meaning-preserving rearrangement of SugarCrepe++'s P1,
and run the text-only gates G1 and G2 of experiments/protocol-acl2027.md §6.

Rules (protocol §6), on spaCy noun chunks:
  (a) coordination: two noun chunks joined by "and" (or ", and" / "," in a list) where the second
      is a `conj` of the first: swap the two chunks.
  (b) symmetric relation: chunk1 + {next to, beside, near} + chunk2, the relation attached to
      chunk1's noun (a nominal modifier, so no verb has to agree): swap the two chunks.
The first rule that applies is used, scanning left to right. Capitalisation follows position;
"a"/"an" are re-chosen for the new following word; the word multiset is then checked (G2).

Usage:
  uv run python experiments/exp-035-binding-control/p3.py \
      --items results/exp-033-meaning-reorder/items.json --out results/exp-035-binding-control
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import spacy

SYMMETRIC = {("next", "to"), ("beside",), ("near",)}
VOWEL = re.compile(r"^[aeiou]", re.I)


def words(s: str) -> Counter:
    """Lowercased word multiset, punctuation stripped, a/an merged (the article form may change)."""
    toks = re.findall(r"[a-z0-9']+", s.lower())
    return Counter("a" if t == "an" else t for t in toks)


def _fix_articles(toks: list[str]) -> list[str]:
    out = list(toks)
    for i in range(len(out) - 1):
        if out[i].lower() in ("a", "an"):
            want = "an" if VOWEL.match(out[i + 1]) else "a"
            out[i] = want if out[i].islower() else want.capitalize()
    return out


def _swap(doc, s1: tuple[int, int], s2: tuple[int, int]) -> str:
    """Text with token spans s1 < s2 (start, end exclusive) exchanged, whitespace preserved."""
    t = doc.text
    a0, a1 = doc[s1[0]].idx, doc[s1[1] - 1].idx + len(doc[s1[1] - 1])
    b0, b1 = doc[s2[0]].idx, doc[s2[1] - 1].idx + len(doc[s2[1] - 1])
    s = t[:a0] + t[b0:b1] + t[a1:b0] + t[a0:a1] + t[b1:]
    s = " ".join(_fix_articles(s.split(" ")))
    if a0 == 0:  # capitalisation follows position
        first = doc[s1[0]].text
        if first[:1].isupper() and not doc[s1[0]].pos_ == "PROPN":
            s = s.replace(" " + first + " ", " " + first.lower() + " ", 1) if (" " + first + " ") in s else s
        s = (s[:1].upper() if t[:1].isupper() else s[:1].lower()) + s[1:]
    return s


def _np_span(tok, stop_deps=("cc", "conj", "punct", "appos")) -> tuple[int, int]:
    """Token span of the noun phrase headed by tok, with its modifiers (PPs such as "of wine"),
    up to its first coordinating child."""
    end = tok.right_edge.i + 1
    for ch in tok.rights:
        if ch.dep_ in stop_deps:
            end = min(end, ch.left_edge.i)
    return tok.left_edge.i, end


NOMINAL = ("NOUN", "PROPN")


def build_p3(doc) -> tuple[str, str] | None:
    for t in doc:
        # (a) coordination: t is a conj of noun h, joined by "and" (or a list comma)
        if t.dep_ == "conj" and t.pos_ in NOMINAL and t.head.pos_ in NOMINAL:
            s1, s2 = _np_span(t.head), _np_span(t)
            gap = [x.lower_ for x in doc[s1[1] : s2[0]] if not x.is_punct]
            if s1[1] <= s2[0] and gap in (["and"], []):
                return _swap(doc, s1, s2), "coordination"
        # (b) symmetric nominal relation: noun h + next to / beside / near + object
        if t.lower_ in ("next", "beside", "near") and t.head.pos_ in NOMINAL and t.head.i < t.i:
            obj_head = t
            if t.lower_ == "next":
                to = [c for c in t.rights if c.lower_ == "to"]
                if not to:
                    continue
                obj_head = to[0]
            objs = [c for c in obj_head.rights if c.dep_ == "pobj" and c.pos_ in NOMINAL]
            if not objs:
                continue
            h = t.head
            s1 = (h.left_edge.i, t.i)
            s2 = _np_span(objs[0])
            if any(c.dep_ in ("cc", "conj") for c in h.rights if c.i < t.i):
                continue
            return _swap(doc, s1, s2), "symmetric"
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", default="swap_exact")
    a = p.parse_args()
    items = json.loads(a.items.read_text(encoding="utf-8"))[a.set]
    nlp = spacy.load("en_core_web_sm")
    out, rules, g2_fail = [], Counter(), []
    for it, doc in zip(items, nlp.pipe([x["P1"].strip() for x in items], batch_size=64)):
        r = build_p3(doc)
        if r is None:
            continue
        p3, rule = r
        if p3.strip().lower() == doc.text.strip().lower():
            continue
        if words(p3) != words(it["P1"]):
            g2_fail.append(it["id"])
            continue
        rules[rule] += 1
        out.append({**it, "P3": p3, "p3_rule": rule})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "p3_items.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    gates = {
        "set": a.set,
        "n_items": len(items),
        "G1_n_images": len(out),
        "G1_pass": len(out) >= 300,
        "G2_dropped_word_mismatch": len(g2_fail),
        "G2_pass_on_kept": True,
        "rules": dict(rules),
    }
    (a.out / "gates_text.json").write_text(json.dumps(gates, indent=1), encoding="utf-8")
    print(json.dumps(gates, indent=1))


if __name__ == "__main__":
    main()
