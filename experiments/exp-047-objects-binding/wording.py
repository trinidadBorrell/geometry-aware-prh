"""exp-047, exploratory (after the scores were seen): does a paraphrase cost the word-level baselines more than the LLMs,
and does that depend on whether it replaces content words? Also the all-at-once scoring for the baselines.

    uv run python experiments/exp-047-objects-binding/wording.py --dir results/exp-047-objects-binding
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import spacy
from analyze import BASE, CATS, LLMS, VIS, Scores, ci, contrast, per_image, single

CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "NUM", "ADV"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    d = p.parse_args().dir
    with gzip.open(d / "texts.json.gz", "rt", encoding="utf-8") as fh:
        items = json.load(fh)["items"]
    S = Scores(d / "scores/p2")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    A, B = (list(nlp.pipe([x[k] for x in items], batch_size=512)) for k in ("P1", "P2"))
    lem = lambda doc, pos: {t.lemma_.lower() for t in doc if t.pos_ in pos}  # noqa: E731
    everything = [{t.lemma_.lower() for t in b} for b in B]
    lost = np.array([len(lem(a, CONTENT) - w) for a, w in zip(A, everything, strict=True)])
    nouns = np.array([len(lem(a, {"NOUN", "PROPN"}) - w) for a, w in zip(A, everything, strict=True)])
    image, ok = np.array([x["image"] for x in items]), ~np.array([x["identical"] or x["P2_identical"] for x in items])
    cat, n = np.array([x["cat"] for x in items]), image.max() + 1
    print("missing content words: mean, none, one, two or more, a noun", lost.mean(), *[np.mean(x) for x in (lost == 0, lost == 1, lost > 1, nouns > 0)])
    sub = {"all": ok, "no content word lost": ok & (lost == 0), "one lost": ok & (lost == 1), "two or more lost": ok & (lost > 1), "a noun lost": ok & (nouns > 0), "words lost, but no noun": ok & (lost > 0) & (nouns == 0)}
    out = {}
    for v in VIS:
        for m in ("k10", "k100", "pair") if v == "dinov2g" else ("k10",):
            for name, use in sub.items():
                f = lambda rs, use=use, v=v, m=m: per_image(np.stack([S.a(r, v, m, "P1") - S.a(r, v, m, "P2") for r in rs]), image, use, n)  # noqa: E731
                x = f(LLMS)
                row = {"LLMs": contrast(x)}
                for b, rs in BASE.items():
                    y = f(rs)
                    row[b] = single(y) | {"lead": contrast(y[np.argsort(np.nanmean(y, 1))[len(rs) // 2]] - x)}
                out[f"{v}|{m}|{name}"] = row
                print(f"\n{v} {m} {name}: {int(use.sum())} items, {row['LLMs']['images']} images | LLMs {ci(row['LLMs'])}")
                for b in BASE:
                    print(f"   {b}: {ci(row[b])} | costs the baseline more by {ci(row[b]['lead'])}, {row[b]['lead']['n_pos']}/10")
    print("\nAll captions of a category replaced at once, DINOv2, P1 - P2 and P1 - N")
    for c in CATS:
        use = np.ones(len(S.z[LLMS[0]][f"set/dinov2g/{c}/P1"]), bool)
        g = lambda rs, w, c=c, use=use: np.stack([S.z[r][f"set/dinov2g/{c}/P1"].astype(float) - S.z[r][f"set/dinov2g/{c}/{w}"] for r in rs])  # noqa: E731
        row = {"LLMs": contrast(g(LLMS, "P2")), **{b: single(g(rs, "P2")) for b, rs in BASE.items()}}
        out[f"at once|{c}"] = row
        print(f"{c} ({len(use)}): " + "; ".join(f"{k} {ci(x)}" for k, x in row.items()))
    (d / "wording.json").write_text(json.dumps(out, indent=1))
    rng = np.random.default_rng(0)
    for i in rng.choice(np.where(ok & (nouns > 0))[0], 6, replace=False):
        print(cat[i], "|", items[i]["P1"], "=>", items[i]["P2"])


if __name__ == "__main__":
    main()
