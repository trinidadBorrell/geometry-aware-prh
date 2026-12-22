"""exp-049 stage 5 (local): word bags extended with WordNet concepts. COCO caption 1, n = 5000.

Stage 4 found that what LLMs add over weighted word counts on COCO are superordinate visual categories (animal, room,
food, sport), which captions that share no word cannot express. If that is the mechanism, a bag that also counts each
noun's WordNet hypernyms should recover part of the LLMs' lead, with no language model.

Construction, per caption (no statistic of the evaluation captions is used):
1. Tokens as word counts (sklearn default: lowercase, words of >= 2 letters or digits). Part of speech from NLTK's
   perceptron tagger on the caption's words; only nouns (NN*) are expanded.
2. A noun's concept is its first WordNet noun sense (WordNet orders senses by corpus frequency); plural forms are
   reduced by WordNet's morphology. Its concepts at depth h are that synset plus its hypernyms up to h steps
   (instance hypernyms included; all paths).
3. A[i, s] = number of nouns of caption i whose concepts include synset s. The representation concatenates the word
   columns and the concept columns:
   - counts + concepts: [C | A];
   - tfidf_wt + concepts: [(1 + ln C) D | (1 + ln A) Ic], with D the WikiText idf of the words and Ic the information
     content -ln p(s) of each synset in the BNC (Resnik; add-1 smoothing, NLTK `ic-bnc-add1`), p(s) counting every
     word below s. Information content is idf's analogue for concepts: a concept as common as 'entity' gets ~0.
   Rows are l2-normalised. h in {0, 1, 2, 3, all}; h = 0 only merges a noun's synonyms and inflections.
   Control ("lemma"): the same extra columns hold each noun's lemma instead of its synsets (weighted by the lemma's
   WikiText idf). It repeats the nouns and merges plurals, as h = 0 does, without WordNet's synonyms or hypernyms.
Scoring: E1's scorer (exp-036 `scorer.score`, on the CPU): mutual 10-NN, 100-NN and linear CKA, best of the seven
vision layers, calibrated by the mean null maximum (100 re-pairings for k-NN, 20 for CKA).

    NLTK_DATA=data/nltk_data uv run python experiments/exp-049-alignment-anatomy/hypernyms.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp-036-regime-ladder"))
import feats as Fe  # noqa: E402
import scorer as SC  # noqa: E402

OUT = Fe.RES / "exp-049-alignment-anatomy" / "hypernyms"
DEPTHS = [-1, 0, 1, 2, 3, 99]  # -1: control, the noun lemmas themselves
P_KNN, P_CKA = 100, 20
torch.set_num_threads(8)


def concepts(texts: list[str]):
    """Per caption, the first-sense synset of each noun token (None for non-nouns), plus stats."""
    import nltk
    from nltk.corpus import wordnet as wn

    out, n_noun, n_mapped = [], 0, 0
    for t in texts:
        words = re.findall(r"\w+", t)
        tags = nltk.pos_tag(words)
        syn = []
        for w, tag in tags:
            if len(w) < 2 or not tag.startswith("NN"):
                continue
            n_noun += 1
            s = wn.synsets(w.lower(), pos=wn.NOUN)
            if s:
                syn.append((s[0], wn.morphy(w.lower(), wn.NOUN) or w.lower()))
                n_mapped += 1
        out.append(syn)
    return out, n_noun, n_mapped


def closure(s, h: int) -> set:
    up = lambda x: x.hypernyms() + x.instance_hypernyms()  # noqa: E731
    seen, frontier = {s}, [s]
    for _ in range(h):
        frontier = [p for x in frontier for p in up(x) if p not in seen]
        if not frontier:
            break
        seen.update(frontier)
    return seen


def concept_matrix(syns: list[list], h: int):
    cols, rows, colidx, vals = {}, [], [], []
    for i, ss in enumerate(syns):
        cnt = {}
        for s, lemma in ss:
            for c in ([lemma] if h < 0 else closure(s, h)):
                cnt[c] = cnt.get(c, 0) + 1
        for c, v in cnt.items():
            rows.append(i)
            colidx.append(cols.setdefault(c, len(cols)))
            vals.append(v)
    A = sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows), np.array(colidx))), shape=(len(syns), len(cols)))
    return A, list(cols)


def readers(texts: list[str]) -> tuple[dict, dict]:
    from nltk.corpus import wordnet_ic
    from nltk.corpus.reader.wordnet import information_content
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(lowercase=True, dtype=np.float32)
    C = cv.fit_transform(texts)
    words = cv.get_feature_names_out()
    z = json.loads((Fe.RES / "exp-043-lexical-ladder" / "wikitext103_df.json").read_text())
    idf = np.array([np.log((1 + z["N"]) / (1 + z["df"].get(w, 0.0))) + 1 for w in words], dtype=np.float32)
    sub = C.copy()
    sub.data = 1 + np.log(sub.data)
    T = sub @ sp.diags(idf)
    ic = wordnet_ic.ic("ic-bnc-add1.dat")
    syns, n_noun, n_mapped = concepts(texts)
    out = {"counts": C, "tfidf_wt": T}
    info = {"words": len(words), "noun_tokens": n_noun, "nouns_mapped": n_mapped}
    widf = lambda w: np.log((1 + z["N"]) / (1 + z["df"].get(w, 0.0))) + 1  # noqa: E731
    for h in DEPTHS:
        A, cols = concept_matrix(syns, h)
        if h < 0:  # control: each noun's lemma, weighted by its WikiText idf
            w = np.array([widf(c) for c in cols], dtype=np.float32)
        else:
            w = np.array([max(information_content(s, ic), 0.0) for s in cols], dtype=np.float32)
        As = A.copy()
        As.data = 1 + np.log(As.data)
        tag = {99: "all", -1: "lemma"}.get(h, str(h))
        out[f"counts+wn{tag}"] = sp.hstack([C, A]).tocsr()
        out[f"tfidf_wt+wn{tag}"] = sp.hstack([T, As @ sp.diags(w)]).tocsr()
        info[f"concepts_h{tag}"] = len(cols)
        info[f"concepts_per_caption_h{tag}"] = float((A > 0).sum(1).mean())
    return {k: F.normalize(torch.tensor(v.toarray(), dtype=torch.float32), dim=1) for k, v in out.items()}, info


def main() -> None:
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = Fe.e1_rows()
    texts = Fe.texts()
    R, info = readers(texts)
    if only:
        R = {k: v for k, v in R.items() if k in only}
    print(json.dumps(info), f"{time.time() - t0:.0f}s", flush=True)
    M16 = Fe._module("exp016_measure", Fe.ROOT / "experiments" / "exp-016-positive-controls" / "measure.py")
    old = OUT / "scores.json"
    res = json.loads(old.read_text())["scores"] if only and old.exists() else {}
    for key in Fe.VIS:
        layers, names = M16.prepared_layers(Fe.FEAT / f"vision__{key}.pt")
        t = SC.Target.build(key, layers[:7], names[:7], "cpu")
        for name, x in R.items():
            rep = SC.TextRep([[x]], "cpu")
            r = SC.score(t, rep, P_KNN, P_CKA)
            e = {}
            for j, k in enumerate(SC.KS):
                e[f"knn{k}"] = float(r["knn"][j].max() - r["knn_nullmax"][:, j].mean())
                e[f"knn{k}_raw"] = float(r["knn"][j].max())
            e["cka"] = float(r["cka"].max() - r["cka_nullmax"].mean())
            e["cka_raw"] = float(r["cka"].max())
            e["items_knn10"] = r["items"][0, 0, int(r["knn"][0].argmax())].tolist()
            res.setdefault(name, {})[key] = e
            print(f"{key} {name}: " + ", ".join(f"{m} {e[m]:.4f}" for m in ("knn10", "knn100", "cka")) + f" ({time.time() - t0:.0f}s)", flush=True)
            del rep, r
        if key == "dinov2g" and "counts" in R:  # check: counts reproduces E1
            want = max(max(v) for v in rows["counts", key]["knn"]["10"])
            assert abs(res["counts"][key]["knn10_raw"] - want) < 5e-4, (res["counts"][key]["knn10_raw"], want)
        del t
        (OUT / "scores.json").write_text(json.dumps({"info": info, "scores": res}))
    print("done", flush=True)


if __name__ == "__main__":
    main()
