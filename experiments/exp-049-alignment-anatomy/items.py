"""exp-049 stage 1 (local, exploratory): where on COCO does the LLMs' mutual 10-NN lead over word counts come from, item by item?

Inputs: exp-036's stored per-image overlaps (COCO caption 1, n = 5000) at each reader's best cell, for ten LLMs (intact
best layer I, shuffled best layer S, embedding layer E) and the word-level readers; captions. Mutual 10-NN of item i is
the fraction of its 10 caption neighbours that are also among its image's 10 neighbours.

Questions:
1. Shift or concentration: is the lead a small gain on most items or a large gain on few? Item gain d_i is noisy (10
   neighbours), so its true spread is estimated from a split-half reliability with disjoint LLMs and vision models.
2. Where along the counts scale: the LLM's overlap given counts' overlap on the same item.
3. Ties: counts similarities of short captions tie a lot; does the lead sit where counts' 10th neighbour is a lottery?
4. Ladder: counts -> E (static token embeddings) -> S (bag in context) -> I (order), per item.
5. Which captions: correlations with caption properties; the largest gains and losses.

    uv run python experiments/exp-049-alignment-anatomy/items.py --e1 results/exp-036-regime-ladder --out results/exp-049-alignment-anatomy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer

LLMS = [
    "bigscience/bloomz-1b7", "bigscience/bloomz-7b1",
    "openlm-research/open_llama_3b", "openlm-research/open_llama_7b",
    "unsloth/Llama-3.2-3B", "NousResearch/Meta-Llama-3.1-8B",
    "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B",
    "unsloth/gemma-2-2b", "unsloth/gemma-2-9b",
]  # fmt: skip
SMALL, LARGE = LLMS[0::2], LLMS[1::2]  # one per family in each half
VIS = ["dinov2g", "maeh", "ijepah", "augregl", "cliph"]
NOCAP = VIS[:4]
G1, G2 = ["dinov2g", "maeh"], ["ijepah", "augregl"]
LEX = ["counts", "bow", "ngram12", "tfidf_wt", "glove_mean", "glove_wt"]
KS = (10, 100)


def load(e1: Path):
    rows = {}
    for f in e1.glob("rows-*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("dataset") == "coco" and r.get("set") == "c1":
                rows.setdefault((r["rung"], r["target"]), r)
    d = e1 / "items" / "coco_eval" / "c1"
    lex = {}
    for w in LEX:
        z = np.load(d / f"{w}.npz")
        for t in VIS:
            for j, k in enumerate(KS):
                v = rows[w, t]["cells"][f"knn{k}"][1]
                lex[w, t, k] = z[f"{t}__knn"][j, v].astype(np.float64)
    llm = {}
    for m in LLMS:
        z = np.load(d / f"{m.replace('/', '__')}__intact.npz")
        for t in VIS:
            for k in KS:
                for c in ("I", "S", "E"):
                    llm[m, t, k, c] = z[f"{t}__knn{k}__{c}_max"].astype(np.float64)
    texts = pd.read_parquet(e1 / "data" / "captions_coco_eval.parquet")["c1"].tolist()
    return lex, llm, texts


def caption_stats(texts: list[str], df: dict) -> pd.DataFrame:
    """Per caption: length, counts-similarity structure (10th neighbour, ties), word rarity."""
    cv = CountVectorizer(lowercase=True, dtype=np.float32)  # exp-036's counts reader
    x = cv.fit_transform(texts).toarray()
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    s = x @ x.T
    np.fill_diagonal(s, -np.inf)
    srt = -np.sort(-s, axis=1)
    s10 = srt[:, 9]
    above = (s > s10[:, None] + 1e-6).sum(1)
    tied = (np.abs(s - s10[:, None]) <= 1e-6).sum(1)
    words = cv.get_feature_names_out()
    N, dfs = df["N"], df["df"]
    idf = np.array([np.log(N / (1 + dfs.get(w, 0.0))) for w in words])
    cnt = (x > 0).astype(np.float64)
    ntok = (cnt.sum(1)).astype(int)
    return pd.DataFrame({
        "n_words": [len(t.split()) for t in texts],
        "n_types": ntok,
        "mean_idf": (cnt @ idf) / ntok,
        "max_idf": np.where(cnt > 0, idf[None], -np.inf).max(1),
        "s1": srt[:, 0],
        "s10": s10,
        "above10": above,  # neighbours counts places strictly above its 10th: decided, not a lottery
        "tie_block": tied,  # captions tied with the 10th neighbour
        "lottery": (10 - above) / tied,  # chance that a given tied caption is drawn
        "n_sim50": (s > 0.5).sum(1),
    })


def mean_over(d: dict, keys) -> np.ndarray:
    return np.mean([d[k] for k in keys], 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--e1", type=Path, required=True)
    ap.add_argument("--df", type=Path, default=Path("results/exp-043-lexical-ladder/wikitext103_df.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lex, llm, texts = load(a.e1)
    cs = caption_stats(texts, json.loads(a.df.read_text()))
    n = len(texts)
    out = []
    p = lambda *s: out.append(" ".join(str(x) for x in s))  # noqa: E731

    for k in KS:
        p(f"\n## k = {k}\n")
        I = lambda ms, ts, c="I": mean_over(llm, [(m, t, k, c) for m in ms for t in ts])  # noqa: E731
        C = lambda ts, w="counts": mean_over(lex, [(w, t, k) for t in ts])  # noqa: E731
        # levels
        p("| vision | counts | glove_mean | tfidf_wt | E (emb) | S (shuffled) | I (intact) |")
        p("|---|---:|---:|---:|---:|---:|---:|")
        for t in VIS:
            p(f"| {t} | {C([t]).mean():.4f} | {C([t], 'glove_mean').mean():.4f} | {C([t], 'tfidf_wt').mean():.4f} | "
              f"{I(LLMS, [t], 'E').mean():.4f} | {I(LLMS, [t], 'S').mean():.4f} | {I(LLMS, [t]).mean():.4f} |")  # fmt: skip

        # 1. shift or concentration
        d = I(LLMS, NOCAP) - C(NOCAP)
        dA, dB = I(SMALL, G1) - C(G1), I(LARGE, G2) - C(G2)
        r = stats.pearsonr(dA, dB)[0]
        # halves share no LLM and no vision model: their covariance estimates the variance of the item's own gain
        sd_true = np.sqrt(max(np.cov(dA, dB)[0, 1], 0))
        p(f"\n**1. Shift or concentration** (mean over 10 LLMs and the 4 no-caption vision models). Mean gain {d.mean():.4f}, "
          f"sd of item gains {d.std():.4f}; halves with disjoint LLMs and vision models: r = {r:.3f}, "
          f"sd of the item's own gain sqrt(cov) = {sd_true:.4f}, that sd / mean gain = {sd_true / d.mean():.1f}.")  # fmt: skip
        pos = np.sort(d[d > 0])[::-1]
        for q in (0.05, 0.1, 0.25, 0.5):
            cv_share = np.mean([y[np.argsort(-x)[: int(q * n)]].sum() / y.sum() for x, y in ((dA, dB), (dB, dA))])
            p(f"- top {q:.0%} of items carry {pos[: int(q * n)].sum() / d.sum():.0%} of the net gain "
              f"(ranked on one half, gain read on the other: {cv_share:.0%})")
        p(f"- items with gain > 0: {(d > 0).mean():.1%}, < 0: {(d < 0).mean():.1%}, exactly 0: {(d == 0).mean():.1%}")
        # same with one LLM and one vision model: the unit the score is made of
        d1 = llm["Qwen/Qwen2.5-7B", "dinov2g", k, "I"] - lex["counts", "dinov2g", k]
        p(f"- one cell (Qwen2.5-7B, DINOv2): gain > 0 on {(d1 > 0).mean():.1%}, < 0 on {(d1 < 0).mean():.1%}, = 0 on {(d1 == 0).mean():.1%}")

        # 2. along the counts scale
        p("\n**2. LLM overlap given counts overlap on the same item** (each LLM x no-caption vision cell, then averaged)\n")
        p("| counts overlap | share of items | LLM overlap | gain |")
        p("|---:|---:|---:|---:|")
        tab = {}
        for m in LLMS:
            for t in NOCAP:
                c, x = lex["counts", t, k], llm[m, t, k, "I"]
                cr = np.round(c, 2)
                for b in np.unique(cr):
                    sel = cr == b
                    tab.setdefault(b, []).append((sel.mean(), x[sel].mean()))
        for b, v in sorted(tab.items()):
            share, xm = np.mean([q[0] for q in v]), np.mean([q[1] for q in v])
            if share > 0.002:
                p(f"| {b:.2f} | {share:.3f} | {xm:.3f} | {xm - b:+.3f} |")

        # 3/5. correlations with caption properties
        p("\n**3, 5. Spearman correlation with caption properties** (gain d, counts and LLM overlap: mean over no-caption vision models)\n")
        cnt, il = C(NOCAP), I(LLMS, NOCAP)
        steps = {"gain I-counts": d, "counts": cnt, "LLM I": il,
                 "E-counts": I(LLMS, NOCAP, "E") - cnt, "S-E": I(LLMS, NOCAP, "S") - I(LLMS, NOCAP, "E"),
                 "I-S": il - I(LLMS, NOCAP, "S"), "I-glove_mean": il - C(NOCAP, "glove_mean")}  # fmt: skip
        p("| property | " + " | ".join(steps) + " |")
        p("|---|" + "---:|" * len(steps))
        for col in cs.columns:
            p(f"| {col} | " + " | ".join(f"{stats.spearmanr(cs[col], v)[0]:+.2f}" for v in steps.values()) + " |")

        # 3. the lottery: gain against the number of counts neighbours decided outright
        p("\n**3. Gain by how many of counts' 10 neighbours are decided (strictly above the tie at the 10th)**\n")
        p("| decided | share | counts | LLM I | gain | glove_mean | median tie block |")
        p("|---:|---:|---:|---:|---:|---:|---:|")
        for lo, hi in [(0, 3), (4, 6), (7, 9)] if k == 10 else []:
            sel = ((cs.above10 >= lo) & (cs.above10 <= hi)).to_numpy()
            p(f"| {lo}-{hi} | {sel.mean():.3f} | {cnt[sel].mean():.3f} | {il[sel].mean():.3f} | {d[sel].mean():+.3f} | "
              f"{C(NOCAP, 'glove_mean')[sel].mean():.3f} | {np.median(cs.tie_block[sel]):.0f} |")  # fmt: skip

        # 4. ladder
        p("\n**4. Ladder per item** (mean over LLMs, no-caption vision): "
          + ", ".join(f"{s} {v.mean():+.4f}" for s, v in steps.items() if s in ("E-counts", "S-E", "I-S")))
        st = np.stack([steps["E-counts"], steps["S-E"], steps["I-S"]])
        p("correlations between steps (E-counts, S-E, I-S): " + np.array2string(np.corrcoef(st), precision=2).replace("\n", ""))

        # LLM agreement on items
        if k == 10:
            mat = np.stack([llm[m, "dinov2g", k, "I"] for m in LLMS])
            cc = np.corrcoef(np.vstack([mat, lex["counts", "dinov2g", k], lex["glove_mean", "dinov2g", k]]))
            off = cc[:10, :10][~np.eye(10, dtype=bool)]
            p(f"\nItem overlap correlation (DINOv2): between LLMs mean {off.mean():.2f}; LLM-counts {cc[:10, 10].mean():.2f}; "
              f"LLM-glove_mean {cc[:10, 11].mean():.2f}; counts-glove_mean {cc[10, 11]:.2f}")  # fmt: skip

            # 5. outliers
            for name, idx in (("largest gains", np.argsort(-d)[:12]), ("largest losses", np.argsort(d)[:12])):
                p(f"\n**{name}** (counts, LLM I, gain; decided / tie block)\n")
                for i in idx:
                    p(f"- {cnt[i]:.2f} -> {il[i]:.2f} ({d[i]:+.2f}; {cs.above10[i]}/{cs.tie_block[i]}) {texts[i]}")
            caps = np.array([t.isupper() for t in texts])
            p(f"\nAll-caps captions: {caps.sum()}, gain {d[caps].mean():+.3f} (others {d[~caps].mean():+.3f})")
            # 6. words: mean gain over the captions that contain a word, on each half (reliability across halves)
            cvw = CountVectorizer(lowercase=True, binary=True, min_df=25)
            xw = cvw.fit_transform(texts).tocsc()
            words = cvw.get_feature_names_out()
            nw = np.asarray(xw.sum(0)).ravel()
            dE, dS, dO = steps["E-counts"], steps["S-E"], steps["I-S"]
            def per_word(v):
                return np.asarray(xw.T @ v).ravel() / nw - v.mean()
            wA, wB, wd = per_word(dA), per_word(dB), per_word(d)
            p(f"\n**6. Words** ({len(words)} words in >= 25 captions). Mean gain of a word's captions minus the overall mean; "
              f"halves agree r = {stats.pearsonr(wA, wB)[0]:.2f}\n")
            others = {w: per_word(C(NOCAP, w) - cnt) for w in ("ngram12", "tfidf_wt", "glove_mean")}
            p("| word | captions | gain (half A / B) | counts | E-counts | S-E | I-S | ngram12-counts | tfidf_wt-counts | glove_mean-counts |")
            p("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            cw, wE, wS, wO = per_word(cnt) + cnt.mean(), per_word(dE), per_word(dS), per_word(dO)
            order = np.argsort(-wd)
            for j in list(order[:25]) + list(order[-20:]):
                p(f"| {words[j]} | {nw[j]} | {wd[j]:+.3f} ({wA[j]:+.3f} / {wB[j]:+.3f}) | {cw[j]:.3f} | {wE[j]:+.3f} | {wS[j]:+.3f} | {wO[j]:+.3f} | "
                  + " | ".join(f"{v[j]:+.3f}" for v in others.values()) + " |")
            p("\nPer-word gains of each reader over counts, correlation with the LLM's (" + ", ".join(
                f"{w} {stats.pearsonr(v, wd)[0]:.2f}" for w, v in others.items()) + ")")
            # item level: overlaps of each reader, and whose items the LLM's gain sits on
            p("\n**7. Items: LLM against the weighted bag** (no-caption vision mean)\n")
            tw = C(NOCAP, "tfidf_wt")
            for name, v in (("counts", cnt), ("tfidf_wt", tw), ("glove_mean", C(NOCAP, "glove_mean")), ("ngram12", C(NOCAP, "ngram12"))):
                p(f"- {name}: mean {v.mean():.4f}; corr with LLM I over items {stats.pearsonr(v, il)[0]:.2f}")
            gA, gB = I(SMALL, G1) - mean_over(lex, [("tfidf_wt", t, k) for t in G1]), I(LARGE, G2) - mean_over(lex, [("tfidf_wt", t, k) for t in G2])
            p(f"- LLM minus tfidf_wt: mean {(il - tw).mean():+.4f}; item sd {np.sqrt(max(np.cov(gA, gB)[0, 1], 0)):.4f} (sqrt cov of halves); "
              f"LLM above on {(il > tw).mean():.1%}, below on {(il < tw).mean():.1%}")
            wt = per_word(il - tw)
            o2 = np.argsort(-wt)
            p("- words where LLM beats tfidf_wt most: " + ", ".join(f"{words[j]} {wt[j]:+.3f}" for j in o2[:15]))
            p("- words where tfidf_wt beats LLM most: " + ", ".join(f"{words[j]} {wt[j]:+.3f}" for j in o2[::-1][:15]))
            np.savez(a.out / "items_k10.npz", gain=d, counts=cnt, llm=il, **{c: cs[c].to_numpy() for c in cs.columns})
    txt = "\n".join(out)
    (a.out / "items.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
