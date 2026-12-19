"""exp-050 stage 2: which caption pairs carry the LLMs' mutual 10-NN lead over word counts on COCO caption 1.
Rules: `../protocol-acl2027.md`, changelog of 2026-12-19 (exp-050). Reads the lists of `lists.py`; CPU only.

A pair (i, j) of representation R is j among the 10 nearest captions of caption i. It is confirmed when image j is
among the 10 nearest images of image i. Mutual 10-NN = confirmed pairs / 10n, so for two representations A and B,
A - B = (confirmed pairs only A has - confirmed pairs only B has) / 10n, exactly. Every representation is read at
its own best text layer (E1, exp-043) against one vision layer per vision model, the one where counts peaks (also
where every intact LLM peaks), so the accounting is exact.

Readouts (mean over ten LLMs and the four vision models trained without captions; t with 4 df over the five
families; CLIP apart):
1. intact - counts split over four pair classes: the captions share a content word; only a content stem; only
   function words; no word. Words are counts' own tokens; function words are sklearn's English stop list; stems
   from the Porter stemmer.
2. per representation: share of its pairs in each class, and the share of those the images confirm.
3. ladder: the confirmed pairs the intact LLM has and counts lacks, attributed to the first rung that has them:
   tfidf_wt (word weights), fasttext_wt (word meaning), the LLM's embedding layer E, the LLM on shuffled words S
   (fraction of E1's five seeds), else intact only (word order).
4. word order: pairs intact has and shuffled lacks against pairs shuffled has and intact lacks (seed-weighted):
   their number, the share confirmed, the share whose captions start with the same content stem.
5. examples: caption pairs that are confirmed order-only gains (step 3's last rung, in no seed of S) in the most
   (LLM, vision model) cells; confirmed pairs of counts the LLMs lose; confirmed pairs of every shuffled seed the
   intact LLM loses.
Halves with disjoint LLMs (one per family) and disjoint vision models repeat 1 and 3.

    uv run python experiments/exp-050-pair-anatomy/pairs.py --lists <lists.py out> \\
        --captions <exp-036 out>/data/captions_coco_eval.parquet --out <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

K = 10
LLMS = [
    "bigscience/bloomz-1b7", "bigscience/bloomz-7b1",
    "openlm-research/open_llama_3b", "openlm-research/open_llama_7b",
    "unsloth/Llama-3.2-3B", "NousResearch/Meta-Llama-3.1-8B",
    "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B",
    "unsloth/gemma-2-2b", "unsloth/gemma-2-9b",
]  # fmt: skip
FAMILIES = [LLMS[i : i + 2] for i in range(0, 10, 2)]
NOCAP, CLIP = ["dinov2g", "maeh", "ijepah", "augregl"], "cliph"
HALVES = {"A": (LLMS[0::2], NOCAP[:2]), "B": (LLMS[1::2], NOCAP[2:])}
LEX = ["counts", "tfidf_wt", "glove_mean", "glove_wt", "fasttext_mean", "fasttext_wt"]
CLASSES = ["content word", "stem only", "function words only", "no word"]
LADDER = [
    "tfidf_wt (weights)",
    "fasttext_wt (meaning)",
    "E (LLM word vectors)",
    "S (shuffled words)",
    "intact only (order)",
]


# ---------------------------------------------------------------- captions


class Text:
    """Counts' tokens per caption, split into content words (stems) and function words."""

    def __init__(self, texts: list[str]):
        from nltk.stem import PorterStemmer
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

        tok = CountVectorizer(lowercase=True).build_analyzer()  # counts' tokens
        stem = PorterStemmer().stem
        words = [tok(t) for t in texts]
        content = [[w for w in ws if w not in ENGLISH_STOP_WORDS] for ws in words]
        func = [[w for w in ws if w in ENGLISH_STOP_WORDS] for ws in words]
        stems = [[stem(w) for w in ws] for ws in content]
        self.n = len(texts)
        self.texts = texts
        self.bc, self.bs, self.bf = (self._binary(x) for x in (content, stems, func))
        first = [s[0] if s else "" for s in stems]  # first content word of the caption, stemmed
        ids = {w: i for i, w in enumerate(sorted(set(first)))}
        self.first = np.array([ids[w] if w else -1 for w in first])
        self._cache = {}

    def pair_class(self, i: int, j: int) -> str:
        c, s, f = (
            self._share(b, np.array([i]), np.array([j]))[0] for b in (self.bc, self.bs, self.bf)
        )
        return CLASSES[0 if c else 1 if s else 2 if f else 3]

    @staticmethod
    def _binary(docs: list[list[str]]) -> sp.csr_matrix:
        vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        rows = [i for i, d in enumerate(docs) for _ in set(d)]
        cols = [vocab[w] for d in docs for w in set(d)]
        return sp.csr_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(docs), max(len(vocab), 1))
        )

    def _share(self, b: sp.csr_matrix, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return np.asarray(b[i].multiply(b[j]).sum(1)).ravel() > 0

    def classes(self, lists: np.ndarray, name: str | None = None) -> np.ndarray:
        """Class of each pair (i, lists[i, a]), same shape as `lists` (int8, index into CLASSES); cached by `name`."""
        if name is not None:
            if name not in self._cache:
                self._cache[name] = self.classes(lists)
            return self._cache[name]
        i = np.repeat(np.arange(lists.shape[-2]), K)
        out = []
        for li in lists.reshape(-1, *lists.shape[-2:]):
            j = li.ravel().astype(np.int64)
            c, s, f = (self._share(b, i, j) for b in (self.bc, self.bs, self.bf))
            out.append(
                np.where(c, 0, np.where(s, 1, np.where(f, 2, 3))).astype(np.int8).reshape(li.shape)
            )
        return np.stack(out).reshape(lists.shape)

    def same_first(self, lists: np.ndarray) -> np.ndarray:
        f = self.first[lists.astype(np.int64)]
        own = self.first[np.arange(lists.shape[-2])][:, None]
        return (f == own) & (own >= 0)


# ---------------------------------------------------------------- pair sets


def isin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For [n, 10] lists a and b: is a[i, x] among b[i, :]? [n, 10] bool."""
    return (a[:, :, None] == b[:, None, :]).any(-1)


def frac_in(a: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Fraction of seeds [S, n, 10] whose list holds a[i, x]."""
    return np.mean([isin(a, s) for s in seeds], 0)


def cell(
    tx: Text,
    v: np.ndarray,
    lex: dict,
    i_list: np.ndarray,
    e_list: np.ndarray,
    s_lists: np.ndarray,
    names: dict | None = None,
) -> dict:
    """All readouts for one LLM and one vision layer `v` [n, 10]; sums of pairs (divide by 10n for score units).
    `names` (I, E, S -> cache key) lets class lookups be shared between vision models."""
    n = v.shape[0]
    names = names or {}
    c, t, f = lex["counts"], lex["tfidf_wt"], lex["fasttext_wt"]
    ci, cc = tx.classes(i_list, names.get("I")), tx.classes(c, "counts")
    cs = tx.classes(s_lists, names.get("S"))
    conf_i, conf_c = isin(i_list, v), isin(c, v)
    out = {"n": n, "o": {}}
    # 1. intact - counts by class
    gain = conf_i & ~isin(i_list, c)
    lost = conf_c & ~isin(c, i_list)
    out["gain"] = [int((gain & (ci == k)).sum()) for k in range(4)]
    out["lost"] = [int((lost & (cc == k)).sum()) for k in range(4)]
    assert sum(out["gain"]) - sum(out["lost"]) == conf_i.sum() - conf_c.sum()
    # 2. composition and precision
    reps = {
        "I": (i_list, ci),
        "E": (e_list, tx.classes(e_list, names.get("E"))),
        "S": (s_lists, cs),
    }
    reps |= {r: (x, tx.classes(x, r)) for r, x in lex.items()}
    out["comp"] = {}
    for r, (x, cl) in reps.items():
        conf = np.stack([isin(s, v) for s in x]) if x.ndim == 3 else isin(x, v)
        out["comp"][r] = {"pairs": [int((cl == k).sum()) for k in range(4)],
                          "conf": [int((conf & (cl == k)).sum()) for k in range(4)], "S": x.shape[0] if x.ndim == 3 else 1}  # fmt: skip
        out["o"][r] = float(conf.mean())
    # 3. ladder of the gained pairs
    in_t, in_f, in_e, f_s = (
        isin(i_list, t),
        isin(i_list, f),
        isin(i_list, e_list),
        frac_in(i_list, s_lists),
    )
    rest = gain & ~in_t & ~in_f & ~in_e
    steps = [
        gain & in_t,
        gain & ~in_t & in_f,
        gain & ~in_t & ~in_f & in_e,
        rest * f_s,
        rest * (1 - f_s),
    ]
    out["ladder"] = [[float((w * (ci == k)).sum()) for k in range(4)] for w in steps]
    assert abs(sum(map(sum, out["ladder"])) - gain.sum()) < 1e-6
    # 4. word order: pairs intact has and shuffled lacks (weight: seeds lacking it) vs the reverse
    same_i = tx.same_first(i_list)
    w_a = 1 - f_s
    w_b = np.stack([~isin(s, i_list) for s in s_lists]) / len(s_lists)
    conf_s = np.stack([isin(s, v) for s in s_lists])
    same_s = np.stack([tx.same_first(s) for s in s_lists])
    both = f_s  # pairs intact shares with shuffled, seed-weighted
    out["order"] = {
        "added": [float(w_a.sum()), float((w_a * conf_i).sum()), float((w_a * same_i).sum())],
        "removed": [float(w_b.sum()), float((w_b * conf_s).sum()), float((w_b * same_s).sum())],
        "kept": [float(both.sum()), float((both * conf_i).sum()), float((both * same_i).sum())],
        "added_by_class": [float((w_a * conf_i * (ci == k)).sum()) for k in range(4)],
        "removed_by_class": [float((w_b * conf_s * (cs == k)).sum()) for k in range(4)],
    }
    net = out["order"]["added"][1] - out["order"]["removed"][1]
    assert abs(net - (conf_i.sum() - conf_s.mean(0).sum())) < 1e-6
    # 5. example pairs (keys i * n + j)
    rows = np.repeat(np.arange(n), K).reshape(n, K)
    key = lambda m, x: (rows[m].astype(np.int64) * n + x[m]).tolist()  # noqa: E731
    out["ex"] = {
        "order_gain": key(rest & (f_s == 0), i_list),
        "count_loss": key(lost, c),
        "order_loss": key(
            conf_s[0]
            & ~isin(s_lists[0], i_list)
            & np.all([isin(s_lists[0], s) for s in s_lists[1:]], 0),
            s_lists[0],
        ),
    }
    return out


# ---------------------------------------------------------------- summaries


def tint(fam: list[float]) -> tuple[float, float, float]:
    m, se = float(np.mean(fam)), float(np.std(fam, ddof=1) / np.sqrt(len(fam)))
    h = stats.t.ppf(0.975, len(fam) - 1) * se
    return m, m - h, m + h


def mean_cells(cells: dict, llms, vis, f) -> float:
    return float(np.mean([f(cells[m, t]) for m in llms for t in vis]))


def fam_ci(cells: dict, vis, f) -> tuple[float, float, float]:
    return tint([mean_cells(cells, fam, vis, f) for fam in FAMILIES])


def fmt(x: tuple[float, float, float]) -> str:
    return f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"


def report(cells: dict, tx: Text) -> tuple[str, dict]:
    n = tx.n
    u = 1 / (K * n)
    L = []
    res = {}
    p = L.append

    p("# exp-050: which caption pairs carry the LLMs' lead over word counts (COCO caption 1)\n")
    p("Units: mutual 10-NN (confirmed pairs / 10n). Mean over ten LLMs and the four vision models trained without "
      "captions; [95% interval, t with 4 df over the five families]. Halves A and B share no LLM and no vision model.\n")  # fmt: skip

    p("## 1. Intact LLM minus word counts, by what the two captions of a pair share\n")
    p(
        "| pair class | gained (LLM only, confirmed) | lost (counts only, confirmed) | net [95% CI] | half A | half B | CLIP |"
    )
    p("|---|---:|---:|---:|---:|---:|---:|")
    r1 = {}
    for k, name in enumerate([*CLASSES, "all"]):
        ks = range(4) if name == "all" else [k]

        def net(c, ks=ks):
            return u * sum(c["gain"][q] - c["lost"][q] for q in ks)

        g = mean_cells(cells, LLMS, NOCAP, lambda c, ks=ks: u * sum(c["gain"][q] for q in ks))
        lo = mean_cells(cells, LLMS, NOCAP, lambda c, ks=ks: u * sum(c["lost"][q] for q in ks))
        ci = fam_ci(cells, NOCAP, net)
        ha, hb = (mean_cells(cells, *HALVES[h], net) for h in "AB")
        cl = mean_cells(cells, LLMS, [CLIP], net)
        r1[name] = {"gained": g, "lost": lo, "net": ci, "half_A": ha, "half_B": hb, "clip": cl}
        p(f"| {name} | {g:.4f} | {lo:.4f} | {fmt(ci)} | {ha:+.4f} | {hb:+.4f} | {cl:+.4f} |")
    res["by_class"] = r1

    p("\n## 2. Where each representation puts its neighbours, and how often the images agree\n")
    p("Share of all pairs in each class (share confirmed by the images). Pooled over the four vision models; LLM rows "
      "pooled over the ten LLMs; S over five seeds.\n")  # fmt: skip
    p("| representation | mutual 10-NN | " + " | ".join(CLASSES) + " |")
    p("|---|---:|" + "---:|" * 4)
    r2 = {}
    for r in [
        "counts",
        "tfidf_wt",
        "glove_mean",
        "glove_wt",
        "fasttext_mean",
        "fasttext_wt",
        "E",
        "S",
        "I",
    ]:
        pairs = np.sum([cells[m, t]["comp"][r]["pairs"] for m in LLMS for t in NOCAP], 0).astype(
            float
        )
        conf = np.sum([cells[m, t]["comp"][r]["conf"] for m in LLMS for t in NOCAP], 0).astype(
            float
        )
        o = mean_cells(cells, LLMS, NOCAP, lambda c, r=r: c["o"][r])
        r2[r] = {
            "share": (pairs / pairs.sum()).tolist(),
            "confirmed": (conf / np.maximum(pairs, 1)).tolist(),
            "o": o,
        }
        name = {"E": "LLM embedding layer", "S": "LLM, shuffled words", "I": "LLM, intact"}.get(
            r, r
        )
        p(
            f"| {name} | {o:.4f} | "
            + " | ".join(
                f"{s:.1%} ({q:.1%})"
                for s, q in zip(pairs / pairs.sum(), conf / np.maximum(pairs, 1), strict=True)
            )
            + " |"
        )
    res["composition"] = r2

    p(
        "\n## 3. The confirmed pairs the LLM gains over counts, by the first rung that also has them\n"
    )
    p("Rungs in the protocol's order; a pair in some seeds of S counts as that fraction. Score units; share of all "
      "gained pairs in brackets.\n")  # fmt: skip
    p(
        "| first rung with the pair | gained [95% CI] | share | half A | half B | "
        + " | ".join(CLASSES)
        + " |"
    )
    p("|---|---:|---:|---:|---:|" + "---:|" * 4)
    r3 = {}
    tot = mean_cells(cells, LLMS, NOCAP, lambda c: u * sum(c["gain"]))
    for s, name in enumerate(LADDER):

        def val(c, s=s):
            return u * sum(c["ladder"][s])

        ci = fam_ci(cells, NOCAP, val)
        ha, hb = (
            mean_cells(cells, *HALVES[h], val)
            / mean_cells(cells, *HALVES[h], lambda c: u * sum(c["gain"]))
            for h in "AB"
        )
        byc = [
            mean_cells(cells, LLMS, NOCAP, lambda c, s=s, k=k: u * c["ladder"][s][k])
            for k in range(4)
        ]
        r3[name] = {
            "gained": ci,
            "share": ci[0] / tot,
            "share_half_A": ha,
            "share_half_B": hb,
            "by_class": byc,
        }
        p(
            f"| {name} | {fmt(ci)} | {ci[0] / tot:.0%} | {ha:.0%} | {hb:.0%} | "
            + " | ".join(f"{x:.4f}" for x in byc)
            + " |"
        )
    p(f"| all gained pairs | {tot:.4f} | 100% | | | |")
    res["ladder"] = r3

    p(
        "\n## 4. Word order: pairs reading in order adds and removes (intact vs the same LLM on shuffled words)\n"
    )
    p("| | pairs / 10n | confirmed | captions start with the same content word |")
    p("|---|---:|---:|---:|")
    r4 = {}
    for name, lab in (
        ("added", "intact has, shuffled lacks"),
        ("removed", "shuffled has, intact lacks"),
        ("kept", "both have"),
    ):
        w = np.sum([cells[m, t]["order"][name] for m in LLMS for t in NOCAP], 0)
        r4[name] = {
            "mass": w[0] * u / (len(LLMS) * len(NOCAP)),
            "confirmed": w[1] / w[0],
            "same_first": w[2] / w[0],
        }
        p(
            f"| {lab} | {r4[name]['mass']:.4f} | {r4[name]['confirmed']:.1%} | {r4[name]['same_first']:.1%} |"
        )
    net = fam_ci(cells, NOCAP, lambda c: u * (c["order"]["added"][1] - c["order"]["removed"][1]))
    p(f"\nIntact minus shuffled: {fmt(net)}. By class (added confirmed - removed confirmed): " + ", ".join(
        f"{k} {mean_cells(cells, LLMS, NOCAP, lambda c, q=q: u * (c['order']['added_by_class'][q] - c['order']['removed_by_class'][q])):+.4f}"
        for q, k in enumerate(CLASSES)))  # fmt: skip
    r4["net"] = net
    res["order"] = r4

    p("\n## 5. Example pairs\n")
    ex = {}
    for name, title in (
        (
            "order_gain",
            "Confirmed pairs only the intact LLM has (no word-level rung, no shuffled seed), most cells first",
        ),
        (
            "count_loss",
            "Confirmed pairs of word counts that the intact LLM lacks, most cells first",
        ),
        (
            "order_loss",
            "Confirmed pairs of every shuffled seed that the intact LLM lacks, most cells first",
        ),
    ):
        cnt = Counter(q for m in LLMS for t in NOCAP for q in cells[m, t]["ex"][name])
        top = cnt.most_common(20)
        ex[name] = [{"i": int(q // n), "j": int(q % n), "cells": c} for q, c in top]
        p(f"**{title}** (of 40 cells; {len(cnt)} distinct pairs)\n")
        p("| cells | caption i | caption j | class |")
        p("|---:|---|---|---|")
        for q, c in top:
            i, j = int(q // n), int(q % n)
            p(f"| {c} | {tx.texts[i].strip()} | {tx.texts[j].strip()} | {tx.pair_class(i, j)} |")
        p("")
    res["examples"] = ex
    return "\n".join(L), res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lists", type=Path, required=True)
    ap.add_argument("--captions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells_e1 = json.loads((a.lists / "cells.json").read_text())
    vis_all = {t: np.load(a.lists / "vision" / f"{t}.npy").astype(np.int64) for t in [*NOCAP, CLIP]}
    n = vis_all[NOCAP[0]].shape[1]
    tx = Text(pd.read_parquet(a.captions)["c1"].tolist()[:n])
    lex = {r: np.load(a.lists / "lexical" / f"{r}.npy").astype(np.int64) for r in LEX}
    vstar = {
        t: cells_e1[f"counts|{t}"]["knn10"][1] for t in vis_all
    }  # one vision layer per model: counts' peak
    cells = {}
    for m in LLMS:
        z = np.load(a.lists / "llm" / f"{m.replace('/', '__')}.npz")
        for t in [*NOCAP, CLIP]:
            ci, cs = cells_e1[f"{m}/intact|{t}"]["knn10"], cells_e1[f"{m}/shuf|{t}"]["knn10"]
            v = vis_all[t][vstar[t]]
            names = {"I": f"{m}:I{ci[0]}", "E": f"{m}:I0", "S": f"{m}:S{cs[0]}"}
            cells[m, t] = cell(
                tx,
                v,
                lex,
                *(z[k].astype(np.int64) for k in (f"I{ci[0]}", "I0", f"S{cs[0]}")),
                names,
            )
            cells[m, t]["layers"] = {"I": ci, "S": cs, "v": vstar[t]}
    md, res = report(cells, tx)
    res["layers"] = {f"{m}|{t}": c["layers"] for (m, t), c in cells.items()}
    res["vision_layer"] = vstar
    res["per_cell"] = {
        f"{m}|{t}": {k: c[k] for k in ("gain", "lost", "ladder", "order", "o")}
        for (m, t), c in cells.items()
    }
    (a.out / "analysis.md").write_text(md, encoding="utf-8")
    (a.out / "analysis.json").write_text(json.dumps(res, indent=1))
    print(md)


if __name__ == "__main__":
    main()
