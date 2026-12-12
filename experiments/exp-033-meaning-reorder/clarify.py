"""exp-033 follow-up from saved features only (no new forward passes).

1. Each caption condition (P1, P2, N, S) against each ViT on its own, with the lexical ladder
   fixed outside the evaluation captions (exp-036 `run_fixed`): raw word counts, then GloVe 6B
   weighted by count x WikiText-103 IDF (and plain count-weighted GloVe as a sensitivity rung),
   then the five LLMs at the cells exp-033 chose. Text-text alignment of P1 with P2 for every
   pair of representations (and P1 with P1, N, S for reference).
2. Contrasts P1 - P2, P1 - N, P2 - N, P1 - S: paired bootstrap over images, 1000 resamples, the
   same resamples and estimate +/- 1.96 SE interval as `run.py score`.
3. DiD = (A(P1) - A(N)) - (A(S(P1)) - A(S(N))). S(N) features were never extracted. On the
   swap_exact items whose N has exactly P1's whitespace tokens (case and punctuation included),
   S(P1) is itself a valid draw of S(N) (both are uniform arrangements of the same multiset), so
   the shuffled contrast is 0 under that coupling and DiD = A(P1) - A(N) on that subset. Bag-of-
   words rungs are order-blind, so their DiD is 0 on every set by construction.

Calibrated scores throughout: mutual kNN minus k / (n - 1); linear CKA minus its exact null.

    uv run python experiments/exp-033-meaning-reorder/clarify.py --out results/exp-033-meaning-reorder \\
        --feats results/exp-033-meaning-reorder/feats
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LLMS = {
    "openlm-research/open_llama_7b": "OpenLLaMA-7B",
    "bigscience/bloomz-7b1": "BLOOMZ-7b1",
    "NousResearch/Meta-Llama-3.1-8B": "Llama-3.1-8B",
    "Qwen/Qwen2.5-7B": "Qwen2.5-7B",
    "unsloth/gemma-2-9b": "Gemma-2-9B",
}
LEX = {"counts": "word counts", "glove_wt": "GloVe (count x WikiText IDF)", "glove_mean": "GloVe (count-weighted mean)"}
NAMES = {**LEX, **LLMS}
SETS = ("swap_exact", "swap", "replace_rel", "replace_att", "replace_obj")
CONDS = ("P1", "P2", "N", "S")
MEASURES = ("k10", "cka")
K = 10


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- measures on Gram matrices
# Same definitions as run.py (`mutual_knn`, `cka`), computed from one full Gram matrix per
# representation so that a resample is an index into it: copies of an image are never each
# other's neighbours, and the null uses the resample size.


def knn_r(g: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    s = g[r][:, r].clone()
    s.masked_fill_(r[:, None] == r[None, :], float("-inf"))
    return s.topk(K, dim=1).indices


def mknn(ka: torch.Tensor, kb: torch.Tensor) -> float:
    hit = (ka[:, :, None] == kb[:, None, :]).any(-1).float().sum(1) / K
    return float(hit.mean()) - K / (len(ka) - 1)


def cgram(g: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    c = g[r][:, r].double()
    c = c - c.mean(0, keepdim=True)
    c = c - c.mean(1, keepdim=True)
    return c / c.norm()


def cka(ca: torch.Tensor, cb: torch.Tensor) -> float:
    return float((ca * cb).sum()) - float(ca.trace()) * float(cb.trace()) / (len(ca) - 1)


def score(m: str, ga: torch.Tensor, gb: torch.Tensor, r: torch.Tensor) -> float:
    if m == "k10":
        return mknn(knn_r(ga, r), knn_r(gb, r))
    return cka(cgram(ga, r), cgram(gb, r))


def gram(x: torch.Tensor, dev: str) -> torch.Tensor:
    x = torch.nn.functional.normalize(x.to(dev).float(), dim=-1)
    return x @ x.T


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    est, se = float(a[0] - b[0]), float(np.std(a[1:] - b[1:], ddof=1))
    return {"est": est, "se": se, "ci": [est - 1.96 * se, est + 1.96 * se]}


def fmt(c: dict) -> str:
    star = "*" if c["ci"][0] > 0 or c["ci"][1] < 0 else ""
    return f"{c['est']:+.3f}{star}"


def fmt_ci(c: dict) -> str:
    return f"{fmt(c)} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--feats", type=Path, required=True)
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    P2m = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    M16 = P2m.P1.M16
    RF = _module("exp036_run_fixed", ROOT / "exp-036-regime-ladder" / "run_fixed.py")
    R29 = _module("exp029_run", ROOT / "exp-029-ood-word-vectors" / "run.py")

    sets = json.loads((a.out / "items.json").read_text(encoding="utf-8"))
    boot = {(r["set"], r["rung"], r["target"], r["measure"]): r
            for r in map(json.loads, (a.out / "bootstrap.jsonl").read_text().splitlines())}  # fmt: skip
    vit = {}
    for t in ("dino", "clip"):
        obj = torch.load(a.out / "vit" / f"{t}.pt", weights_only=False)
        layers, names = M16.prepared_layers(a.out / "vit" / f"{t}.pt")
        vit[t] = (layers, names, {f: i for i, f in enumerate(obj["files"])})

    gv, ge = R29.load_glove()
    rowmap = {}
    for i, w in enumerate(gv[1:]):
        rowmap.setdefault(str(w), i)
    vectors = {"glove": (rowmap, np.asarray(ge[1:], dtype=np.float32))}
    all_texts = [x[c] for its in sets.values() for x in its for c in CONDS]
    vocab = RF.vocabulary(all_texts)
    idf = RF.wikitext_idf(vocab, a.out / "clarify_wikitext103_df.json")
    # exp-036 `rung_features`'s formulas, but one column order for every condition: count rows tie
    # often, and with per-condition columns identical rows (N vs P1 on swap_exact) got different
    # float sums and so different tie-breaking among neighbours
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(lowercase=True, vocabulary=vocab, dtype=np.float32)
    w = np.array([idf[t] for t in vocab], dtype=np.float32)
    row, vecs = vectors["glove"]
    gm = np.zeros((len(vocab), vecs.shape[1]), dtype=np.float32)
    hit = np.array([row.get(t, -1) for t in vocab])
    gm[hit >= 0] = vecs[hit[hit >= 0]]
    res_checks = {"glove_vocab_coverage": float((hit >= 0).mean())}

    def lexical(texts: list[str]) -> dict[str, torch.Tensor]:
        x = cv.transform(texts).toarray()
        out = {"counts": x, "glove_wt": (x * w) @ gm, "glove_mean": x @ gm}
        return {r: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for r, v in out.items()}

    res = {"vision": [], "text_text": [], "checks": res_checks}

    def run_set(tag: str, rows: list[int], s: str, conds: tuple[str, ...]) -> None:
        """Every rung x ViT x measure: each condition vs the ViT, bootstrap contrasts. `rows`:
        positions in sets[s] (item ids repeat across SugarCrepe++ subsets, so never key by id)."""
        items = [sets[s][i] for i in rows]
        n = len(items)
        g = torch.Generator().manual_seed(0)
        resamples = [torch.arange(n)] + [torch.randint(0, n, (n,), generator=g) for _ in range(a.boot)]
        resamples = [r.to(dev) for r in resamples]
        lex = {c: lexical([x[c] for x in items]) for c in conds}
        grams = {}  # rung -> cond -> {layer: gram}
        for r in LEX:
            grams[r] = {c: {0: gram(lex[c][r], dev)} for c in conds}
        for repo in LLMS:
            f = torch.load(a.feats / f"{repo.replace('/', '__')}__{s}.pt", weights_only=False)
            assert f["ids"] == [x["id"] for x in sets[s]] and f["files"] == [x["filename"] for x in sets[s]]
            idx = torch.as_tensor(rows)
            grams[repo] = {c: {li: gram(f[c][li][idx], dev) for li in f["layers"]} for c in conds}
        for t in ("dino", "clip"):
            layers, vnames, vpos = vit[t]
            vidx = torch.as_tensor([vpos[x["filename"]] for x in items])
            vg = [gram(L[vidx], dev) for L in layers]
            for m in MEASURES:
                for rung in grams:
                    if rung in LLMS:  # exp-033's cell, chosen on the mean over P1, P2, N, S
                        b = boot[(s, rung, t, m)]
                        li, vi = b["text_layer"], vnames.index(b["vit_layer"])
                    else:  # same rule for the new rungs: ViT layer by the mean over conditions
                        li = 0
                        full = resamples[0]
                        mean = [np.mean([score(m, grams[rung][c][0], vg[v], full) for c in conds])
                                for v in range(len(vg))]  # fmt: skip
                        vi = int(np.argmax(mean))
                    vals = {c: np.array([score(m, grams[rung][c][li], vg[vi], r) for r in resamples]) for c in conds}
                    rec = {"tag": tag, "set": s, "n": n, "rung": rung, "target": t, "measure": m,
                           "text_layer": li, "vit_layer": vnames[vi],
                           "value": {c: float(vals[c][0]) for c in conds}}  # fmt: skip
                    for x, y in (("P1", "P2"), ("P1", "N"), ("P2", "N"), ("P1", "S"), ("N", "S")):
                        if x in conds and y in conds:
                            rec[f"{x}-{y}"] = contrast(vals[x], vals[y])
                    if tag == "full" and rung in LLMS:
                        ref = boot[(s, rung, t, m)]["value"]
                        rec["check_vs_exp033"] = max(abs(rec["value"][c] - ref[c]) for c in conds)
                    res["vision"].append(rec)
            print(f"[{time.time() - t0:6.0f}s] {tag} {s} {t}", flush=True)
        if tag != "full":
            return
        # text-text: P1 of representation a vs condition C of representation b (no ViT involved);
        # LLM layer: its k10 cell against DINOv2
        full = resamples[0]
        lay = {r: 0 for r in LEX}
        lay.update({r: boot[(s, r, "dino", "k10")]["text_layer"] for r in LLMS})
        for ra in grams:
            for rb in grams:
                for c in ("P1", "P2", "N", "S"):
                    if c != "P2" and ra != rb and c != "P1":
                        continue
                    ga, gb = grams[ra]["P1"][lay[ra]], grams[rb][c][lay[rb]]
                    res["text_text"].append({"set": s, "a": ra, "b": rb, "cond_b": c,
                                             **{m: score(m, ga, gb, full) for m in MEASURES}})  # fmt: skip

    for s in SETS:
        run_set("full", list(range(len(sets[s]))), s, CONDS)
    # DiD subset: swap_exact items whose N is a rearrangement of P1's exact whitespace tokens
    sub = [i for i, x in enumerate(sets["swap_exact"]) if Counter(x["P1"].split()) == Counter(x["N"].split())]
    res["checks"]["did_subset_n"] = len(sub)
    res["checks"]["did_subset_n_case_insensitive"] = sum(
        Counter(x["P1"].lower().split()) == Counter(x["N"].lower().split()) for x in sets["swap_exact"])
    run_set("did_subset", sub, "swap_exact", ("P1", "N", "S"))
    (a.out / "clarify.json").write_text(json.dumps(res, indent=1))
    write_md(a.out, res)
    print(f"done in {time.time() - t0:.0f}s")


def write_md(out: Path, res: dict) -> None:
    V = res["vision"]
    L = ["# exp-033 follow-up: fixed lexical ladder, P1-P2 text alignment, and the shuffle DiD", "",
         "From saved features only. Calibrated scores. Contrasts: estimate [95% CI = estimate +/- 1.96 paired-bootstrap SE, "
         "1000 resamples over images]; * = CI excludes 0. LLM cells as in exp-033 (chosen on the mean over the four "
         "conditions); lexical rungs get their ViT layer by the same rule.", ""]  # fmt: skip
    chk = [r["check_vs_exp033"] for r in V if "check_vs_exp033" in r]
    L += [f"Check: LLM values vs exp-033 `bootstrap.jsonl`, largest |difference| {max(chk):.4f} over {len(chk)} cells.", ""]
    for s in SETS:
        for m in MEASURES:
            rows = [r for r in V if r["tag"] == "full" and r["set"] == s and r["measure"] == m]
            if not rows:
                continue
            L += [f"## {s} (n = {rows[0]['n']}), {'mutual 10-NN' if m == 'k10' else 'linear CKA'}", "",
                  "| rung | ViT | A(P1) | A(P2) | A(N) | A(S) | P1 - P2 | P1 - N | P2 - N | P1 - S |",
                  "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for r in rows:
                v = r["value"]
                L.append(f"| {NAMES[r['rung']]} | {r['target']} | {v['P1']:.3f} | {v['P2']:.3f} | {v['N']:.3f} | {v['S']:.3f} | "
                         f"{fmt_ci(r['P1-P2'])} | {fmt_ci(r['P1-N'])} | {fmt_ci(r['P2-N'])} | {fmt_ci(r['P1-S'])} |")  # fmt: skip
            L.append("")
    # text-text
    T = res["text_text"]
    order = list(LEX) + list(LLMS)
    for s in SETS:
        for m in MEASURES:
            L += [f"## Text-text, {s}, {'mutual 10-NN' if m == 'k10' else 'linear CKA'}: rows = P1 in representation a, "
                  "columns = P2 in representation b", "",
                  "| a \\ b | " + " | ".join(NAMES[r] for r in order) + " |", "|---" * (len(order) + 1) + "|"]  # fmt: skip
            for ra in order:
                cells = []
                for rb in order:
                    hit = [x for x in T if x["set"] == s and x["a"] == ra and x["b"] == rb and x["cond_b"] == "P2"]
                    cells.append(f"{hit[0][m]:.3f}" if hit else "")
                L.append(f"| {NAMES[ra]} | " + " | ".join(cells) + " |")
            L += ["", "Reference, P1 in a vs P1 in b (cross-representation, same captions):", "",
                  "| a \\ b | " + " | ".join(NAMES[r] for r in order) + " |", "|---" * (len(order) + 1) + "|"]  # fmt: skip
            for ra in order:
                cells = []
                for rb in order:
                    hit = [x for x in T if x["set"] == s and x["a"] == ra and x["b"] == rb and x["cond_b"] == "P1"]
                    cells.append(f"{hit[0][m]:.3f}" if hit else "1")
                L.append(f"| {NAMES[ra]} | " + " | ".join(cells) + " |")
            L += ["", "Same representation, P1 vs P2 / N / S:", "", "| rung | P1~P2 | P1~N | P1~S |", "|---|---|---|---|"]
            for r in order:
                g = {x["cond_b"]: x[m] for x in T if x["set"] == s and x["a"] == r and x["b"] == r}
                L.append(f"| {NAMES[r]} | {g['P2']:.3f} | {g['N']:.3f} | {g['S']:.3f} |")
            L.append("")
    # DiD
    D = [r for r in V if r["tag"] == "did_subset"]
    L += [f"## DiD on swap_exact items whose N has exactly P1's whitespace tokens (n = {res['checks']['did_subset_n']}; "
          f"{res['checks']['did_subset_n_case_insensitive']} if case is ignored)", "",
          "Coupling S(N) := S(P1), so A(S(P1)) - A(S(N)) = 0 and DiD = A(P1) - A(N). Bag-of-words rungs: DiD = 0 by construction.", "",
          "| rung | ViT | measure | A(P1) | A(N) | A(S) | DiD = P1 - N | P1 - S | N - S |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in D:
        v = r["value"]
        L.append(f"| {NAMES[r['rung']]} | {r['target']} | {r['measure']} | {v['P1']:.3f} | {v['N']:.3f} | {v['S']:.3f} | "
                 f"{fmt_ci(r['P1-N'])} | {fmt_ci(r['P1-S'])} | {fmt_ci(r['N-S'])} |")  # fmt: skip
    (out / "clarify.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
