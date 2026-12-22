"""exp-045: intervals for contrasts between readers that cover images and LLM families, from stored scores only.

Interval: estimate +/- t(.975, 4 df) * sqrt((WIDEN * SE_image)^2 + SE_family^2).
SE_family: standard error of the five family means (two LLMs each). SE_image: SD over images of the per-image contrast,
averaged over LLMs and vision models first. Estimates are those of the paper (calibrated maxima). Rules: protocol, 2026-12-15.

    uv run python experiments/exp-045-intervals/intervals.py --out results/exp-045-intervals
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

SETS = ["wit/orig", "coco/c1", "docci/dfull", "wit/gfull"]
VISION = ["dinov2g", "maeh", "ijepah", "augregl"]
FAMILIES = {"bloomz": "BLOOMZ", "open_llama": "OpenLLaMA", "llama-3": "Llama-3", "qwen": "Qwen2.5", "gemma": "Gemma-2"}
KS = (10, 100)
WIDEN = 1.5
# the main table: intact LLMs minus each of these; Holm covers all 28 contrasts (k = 10)
MAIN = ("counts", "tfidf_wt", "glove_mean", "glove_wt", "fasttext_mean", "fasttext_wt", "shuf")
E1_RUNGS = ["counts", "tfidf_wt", "glove_mean", "glove_wt"]
NEW_RUNGS = ["glove24_mean", "glove24_wt", "fasttext_mean", "fasttext_wt", "rand300_mean", "rand300_wt"]


def family(llm: str) -> str:
    hits = [v for k, v in FAMILIES.items() if k in llm.lower()]
    assert len(hits) == 1, llm
    return hits[0]


def interval(per_llm: np.ndarray, fams: list[str], se_image: float | None = None, widen: float = WIDEN) -> dict:
    """per_llm: one contrast per LLM. Equal weight per family; se_image None: families only."""
    names = sorted(set(fams))
    m = np.array([np.mean([x for x, f in zip(per_llm, fams, strict=True) if f == n]) for n in names])
    df = len(names) - 1
    se_f = float(m.std(ddof=1) / len(names) ** 0.5)
    se = float(np.hypot(widen * (se_image or 0.0), se_f))
    est, t = float(m.mean()), float(stats.t.ppf(0.975, df))
    return {"mean": est, "lo": est - t * se, "hi": est + t * se, "se": se, "se_family": se_f, "se_image": se_image,
            "p": float(2 * stats.t.sf(abs(est) / se, df)), "n_pos": int((np.asarray(per_llm) > 0).sum()), "families_pos": int((m > 0).sum())}  # fmt: skip


def holm(p: dict[str, float]) -> dict[str, float]:
    out, run = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, p[k] * (len(p) - i)))
        out[k] = run
    return out


def image_se(d: np.ndarray) -> float:
    """d: [..., n] per-image contrasts; averages everything but the images first."""
    d = d.reshape(-1, d.shape[-1]).mean(0)
    return float(d.std(ddof=1) / len(d) ** 0.5)


def best(a: np.ndarray) -> np.ndarray:
    """[vision layers, n] -> per-image scores at the best layer."""
    return a[a.mean(1).argmax()]


class Items:
    """Per-image overlaps at each reader's best layers: [4 vision models, n]."""

    def __init__(self, results: Path, key: str):
        self.e1 = results / "exp-036-regime-ladder/items" / key.replace("/", "_eval/")
        self.new = {v: np.load(results / "exp-043-lexical-ladder/items" / f"{key.replace('/', '_')}_{v}.npz") for v in VISION}
        self.z = {}

    def _npz(self, name: str):
        if name not in self.z:
            self.z[name] = np.load(self.e1 / f"{name}.npz")
        return self.z[name]

    def rung(self, r: str, k: int) -> np.ndarray:
        i = KS.index(k)
        if r in E1_RUNGS:
            return np.stack([best(self._npz(r)[f"{v}__knn"][i].astype(float)) for v in VISION])
        names = [f"rand300_{j}_{r[8:]}" for j in range(5)] if r.startswith("rand300") else [r]
        return np.mean([[best(self.new[v][x][i].astype(float)) for v in VISION] for x in names], 0)

    def llm(self, llm: str, cond: str, k: int) -> np.ndarray:
        """llm: name without its organisation, as in exp-036's results.json."""
        (f,) = self.e1.glob(f"*__{llm}__intact.npz")
        z = self._npz(f.stem)
        return np.stack([z[f"{v}__knn{k}__{'I' if cond == 'intact' else 'S'}_max"].astype(float) for v in VISION])


def ladder(results: Path) -> dict:
    """(set, vision model, measure) -> {reader: calibrated score}"""
    L = json.loads((results / "exp-036-regime-ladder/analysis_fixed/results.json").read_text())["ladder"]
    for r in map(json.loads, (results / "exp-043-lexical-ladder/ladder.jsonl").read_text().splitlines()):
        for m, g in (("knn10", r["knn"]["10"]), ("knn100", r["knn"]["100"]), ("cka", r["cka"])):
            L[f"{r['dataset']}/{r['set']}/{r['target']}/{m}"][r["rung"]] = float(np.max(g) - np.mean(r[f"{m}_nullmax"]))
    return L


def main_contrasts(results: Path) -> dict:
    L, out = ladder(results), {}
    for s in SETS:
        it = Items(results, s)
        llms = sorted(k[:-7] for k in L[f"{s}/dinov2g/knn10"] if k.endswith("/intact"))
        fams = [family(x) for x in llms]
        assert len(llms) == 10 and len(set(fams)) == 5
        for m in ("knn10", "knn100", "cka"):

            def score(v, r, m=m, s=s):
                e = L[f"{s}/{v}/{m}"]
                return np.mean([e[f"rand300_{j}_{r[8:]}"] for j in range(5)]) if r.startswith("rand300") else e[r]

            k = None if m == "cka" else int(m[3:])
            own = {c: np.stack([it.llm(x, c, k) for x in llms]) for c in ("intact", "shuf")} if k else None
            for cond in ("intact", "shuf"):
                for r in [*E1_RUNGS, *NEW_RUNGS, *(["shuf"] if cond == "intact" else [])]:
                    d = np.array([np.mean([score(v, f"{x}/{cond}") - score(v, f"{x}/shuf" if r == "shuf" else r) for v in VISION]) for x in llms])
                    se = None
                    if k:
                        di = own[cond] - (own["shuf"] if r == "shuf" else it.rung(r, k)[None])
                        assert abs(di.mean() - d.mean()) < 0.004, (s, m, cond, r, di.mean(), d.mean())  # items and scores agree up to the nulls
                        se = image_se(di)
                    out[f"{s}/{m}/{cond}-{r}"] = interval(d, fams, se)
    adj = holm({f"{s}/knn10/intact-{r}": out[f"{s}/knn10/intact-{r}"]["p"] for s in SETS for r in MAIN})
    for k, p in adj.items():
        out[k]["p_holm"] = p
    return out


def disjoint(results: Path) -> dict:
    """LLMs' lead over a reader on all captions, on word-disjoint ones, and the change."""
    X = results / "exp-040-beyond-words"
    S = {(r["dataset"], r["condition"], r["target"], r["rep"], r["k"]): r["raw"] - r["null"] for r in json.loads((X / "order.json").read_text())}
    z = np.load(X / "order_items.npz")
    llms = sorted({k[3][:-7] for k in S if k[3].endswith("/intact")})
    fams = [family(x) for x in llms]
    out = {}
    for k in KS:
        for name, vs in (("dinov2", ["dinov2g"]), ("four", VISION)):
            for r in ("glove_mean", "glove_wt", "shuf"):
                ref = lambda x, r=r: f"{x}/shuf" if r == "shuf" else r  # noqa: E731
                d, se = {}, {}
                for ds in ("coco", "wit"):
                    i = {}
                    for c in ("all", "disjoint"):
                        d[ds, c] = np.array([np.mean([S[ds, c, v, f"{x}/intact", k] - S[ds, c, v, ref(x), k] for v in vs]) for x in llms])
                        g = lambda v, rep, ds=ds, c=c, k=k: z[f"{ds}__{c}__{v}__{k}__{rep}"].astype(float)  # noqa: E731
                        i[c] = np.mean([g(v, f"{x}/intact") - g(v, ref(x)) for x in llms for v in vs], 0)
                        se[ds, c] = image_se(i[c])
                        out[f"{ds}/k{k}/{name}/{r}/{c}"] = interval(d[ds, c], fams, se[ds, c])
                    d[ds, "change"] = d[ds, "disjoint"] - d[ds, "all"]
                    se[ds, "change"] = image_se(i["disjoint"] - i["all"])
                    out[f"{ds}/k{k}/{name}/{r}/change"] = interval(d[ds, "change"], fams, se[ds, "change"])
                # the two sets have different images, but the same LLMs
                out[f"coco-wit/k{k}/{name}/{r}/change"] = interval(d["coco", "change"] - d["wit", "change"], fams, float(np.hypot(se["coco", "change"], se["wit", "change"])))
    return out


def families_only(results: Path) -> dict:
    """k/n curves (exp-044), and the fixed layer pair of protocol 5.2 (LLM at 75% depth, last stored vision layer)."""
    out, s, ns = {}, {}, {}
    for r in map(json.loads, (results / "exp-044-neighbourhood-size/rows.jsonl").read_text().splitlines()):
        key, n = f"{r['dataset']}/{r['set']}", r["n"]
        ns[key] = n
        null = r.get("nullmax") or [k / (n - 1) for k in r["ks"]]
        for k, g, b in zip(r["ks"], r["grid"], null, strict=True):
            s[key, r["target"], r["rep"], k] = float(np.max(g)) - b
    llms = sorted({k[2] for k in s if k[2].endswith("/intact")})
    fams = [family(x) for x in llms]
    for key in SETS:
        for k in sorted({x[3] for x in s if x[0] == key}):
            for r in ("counts", "glove_mean"):
                d = np.array([np.mean([s[key, v, x, k] - s[key, v, r, k] for v in VISION]) for x in llms])
                out[f"kn/{key}/{k}/{r}"] = interval(d, fams) | {"n": ns[key]}
    fx = {}
    files = [results / "exp-043-lexical-ladder/ladder.jsonl", *sorted((results / "exp-036-regime-ladder").glob("rows-*.jsonl"))]
    for x in (json.loads(y) for p in files for y in p.read_text().splitlines()):
        if x["target"] in VISION and x.get("role", "eval") == "eval":
            i = round(0.75 * (len(x["cka"]) - 1))
            fx[f"{x['dataset']}/{x['set']}", x["target"], "knn10", x["rung"]] = x["knn"]["10"][i][-1] - x["knn_mu0"]["10"]
            fx[f"{x['dataset']}/{x['set']}", x["target"], "cka", x["rung"]] = x["cka"][i][-1] - x["cka_mu0"][i][-1]
    llms = [x[:-7] for x in llms]
    for key in SETS:
        for m in ("knn10", "cka"):
            for cond in ("intact", "shuf"):
                for r in [*E1_RUNGS, *(["shuf"] if cond == "intact" else [])]:
                    d = np.array([np.mean([fx[key, v, m, f"{x}/{cond}"] - fx[key, v, m, f"{x}/shuf" if r == "shuf" else r] for v in VISION]) for x in llms])
                    out[f"{key}/{m}_fixed/{cond}-{r}"] = interval(d, fams)
    return out


def sugar(results: Path) -> dict:
    """SugarCrepe++: mean of five LLMs, one per family. Image SE: mean of the LLMs' bootstrap SEs, an upper bound for the mean."""
    X, out = results / "exp-033-meaning-reorder", {}
    C = json.loads((X / "clarify.json").read_text())["vision"]
    rows = {}
    for r in C:
        if "/" in r["rung"]:
            rows.setdefault((r["tag"], r["set"], r["target"], r["measure"]), []).append(r)
    for key, rs in rows.items():
        assert len({family(r["rung"]) for r in rs}) == len(rs) == 5, key
        for c in [c for c, v in rs[0].items() if isinstance(v, dict) and "se" in v]:
            out["/".join((*key, c))] = interval(np.array([r[c]["est"] for r in rs]), [family(r["rung"]) for r in rs], float(np.mean([r[c]["se"] for r in rs])), widen=1.0)
    # exp-042: paraphrase against the other four people's captions
    B = [r for r in json.loads((results / "exp-042-five-describers/five.json").read_text())["B_vision"] if "/" in r["rung"] and r["measure"] == "k10"]
    for s, t in sorted({(r["set"], r["target"]) for r in B}):
        rs = [r for r in B if (r["set"], r["target"]) == (s, t)]
        out[f"describers/{s}/{t}/k10/P2-O"] = interval(np.array([r["P2-O"]["est"] for r in rs]), [family(r["rung"]) for r in rs], float(np.mean([r["P2-O"]["se"] for r in rs])), widen=1.0)
    per = []
    for r in json.loads((X / "peritem.json").read_text()):
        e, (lo, hi) = r["penalty_d_and_p1"], r["ci_d_and_p1"]
        per.append({"set": r["set"], "llm": r["llm"], "target": r["target"], "est": e, "ci": [lo, hi], "ci_widened": [e - WIDEN * (e - lo), e + WIDEN * (hi - e)]})
    out["matched_displacement"] = per
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"contrasts": main_contrasts(a.results), "disjoint": disjoint(a.results), "families_only": families_only(a.results), "sugar": sugar(a.results)}
    (a.out / "intervals.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
