"""exp-052 (local): the readouts fixed in README.md, from knn.jsonl, cka.jsonl, knn/*.npz (per-image overlaps).

    uv run python experiments/exp-052-word-disjoint/analyze.py
Writes analysis.json and prints the tables.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT, R = Path(__file__).resolve().parent.parent, Path("results")
OUT = R / "exp-052-word-disjoint"
SETS = ["wit/orig", "coco/c1", "docci/ds1", "wit/gs1", "docci/dfull", "wit/gfull"]
NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]
VISION = [*NOCAP, "dinov3h", "cliph"]
VECTORS = ["glove", "glove24", "fasttext", "wiki300", "web300"]
BENCH = ["hellaswag", "arc_challenge", "logiqa2", "wikitext"]


def module(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


I45 = module("exp045", ROOT / "exp-045-intervals/intervals.py")
A37 = module("exp037", ROOT / "exp-037-capability-panel/analyze.py")
A46 = module("exp046a", ROOT / "exp-046-unimodal/analyze.py")
CORE = module("exp050p", ROOT / "exp-050-pair-anatomy/pairs.py").LLMS


def main() -> None:
    rows = [json.loads(x) for f in ("knn.jsonl", "cka.jsonl") for x in (OUT / f).read_text().splitlines()]
    S = {(r["set"], r["condition"], r["vision"], r["rep"], r.get("k", "cka")): r["raw"] - r["null"] for r in rows}
    llms = sorted({k[3][4:] for k in S if k[3].startswith("llm/")})
    res = {"levels": {}, "contrasts": {}, "trend": {}, "pairs": {}, "dinov3": {}, "change": {}}
    fam10 = [I45.family(m) for m in CORE]
    items = {}

    def item(s, c, v, rep, k):  # per-image overlap at the best layers
        if (s, c, v) not in items:
            items[s, c, v] = np.load(OUT / "knn" / f"{s.replace('/', '_')}_{c}_{v}.npz")
        return items[s, c, v][f"items|{rep}|{k}"].astype(np.float64)

    for s in SETS:
        for c in ("all", "disjoint"):
            for k in (10, 100, "cka"):
                have = [v for v in VISION if (s, c, v, "lexical/counts", k) in S or (s, c, v, "qwen3emb/emb", k) in S]
                if not have:
                    continue
                get = lambda rep, vs, s=s, c=c, k=k: float(np.mean([S[s, c, v, rep, k] for v in vs]))  # noqa: E731
                lv = {}
                for g, vs in [("mean4", NOCAP), *[(v, [v]) for v in VISION]]:
                    if not all((s, c, v, "qwen3emb/emb", k) in S for v in vs):
                        continue
                    e = {r: get(r, vs) for r in ("qwen3emb/emb", "qwen3emb/last", "qwen3emb/mean") if (s, c, vs[0], r, k) in S}
                    if (s, c, vs[0], "lexical/counts", k) in S:
                        e |= {r: get(f"lexical/{r}", vs) for r in ("counts", "tfidf_wt", *[f"{w}_{q}" for w in VECTORS for q in ("mean", "wt")])}
                        for q in ("mean", "wt"):  # median per vision model, then the mean over vision models
                            e[f"vectors_{q}"] = float(np.mean([np.median([S[s, c, v, f"lexical/{w}_{q}", k] for w in VECTORS]) for v in vs]))
                    e["llm"] = {m: get(f"llm/{m}", vs) for m in llms if (s, c, vs[0], f"llm/{m}", k) in S}
                    lv[g] = e
                res["levels"][f"{s}|{c}|{k}"] = lv
                for g, vs in (("mean4", NOCAP), ("dinov3h", ["dinov3h"])):
                    e = lv.get(g, {})
                    if not e.get("llm") or "counts" not in e or not all(m in e["llm"] for m in CORE):
                        continue
                    for b in ("counts", "tfidf_wt", "vectors_mean", "vectors_wt", "fasttext_mean", "fasttext_wt", "qwen3emb/emb"):
                        d, se = np.array([e["llm"][m] - e[b] for m in CORE]), None
                        if k != "cka" and not b.startswith("vectors"):
                            rb = b if "/" in b else f"lexical/{b}"
                            di = np.mean([item(s, c, v, f"llm/{m}", k) - item(s, c, v, rb, k) for m in CORE for v in vs], 0)
                            assert abs(di.mean() - d.mean()) < 0.004, (s, c, k, b, di.mean(), d.mean())
                            se = I45.image_se(di)
                        res["contrasts"][f"{s}|{c}|{k}|{g}|{b}"] = I45.interval(d, fam10, se)
    # change of the lead between all and word-disjoint captions
    for s in SETS:
        for k in (10, 100):
            if f"{s}|disjoint|{k}" in res["levels"]:
                a, b = (res["levels"][f"{s}|{c}|{k}"]["mean4"] for c in ("all", "disjoint"))
                for x in ("counts", "tfidf_wt", "vectors_mean", "vectors_wt", "fasttext_wt"):
                    d = np.array([(b["llm"][m] - b[x]) - (a["llm"][m] - a[x]) for m in CORE])
                    res["change"][f"{s}|{k}|{x}"] = I45.interval(d, fam10)
    # trend with capability, 19 LLMs, within families
    bench = json.loads((R / "exp-037-capability-panel/analysis_fixed/results.json").read_text())["bench"]
    for key, lv in res["levels"].items():
        s, c, k = key.split("|")
        for g in ("mean4", "dinov3h"):
            y = lv.get(g, {}).get("llm", {})
            if len(y) < 10 or (g == "dinov3h" and k == "cka"):
                continue
            for b in BENCH if g == "mean4" else BENCH[:1]:
                ms = sorted(m for m in y if m in bench[b])
                t = A46.trend(np.array([y[m] for m in ms]), np.array([bench[b][m] for m in ms]), np.array([A37.family(m) for m in ms]))
                res["trend"][f"{key}|{g}|{b}"] = t | {"llms": ms}
            d = [y[CORE[i + 1]] - y[CORE[i]] for i in range(0, 10, 2)]
            res["pairs"][f"{key}|{g}"] = {"larger_minus_smaller": d, "mean": float(np.mean(d)), "up": int(sum(x > 0 for x in d)),
                                          "small": float(np.mean([y[m] for m in CORE[0::2]])), "large": float(np.mean([y[m] for m in CORE[1::2]]))}  # fmt: skip
    (OUT / "analysis.json").write_text(json.dumps(res))

    print("LEVELS (mean of four vision models trained without captions)")
    for key, lv in res["levels"].items():
        for g in ("mean4", "dinov2g", "dinov3h", "cliph"):
            e = lv.get(g)
            if e:
                ten = [e["llm"][m] for m in CORE if m in e["llm"]]
                f = lambda q, e=e: f"{e[q]:.3f}" if q in e else "  -  "  # noqa: E731
                print(f"{key:22s} {g:8s} counts {f('counts')} tfidf {f('tfidf_wt')} vec {f('vectors_mean')} vec_wt {f('vectors_wt')} ft {f('fasttext_mean')} ft_wt {f('fasttext_wt')} | "
                      f"LLM10 {np.mean(ten) if ten else 0:.3f} [{min(ten, default=0):.3f},{max(ten, default=0):.3f}] | Q3E {f('qwen3emb/emb')} last {f('qwen3emb/last')} mean {f('qwen3emb/mean')}")
    print("\nCONTRASTS LLM minus")
    for key, e in res["contrasts"].items():
        print(f"{key:48s} {e['mean']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}] p={e['p']:.4f} n_pos {e['n_pos']}")
    print("\nCHANGE of lead, disjoint minus all")
    for key, e in res["change"].items():
        print(f"{key:36s} {e['mean']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}] n_pos {e['n_pos']}")
    print("\nTREND")
    for key, t in res["trend"].items():
        print(f"{key:48s} n={t['n']} slope {t['slope']:+.4f} [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] p={t['p']:.4f} up {t['families_up']}/{t['families']}")
    for key, t in res["pairs"].items():
        print(f"{key:36s} larger-smaller {t['mean']:+.4f} up {t['up']}/5  {np.round(t['larger_minus_smaller'], 4)}  {t['small']:.3f}->{t['large']:.3f}")


if __name__ == "__main__":
    main()
