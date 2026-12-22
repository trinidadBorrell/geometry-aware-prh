"""exp-055 (local): the readouts fixed in README.md.

    uv run python experiments/exp-055-overlap-frontier/analyze.py
Reads results/exp-055-overlap-frontier/scores/<set>.{jsonl,npz}; writes analysis.json and prints the tables.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT, R = Path(__file__).resolve().parent.parent, Path("results")
OUT = R / "exp-055-overlap-frontier"
SETS = ["wit/orig", "coco/c1", "docci/dfull", "wit/gfull"]
GROUPS = {"mean4": ["dinov2g", "maeh", "ijepah", "augregl"], **{v: [v] for v in ("dinov2g", "dinov3h", "ijepah", "maeh", "augregl", "cliph")}}
VECTORS = ["glove", "glove24", "fasttext", "wiki300", "web300"]
ONE = {"counts": "lexical/counts", "tfidf": "lexical/tfidf_wt", "overlap": "lexical/overlap", "fasttext_wt": "lexical/fasttext_wt", "qwen3emb": "qwen3emb/emb"}


def module(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


I45 = module("exp045", ROOT / "exp-045-intervals/intervals.py")
A53 = module("exp053a", ROOT / "exp-053-trend-breakdown/analyze.py")
CORE = module("exp050p", ROOT / "exp-050-pair-anatomy/pairs.py").LLMS


def base(c: str) -> str:
    """Whose captions count: free@tau0.02 -> tau0.02."""
    return c.removeprefix("free@")


def main() -> None:
    bench = json.loads((R / "exp-037-capability-panel/analysis_fixed/results.json").read_text())["bench"]["hellaswag"]
    fam10, res, T = [I45.family(m) for m in CORE], {"conditions": {}, "levels": {}, "contrasts": {}, "trend": {}, "change": {}, "need": {}}, None
    for s in SETS:
        f = OUT / "scores" / f"{s.replace('/', '_')}.jsonl"
        if not f.exists():
            print("missing", f)
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        z = dict(np.load(f.with_suffix(".npz")))
        S = {(r["condition"], r["vision"], r["rep"], r["k"]): r["raw"] - r["null"] for r in rows}
        n = rows[0]["n"]
        llms = sorted(m for m in {r["rep"][4:] for r in rows if r["rep"].startswith("llm/")} if m in bench)
        if T is None:
            T = A53.Trend(np.array([bench[m] for m in llms]), np.array([A53.A37.family(m) for m in llms]))
            res |= {"llms": llms, "x": T.x.tolist()}
        for q in z:
            if q.startswith("need|"):
                res["need"][f"{s}|{q[5:]}"] = np.sort(z[q].astype(float)).tolist()
        for c, k in sorted({(r["condition"], r["k"]) for r in rows}, key=lambda q: (q[1], q[0].startswith("free@"), len(q[0]), q[0])):
            ok = z[f"counts|{base(c)}"]
            cond = {"n": n, "counted": int(ok.sum()), "coverage": float(ok.mean()), "shared": z[f"shared|{c if not c.startswith('free@') else 'free'}"].tolist()}
            cond["tau"] = float(z[f"tau|{c}"]) if f"tau|{c}" in z else float(base(c)[3:]) if base(c).startswith("tau") else None
            res["conditions"][f"{s}|{c}"] = cond
            for g, vs in GROUPS.items():
                get = lambda rep, c=c, k=k, vs=vs, S=S: float(np.mean([S[c, v, rep, k] for v in vs]))  # noqa: E731
                e = {a: get(b) for a, b in ONE.items()}
                e |= {f"{w}_{q}": get(f"lexical/{w}_{q}") for w in VECTORS for q in ("mean", "wt")}
                for q in ("mean", "wt"):  # median per vision model, then the mean over vision models
                    e[f"vectors_{q}"] = float(np.mean([np.median([S[c, v, f"lexical/{w}_{q}", k] for w in VECTORS]) for v in vs]))
                e["emb"] = {r[4:]: get(r) for r in {r["rep"] for r in rows} if r.startswith("emb/")}
                e["llm"] = {m: get(f"llm/{m}") for m in llms}
                e["llm10"] = float(np.mean([e["llm"][m] for m in CORE]))
                key = f"{s}|{c}|{k}|{g}"
                res["levels"][key], res["trend"][key] = e, T(np.array([e["llm"][m] for m in llms]))
                if g not in ("mean4", "dinov3h"):
                    continue
                item = lambda rep, c=c, ok=ok, vs=vs, z=z: np.mean([z[f"items|{c}|{v}|{rep}"].astype(float)[ok] for v in vs], 0)  # noqa: E731
                for b in ("counts", "tfidf", "overlap", "vectors_mean", "vectors_wt", "fasttext_wt", "qwen3emb"):
                    se = I45.image_se(np.mean([item(f"llm/{m}") for m in CORE], 0) - item(ONE[b])) if k == 10 and b in ONE else None
                    res["contrasts"][f"{key}|{b}"] = I45.interval(np.array([e["llm"][m] - e[b] for m in CORE]), fam10, se)
            # restricted against the same captions with candidates from everywhere
            free = f"free@{c}" if (f"free@{c}", "dinov2g", "lexical/counts", k) in S else "free"
            if c.startswith("tau") and (free, "dinov2g", "lexical/counts", k) in S:
                a = {q: np.mean([S[free, v, f"llm/{q}", k] for v in GROUPS["mean4"]]) for q in llms}
                y = res["levels"][f"{s}|{c}|{k}|mean4"]["llm"]
                res["change"][f"{s}|{c}|{k}"] = T.difference(np.array([a[m] for m in llms]), np.array([y[m] for m in llms]))
    (OUT / "analysis.json").write_text(json.dumps(res))

    for k in (10, 100):
        print(f"\nk = {k}, mean of the four vision models trained without captions")
        print("set|condition            tau  cover shared |  counts tfidf  J     vec   vec_w ft_w  | LLM10 [min, max]     Q3E   | LLM-counts            LLM-tfidf             LLM-J                 | slope")
        for key, e in res["levels"].items():
            s, c, q, g = key.split("|")
            if int(q) != k or g != "mean4":
                continue
            d, t, ten = res["conditions"][f"{s}|{c}"], res["trend"][key], [e["llm"][m] for m in CORE]
            con = "  ".join("{mean:+.3f} [{lo:+.3f},{hi:+.3f}]".format(**res["contrasts"][f"{key}|{b}"]) for b in ("counts", "tfidf", "overlap"))
            print(f"{s + '|' + c:26s} {d['tau'] if d['tau'] is not None else 1:.3f} {d['coverage']:.2f} {d['shared'][1]:3.0f} | {e['counts']:.3f} {e['tfidf']:.3f} {e['overlap']:.3f} {e['vectors_mean']:.3f} {e['vectors_wt']:.3f} {e['fasttext_wt']:.3f} | "
                  f"{e['llm10']:.3f} [{min(ten):.3f}, {max(ten):.3f}] {e['qwen3emb']:.3f} | {con} | {t['slope']:+.3f} [{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}] p {t['p']:.4f}")  # fmt: skip
    print("\nslope restricted minus same captions unrestricted")
    for key, d in res["change"].items():
        print(f"{key:26s} {d['slope']:+.3f} [{d['slope_ci'][0]:+.3f},{d['slope_ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
