"""exp-056 (local, ~1 min per part): our score (maximum - mean of the permuted maxima) against Groger et al.'s Algorithm 2,
max(0, (maximum - tau) / (1 - tau)) with tau the ceil(.95 (B + 1))-th of the B permuted maxima and the observed one, from the
stored permutations. Parts: main (exp-036/043, B = 200, three measures), trend (exp-052, B = 200, 19 LLMs), limits (exp-055, B = 20:
only mean and SD are stored, so tau = mean + 1.645 SD).

    uv run python experiments/exp-056-groger-null/statistic.py main | trend <set> all|disjoint | limits
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R, OUT = Path("results"), Path("results/exp-056-groger-null")
sys.path[:0] = [str(ROOT / "exp-045-intervals"), str(ROOT / "exp-046-unimodal")]
import intervals as I45  # noqa: E402

VIS, SETS, FIVE = I45.VISION, I45.SETS, ["glove", "glove24", "fasttext", "wiki300", "web300"]
lines = []


def say(x=""):
    print(x)
    lines.append(x)


def both(raw: float, null) -> dict:
    null = np.asarray(null, float)
    s = np.sort(np.append(null, raw))
    tau = s[min(max(math.ceil(0.95 * len(s) - 1e-9), 1), len(s)) - 1]
    return {"ours": raw - null.mean(), "theirs": max((raw - tau) / (1 - tau), 0.0), "p": (1 + (null >= raw).sum()) / len(s), "tau": tau, "mean": null.mean(), "raw": raw}


def main_part() -> None:
    S = defaultdict(dict)  # (set, vision, measure) -> rep -> both()
    fs = [*sorted((R / "exp-036-regime-ladder").glob("rows-s*.jsonl")), R / "exp-036-regime-ladder/rows-fixed.jsonl", R / "exp-043-lexical-ladder/ladder.jsonl"]
    for f in fs:
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            s = f"{r['dataset']}/{r['set']}"
            if r.get("role", "eval") != "eval" or s not in SETS or not r.get("knn10_nullmax"):
                continue
            rep = "/".join(r["rung"].split("/")[-2:])
            for m, g in (("knn10", r["knn"]["10"]), ("knn100", r["knn"]["100"]), ("cka", r["cka"])):
                S[s, r["target"], m][rep] = both(float(np.max(g)), r[f"{m}_nullmax"])
    stored, L = json.loads((R / "exp-045-intervals/intervals.json").read_text())["contrasts"], I45.ladder(R)
    d = [abs(v["ours"] - L[f"{s}/{t}/{m}"][k]) for (s, t, m), e in S.items() for k, v in e.items() if k in L.get(f"{s}/{t}/{m}", {})]
    say(f"{sum(map(len, S.values()))} scores with all 200 permuted maxima; {len(d)} also in the paper's tables, largest difference to them {max(d):.1e}")
    say("\nAGAINST CHANCE, every vision model, their add-one p-value (smallest possible 1/201 = .005)")
    for m in ("knn10", "knn100", "cka"):
        for lab, pick in (("LLMs, intact", lambda k: k.endswith("/intact")), ("word counts", lambda k: k == "counts"), ("other word-level", lambda k: "/" not in k and k != "counts" and not k.startswith("rand")), ("LLMs, shuffled", lambda k: k.endswith("/shuf"))):
            v = [(q, k, x) for q, e in S.items() if q[2] == m for k, x in e.items() if pick(k)]
            say(f"  {m:7s}{lab:18s} n {len(v):4d}  p <= .05: {sum(x['p'] <= .05 for *_, x in v):4d}  at the minimum: {sum(x['p'] < .00498 for *_, x in v):4d}  lowest margin over tau {min(x['raw'] - x['tau'] for *_, x in v):+.4f}")
    say("\nSIZE OF THE DIFFERENCE (theirs - ours, one score)")
    for m in ("knn10", "knn100", "cka"):
        for s in SETS:
            v = [x for q, e in S.items() if q[0] == s and q[2] == m for x in e.values()]
            z = np.array([x["theirs"] - x["ours"] for x in v])
            say(f"  {m:7s}{s:12s} null mean {min(x['mean'] for x in v):.4f}..{max(x['mean'] for x in v):.4f}  tau - mean {min(x['tau'] - x['mean'] for x in v):.5f}..{max(x['tau'] - x['mean'] for x in v):.5f}  theirs - ours {z.min():+.5f}..{z.max():+.5f}")
    say("\nCONTRASTS, ten LLMs minus baseline, mean of four vision models: ours [95% interval] | theirs [95% interval]")
    res, ps = {}, {"ours": {}, "theirs": {}}
    llms = sorted(k[:-7] for k in S["coco/c1", "dinov2g", "knn10"] if k.endswith("/intact"))
    fams = [I45.family(x) for x in llms]
    for m in ("knn10", "knn100", "cka"):
        for b in (*I45.MAIN, "glove24_mean", "glove24_wt"):
            for s in SETS:
                e, k = {}, f"{s}/{m}/intact-{b}"
                for w in ("ours", "theirs"):
                    dif = [np.mean([S[s, v, m][f"{x}/intact"][w] - S[s, v, m][f"{x}/shuf" if b == "shuf" else b][w] for v in VIS]) for x in llms]
                    e[w] = I45.interval(np.array(dif), fams, stored[k]["se_image"])
                    if m == "knn10" and b in I45.MAIN:
                        ps[w][k] = e[w]["p"]
                assert abs(e["ours"]["mean"] - stored[k]["mean"]) < 2e-4, k
                res[k] = e
    H = {w: I45.holm(p) for w, p in ps.items()}
    for k, e in res.items():
        o, t = e["ours"], e["theirs"]
        star = f"  Holm p {H['ours'][k]:.3f} | {H['theirs'][k]:.3f}" if k in H["ours"] else ""
        flag = "  <-- SIGN, INTERVAL OR SIGNIFICANCE DIFFERS" if (o["mean"] > 0) != (t["mean"] > 0) or (o["lo"] > 0) != (t["lo"] > 0) or (o["hi"] < 0) != (t["hi"] < 0) or (star and (H["ours"][k] < .05) != (H["theirs"][k] < .05)) else ""
        say(f"  {k:36s} {o['mean']:+.4f} [{o['lo']:+.4f}, {o['hi']:+.4f}] {o['n_pos']:2d} | {t['mean']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}] {t['n_pos']:2d}{star}{flag}")
    say("\nLARGEST |theirs - ours| of a contrast: " + ", ".join(f"{m} {max(abs(e['ours']['mean'] - e['theirs']['mean']) for k, e in res.items() if f'/{m}/' in k):.4f}" for m in ("knn10", "knn100", "cka")))
    say("\nORDER OF THE TEN LLMs AND ALL WORD-LEVEL ROWS (Spearman, ours against theirs, lowest over sets and vision models)")
    from scipy.stats import spearmanr

    for m in ("knn10", "knn100", "cka"):
        say(f"  {m}: " + f"{min(spearmanr([x['ours'] for x in e.values()], [x['theirs'] for x in e.values()])[0] for q, e in S.items() if q[2] == m):.5f}")
    say("\nLARGER MINUS SMALLER LLM OF A FAMILY, mean of five families and four vision models: ours (families up) | theirs | uncalibrated")
    pairs = defaultdict(list)
    size = lambda x: float(x.split("-")[-1].rstrip("b").replace("1b7", "1.7").replace("7b1", "7.1")) if "bloomz" in x else float("".join(c for c in x.lower().split("-")[-1].split("_")[-1] if c.isdigit() or c == "."))  # noqa: E731
    for x in llms:
        pairs[I45.family(x)].append(x)
    for m in ("knn10", "knn100", "cka"):
        for s in SETS:
            o = []
            for w in ("ours", "theirs", "raw"):
                q = [np.mean([S[s, v, m][f"{b}/intact"][w] - S[s, v, m][f"{a}/intact"][w] for v in VIS]) for a, b in (sorted(p, key=size) for p in pairs.values())]
                o.append(f"{np.mean(q):+.4f} ({sum(z > 0 for z in q)}/5)")
            say(f"  {m:7s}{s:12s} " + " | ".join(o))


def trend_part(key: str, c: str) -> None:
    from analyze import A37, trend

    bench = json.loads((R / "exp-037-capability-panel/analysis_fixed/results.json").read_text())["bench"]
    X = R / "exp-052-word-disjoint/knn"
    stored = json.loads((R / "exp-052-word-disjoint/analysis.json").read_text())["trend"]
    G = {}
    for v in (*VIS, "dinov3h"):
        z = np.load(X / f"{key.replace('/', '_')}_{c}_{v}.npz")
        grid, null = z["grid"], z["null"]
        G[v] = {(str(q), k): both(float(grid[j, lo:hi].max()), null[:, j, lo:hi].max(1)) for q, (lo, hi) in zip(z["names"], z["spans"], strict=True) for j, k in enumerate((10, 100))}
    reps = sorted(q for q, k in G["dinov2g"] if (k == 10 and not q.endswith(("last", "mean"))) or (k == 10 and q.startswith("lexical")))
    low = sorted((G[v][q, 10]["p"], v, q, G[v][q, 10]["ours"]) for v in G for q in reps if G[v][q, 10]["p"] > .05)
    say(f"{key} {c}: not above chance at k = 10 (p > .05): {len(low)} of {len(reps) * len(G)}: " + "; ".join(f"{q.split('/')[-1]}/{v} {o:+.4f} p {p:.2f}" for p, v, q, o in low))
    for g, vs in (("mean4", VIS), ("dinov3h", ["dinov3h"])):
        for k in (10, 100):
            for b in ("hellaswag", "arc_challenge", "logiqa2", "wikitext") if g == "mean4" and k == 10 else ("hellaswag",):
                ms = sorted(q[4:] for q in reps if q.startswith("llm/") and q[4:] in bench[b])
                o = []
                for w in ("ours", "theirs", "raw"):
                    y = np.array([np.mean([G[v][f"llm/{m}", k][w] for v in vs]) for m in ms])
                    o.append(trend(y, np.array([bench[b][m] for m in ms]), np.array([A37.family(m) for m in ms])))
                st = stored.get(f"{key}|{c}|{k}|{g}|{b}")
                assert st is None or abs(st["slope"] - o[0]["slope"]) < 1e-5
                say(f"  {g:8s}k={k:<4d}{b:14s} " + " | ".join(f"{lab} {t['slope']:+.4f} [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] p {t['p']:.4f}" for lab, t in zip(("ours", "theirs", "uncalibrated"), o, strict=True)))
        say(f"  {g:8s}k=10  LLMs minus word counts: " + " | ".join(f"{w} {np.mean([G[v][q, 10][w] - G[v]['lexical/counts', 10][w] for v in vs for q in reps if q.startswith('llm/')]):+.4f}" for w in ("ours", "theirs")))


def limits_part() -> None:
    from analyze import A37

    bench = json.loads((R / "exp-037-capability-panel/analysis_fixed/results.json").read_text())["bench"]["hellaswag"]
    for s in SETS:
        S = {}
        for r in map(json.loads, (R / f"exp-055-overlap-frontier/scores/{s.replace('/', '_')}.jsonl").open()):
            if r["k"] == 10:
                tau = r["null"] + 1.645 * r["null_sd"]
                S[r["condition"], r["vision"], r["rep"]] = {"ours": r["raw"] - r["null"], "theirs": max((r["raw"] - tau) / (1 - tau), 0)}
        conds = list(dict.fromkeys(q[0] for q in S))
        for c in [q for q in conds if q == "free" or q.startswith("tau")]:
            ms = sorted({q[2][4:] for q in S if q[0] == c and q[2].startswith("llm/") and q[2][4:] in bench})
            o = []
            for w in ("ours", "theirs"):
                y = np.array([np.mean([S[c, v, f"llm/{m}"][w] for v in VIS]) for m in ms])
                n = np.mean([S[c, v, "lexical/counts"][w] for v in VIS])
                o.append(f"counts {n:.4f} LLMs {y.mean():.4f} lead {y.mean() - n:+.4f} slope {A37.slope_fe(np.array([bench[m] for m in ms]), y, np.array([A37.family(m) for m in ms])):+.4f}")
            say(f"  {s:12s}{c:10s} ours: {o[0]} | theirs: {o[1]}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    part, args = sys.argv[1], sys.argv[2:]
    {"main": main_part, "trend": trend_part, "limits": limits_part}[part](*args)
    (OUT / f"{'-'.join([part, *args]).replace('/', '_')}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
