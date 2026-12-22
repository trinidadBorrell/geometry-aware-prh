"""exp-054 (local): embedding models against their base models, and against size. Writes analysis.json and prints tables.

    uv run python experiments/exp-054-embedding-models/analyze.py
Reads results/exp-054-embedding-models/{a,b}/{rows/,knn/,kn.jsonl,cka.jsonl} and exp-052's rows. Differences are paired over images;
95% intervals: 1.96 x 1.5 standard errors of the per-image overlaps at each representation's best layers (exp-045).
"""

import json
from pathlib import Path

import numpy as np

R = Path("results")
OUT, X52 = R / "exp-054-embedding-models", R / "exp-052-word-disjoint"
NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]
GROUPS = {"mean4": NOCAP, **{v: [v] for v in [*NOCAP, "dinov3h", "cliph"]}}
CONDS = {"wit/orig": ["all", "disjoint"], "coco/c1": ["all", "disjoint"], "docci/dfull": ["all", "noun", "noun10"], "wit/gfull": ["all", "noun", "noun10"]}
SIZES = ("0.6B", "4B", "8B")
Q, B, G = "llm/Qwen/Qwen3-Embedding-{}@{}", "llm/Qwen/Qwen3-{}-Base@{}", "llm/ibm-granite/granite-embedding-{}@own"
CONTRASTS = {
    **{f"embedding - base, {s}, own": (Q.format(s, "own"), B.format(s, "mean")) for s in SIZES},  # primary
    **{f"embedding - base, {s}, {r}": (Q.format(s, r), B.format(s, r)) for r in ("token", "mean") for s in SIZES},
    **{f"embedding {b} - {a}": (Q.format(b, "own"), Q.format(a, "own")) for a, b in (("0.6B", "4B"), ("4B", "8B"), ("0.6B", "8B"))},
    **{f"base {b} - {a}": (B.format(b, "mean"), B.format(a, "mean")) for a, b in (("0.6B", "4B"), ("4B", "8B"), ("0.6B", "8B"))},
    "granite 149M - 47M": (G.format("english-r2"), G.format("small-english-r2")),
}


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def main() -> None:
    new = [r for d in "ab" for f in (OUT / d / "rows").glob("*.jsonl") for r in jl(f)]
    S = {(r["set"], r["condition"], r["k"], r["vision"], r["rep"]): r["raw"] - r["null"] for r in new}
    raw = {(r["set"], r["condition"], r["k"], r["vision"], r["rep"]): r["raw"] for r in new}
    old = {(r["set"], r["condition"], r["k"], r["vision"], r["rep"]): r["raw"] - r["null"] for f in (X52 / "rows").glob("*.jsonl") for r in jl(f)}
    checks = {"8B own vs exp-052": [abs(S[q] - old[(*q[:4], "qwen3emb/emb")]) for q in S if q[4] == Q.format("8B", "own") and (*q[:4], "qwen3emb/emb") in old],
              "k/n raw vs rows": [abs(r["raw"] - raw[q]) for d in "ab" for r in jl(OUT / d / "kn.jsonl") if (q := (r["set"], r["condition"], r["k"], r["vision"], r["rep"])) in raw]}  # fmt: skip
    for q, x in checks.items():
        print(f"check {q}: {len(x)} scores, largest difference {max(x, default=float('nan')):.4f}")
    cka = {(r["set"], "all", "cka", r["vision"], r["rep"]): r["raw"] - r["null"] for d in "ab" for r in jl(OUT / d / "cka.jsonl")}
    S |= cka
    reps = sorted({q[4] for q in S})
    levels, diffs = {}, {}
    for s, cs in CONDS.items():
        for c in cs:
            items, counted = {}, {}
            for d in "ab":
                for f in (OUT / d / "knn").glob(f"{s.replace('/', '_')}_{c}_*.npz"):
                    v = f.stem.rsplit("_", 1)[1]
                    with np.load(f) as z:
                        for j, k in enumerate((10, 100)):
                            counted[k] = z["counted"][j]
                            for q in z.files:
                                if q.startswith("items|") and q.endswith(f"|{k}"):
                                    items[k, v, q[6:].rsplit("|", 1)[0]] = z[q].astype(np.float64)
            for k in (10, 100, "cka"):
                for g, vs in GROUPS.items():
                    m = {r: float(np.mean([S[s, c, k, v, r] for v in vs])) for r in reps if all((s, c, k, v, r) in S for v in vs)}
                    if m:
                        levels[f"{s}|{c}|{k}|{g}"] = m
                    for name, (x, y) in CONTRASTS.items():
                        if x in m and y in m:
                            e = {"diff": m[x] - m[y], "a": m[x], "b": m[y]}
                            if k != "cka":
                                t = np.mean([items[k, v, x] - items[k, v, y] for v in vs], 0)[counted[k]]
                                h = 1.96 * 1.5 * float(t.std(ddof=1) / len(t) ** 0.5)
                                e["ci"] = [e["diff"] - h, e["diff"] + h]
                            diffs[f"{s}|{c}|{k}|{g}|{name}"] = e
    llm = {f"{s}|{c}|{k}|{g}": sorted(np.mean([old[s, c, k, v, r] for v in vs]) for r in {q[4] for q in old if q[4].startswith("llm/")} if all((s, c, k, v, r) in old for v in vs))
           for s, cs in CONDS.items() for c in cs for k in (10, 100) for g, vs in GROUPS.items()}  # fmt: skip
    (OUT / "analysis.json").write_text(json.dumps({"levels": levels, "diffs": diffs, "llms": llm}, indent=1))
    print("\nLevels, mean of four vision models, k = 10 (19 LLMs: min, median, max)")
    for s, cs in CONDS.items():
        for c in cs:
            q = f"{s}|{c}|10|mean4"
            z = llm[q]
            print(f"\n{s} {c}: LLMs {z[0]:.3f} {np.median(z):.3f} {z[-1]:.3f}" if z else f"\n{s} {c}")
            for r, x in sorted(levels.get(q, {}).items()):
                print(f"   {r[4:]:55s} {x:.4f}")
    print("\nDifferences")
    for q, e in diffs.items():
        s, c, k, g, name = q.split("|")
        if g == "mean4":
            print(f"{s:12s}{c:9s}{k:>4s} {name:32s}{e['diff']:+.4f}" + (f" [{e['ci'][0]:+.4f}, {e['ci'][1]:+.4f}]" if "ci" in e else ""))


if __name__ == "__main__":
    main()
