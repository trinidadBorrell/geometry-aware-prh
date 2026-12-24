"""exp-058 (local): medians and ranges per kind of pair, contrasts with intervals, and the LLMs' layer profile.

    uv run python experiments/exp-058-unimodal-disjoint/analyze.py
Reads results/exp-058-unimodal-disjoint/scores, writes analysis.json and prints the tables. Main vision models: the four
trained without captions. Intervals: images only, 1.96 * 1.5 standard errors (exp-045's factor for shared neighbours).
"""

import json
from pathlib import Path

import numpy as np

OUT = Path("results/exp-058-unimodal-disjoint")
SETS = ("wit_orig", "coco_c1")
CONDS = ("free", "tau0")
MAIN = {f"vision/{v}" for v in ("dinov2g", "maeh", "ijepah", "augregl")}
GROUP = {"counts": "counts", "tfidf_wt": "tfidf", "counts_nofunc": "counts_nofunc", "tfidf_wt_nofunc": "tfidf_nofunc"}


def kind_of(r: str) -> str | None:
    t, name = r.split("/", 1)
    if t == "vision":
        return "vision" if r in MAIN else None
    return "llm" if t == "llm" else GROUP.get(name) or ("vectors_wt" if name.endswith("_wt") else "vectors")


def read(name: str) -> tuple[list, dict]:
    rows, arrays = [], {}
    for part in ("models", "lexical"):
        f = OUT / "scores" / f"{name}_{part}.jsonl"
        if f.exists():
            rows += [json.loads(x) for x in f.read_text().splitlines()]
            arrays |= dict(np.load(f.with_suffix(".npz")))
    return rows, arrays


def pair_kind(a: str, b: str) -> str | None:
    order = ["llm", "vectors_wt", "vectors", "tfidf", "counts", "tfidf_nofunc", "counts_nofunc", "vision"]
    ks = [kind_of(a), kind_of(b)]
    return None if None in ks else "-".join(sorted(ks, key=order.index))


def main() -> None:
    res = {}
    for s in SETS:
        rows, z = read(s)
        for c in CONDS:
            kinds, per = {}, {}
            for r in rows:
                if r["condition"] == c and (k := pair_kind(r["a"], r["b"])):
                    kinds.setdefault(k, {})[f"{r['a']}|{r['b']}"] = r["raw"] - r["null"]
                    per.setdefault(k, []).append(z[f"{c}|{r['a']}|{r['b']}"].astype(np.float64) - r["null"])
            if s == "coco_c1":
                for r in read("coco_two")[0]:
                    if r["condition"] == c:
                        kinds.setdefault(f"two-{kind_of(r['a'])}", {})[r["a"]] = r["raw"] - r["null"]
            out = {k: {"median": float(np.median(list(v.values()))), "min": min(v.values()), "max": max(v.values()), "mean": float(np.mean(list(v.values()))), "pairs": v} for k, v in kinds.items()}
            mean = {k: np.mean(v, 0) for k, v in per.items()}
            con = {}
            for a, b in (("vision-vision", "llm-vision"), ("llm-llm", "llm-vision"), ("llm-llm", "vision-vision"), ("llm-counts", "vision-vision")):
                if a in mean and b in mean:
                    d = mean[a] - mean[b]
                    h = 1.96 * 1.5 * d.std(ddof=1) / len(d) ** 0.5
                    con[f"{a} minus {b}"] = [float(d.mean()), float(d.mean() - h), float(d.mean() + h)]
            res[f"{s}|{c}"] = {"kinds": out, "contrasts": con}
            print(f"\n{s} {c}")
            for k, v in out.items():
                print(f"  {k:28s} {len(v['pairs']):3d}  median {v['median']:.3f}  [{v['min']:.3f}, {v['max']:.3f}]")
            for k, v in con.items():
                print(f"  {k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
        # layer profile: each LLM layer at its best layer of the vision model, minus the pair's chance level
        prof = {}
        for r in rows:
            if kind_of(r["a"]) == "llm" and r["b"].startswith("vision/"):
                g = z[f"grid|{r['condition']}|{r['a']}|{r['b']}"].max(1) - r["null"]
                prof.setdefault(r["b"], {}).setdefault(r["a"], {})[r["condition"]] = g.tolist()
        res[f"{s}|depth"] = prof
        for v in ("vision/dinov2g", None):
            ps = [prof[v]] if v else [prof[q] for q in sorted(MAIN) if q in prof]
            if not all(ps) or not ps:
                continue
            f = {c: np.mean([[(p[m][c][0], max(p[m][c]), int(np.argmax(p[m][c])) / (len(p[m][c]) - 1)) for m in ps[0]] for p in ps], 0) for c in CONDS}
            loss = f["free"][:, :2] - f["tau0"][:, :2]
            share = loss / f["free"][:, :2]
            print(f"  depth, {v or 'four vision models'}: " + "; ".join(f"{c} input {np.median(f[c][:, 0]):.3f} best {np.median(f[c][:, 1]):.3f} rise {np.median(f[c][:, 1] - f[c][:, 0]):.3f} at {np.median(f[c][:, 2]):.2f} [{f[c][:, 2].min():.2f}, {f[c][:, 2].max():.2f}]" for c in CONDS)
                  + f"; loss input {np.median(loss[:, 0]):.3f} ({np.median(share[:, 0]):.0%}), best {np.median(loss[:, 1]):.3f} ({np.median(share[:, 1]):.0%}); larger share at the input {int((share[:, 0] > share[:, 1]).sum())}/{len(share)}")  # fmt: skip
    (OUT / "analysis.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
