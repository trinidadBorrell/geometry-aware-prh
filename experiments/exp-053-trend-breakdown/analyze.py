"""exp-053 (local): capability trends by vision model, neighbourhood size, measure and candidate rule.

    uv run python experiments/exp-053-trend-breakdown/analyze.py
Reads results/exp-053-trend-breakdown/{a,a_half1,a_half2,b}/*.jsonl, exp-052's rows and cka.jsonl, E1's CKA; writes analysis.json and prints tables.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT, R = Path(__file__).resolve().parent.parent, Path("results")
OUT, X52 = R / "exp-053-trend-breakdown", R / "exp-052-word-disjoint"
NOCAP = ["dinov2g", "maeh", "ijepah", "augregl"]
VISION = ["dinov2g", "dinov3h", "ijepah", "maeh", "augregl", "cliph"]
GROUPS = {"mean4": NOCAP, "mean5": [*NOCAP, "dinov3h"], **{v: [v] for v in VISION}}
STRICT = {"wit/orig": ["disjoint"], "coco/c1": ["disjoint"], "docci/dfull": ["noun", "noun10"], "wit/gfull": ["noun", "noun10"]}
PARTS = ("a", "a_half1", "a_half2", "b")
B = 10_000


def module(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


A37 = module("exp037", ROOT / "exp-037-capability-panel/analyze.py")


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def scores() -> dict:
    """(set, rule, k or 'cka', vision, rep) -> calibrated alignment."""
    S = {}
    for f in R.glob("exp-036-regime-ladder/rows-s*.jsonl"):
        for r in jl(f):
            if r.get("role", "eval") == "eval" and r["rung"].endswith("/intact"):
                S[f"{r['dataset']}/{r['set']}", "all", "cka", r["target"], f"llm/{r['rung'][:-7]}"] = float(np.max(r["cka"]) - np.mean(r["cka_nullmax"]))
    for r in [*jl(X52 / "cka.jsonl"), *(r for d in PARTS for r in jl(OUT / d / "cka.jsonl"))]:
        S.setdefault((r["set"], "all", "cka", r["vision"], r["rep"]), r["raw"] - r["null"])
    for r in (r for d in PARTS for r in jl(OUT / d / "kn.jsonl")):
        S[r["set"], r["condition"], r["k"], r["vision"], r["rep"]] = r["raw"] - r["null"]
    for f in (X52 / "rows").glob("*.jsonl"):  # k = 10 and 100 as reported in exp-052 (200 pairings)
        for r in jl(f):
            S[r["set"], r["condition"], r["k"], r["vision"], r["rep"]] = r["raw"] - r["null"]
    return S


class Trend:
    """Within-family slopes of many score vectors on one capability axis, with shared resamples."""

    def __init__(self, x: np.ndarray, fam: np.ndarray, seed: int = 0):
        rng, self.x, self.F = np.random.default_rng(seed), x, np.array([fam == f for f in np.unique(fam)], float)
        idx = [np.where(fam == f)[0] for f in np.unique(fam)]
        self.w = np.zeros((B, len(x)))  # how often each LLM is drawn, stratified by family
        for i in idx:
            np.add.at(self.w, (np.arange(B)[:, None], rng.choice(i, (B, len(i)))), 1)
        self.w = self.w[self._sxx(self.w) > 1e-12]
        self.px = np.tile(self._dm(x[None], np.ones((1, len(x)))), (B, 1))
        for i in idx:
            self.px[:, i] = rng.permuted(self.px[:, i], axis=1)

    def _dm(self, y, w):
        n = w @ self.F.T
        return y - (((w * y) @ self.F.T) / np.maximum(n, 1)) @ self.F

    def _sxx(self, w):
        return (w * self._dm(self.x[None], w) ** 2).sum(1)

    def slope(self, y, w):
        x = self._dm(self.x[None], w)
        return (w * x * y).sum(1) / (w * x * x).sum(1)

    def __call__(self, y: np.ndarray) -> dict:
        one = np.ones((1, len(y)))
        b, d = self.slope(y, one)[0], self.slope(y, self.w)
        rel = d / ((self.w * y).sum(1) / self.w.sum(1))
        z, x = self._dm(y[None], one)[0], self._dm(self.x[None], one)[0]
        p = (np.sum(np.abs(self.px @ z) >= abs(x @ z) - 1e-15) + 1) / (B + 1)
        return {"slope": b, "ci": A37.ci(b, d), "p": float(p), "mean": float(y.mean()), "rel": float(b / y.mean()), "rel_ci": A37.ci(b / y.mean(), rel),
                "r": float(x @ z / np.sqrt((x @ x) * (z @ z))), "y": y.tolist()}  # fmt: skip

    def difference(self, a: np.ndarray, b: np.ndarray) -> dict:
        """Trend of b minus trend of a (the same LLMs drawn for both)."""
        one = np.ones((1, len(a)))
        n = self.w.sum(1)
        s = self.slope(b, self.w) - self.slope(a, self.w)
        t = self.slope(b, self.w) / ((self.w * b).sum(1) / n) - self.slope(a, self.w) / ((self.w * a).sum(1) / n)
        s0 = self.slope(b, one)[0] - self.slope(a, one)[0]
        t0 = self.slope(b, one)[0] / b.mean() - self.slope(a, one)[0] / a.mean()
        return {"slope": float(s0), "slope_ci": A37.ci(s0, s), "rel": float(t0), "rel_ci": A37.ci(t0, t)}


def main() -> None:
    S = scores()
    bench = json.loads((R / "exp-037-capability-panel/analysis_fixed/results.json").read_text())["bench"]["hellaswag"]
    llms = sorted({k[4][4:] for k in S if k[4].startswith("llm/")} & set(bench))
    fam = np.array([A37.family(m) for m in llms])
    T = Trend(np.array([bench[m] for m in llms]), fam)
    res = {"llms": llms, "x": T.x.tolist(), "family": fam.tolist(), "trend": {}, "change": {}, "levels": {}}

    def get(s, c, k, g, reps):
        try:
            return np.array([np.mean([S[s, c, k, v, r] for v in GROUPS[g]]) for r in reps])
        except KeyError:
            return None

    cells = sorted({k[:3] for k in S}, key=lambda q: (q[0], q[1], 1e9 if q[2] == "cka" else q[2]))
    for s, c, k in cells:
        for g in GROUPS:
            y = get(s, c, k, g, [f"llm/{m}" for m in llms])
            if y is None:
                continue
            res["trend"][f"{s}|{c}|{k}|{g}"] = T(y)
            e = get(s, c, k, g, ["lexical/counts", "lexical/tfidf_wt"])
            if e is not None:
                res["levels"][f"{s}|{c}|{k}|{g}"] = e.tolist()
            a = get(s, "all", k, g, [f"llm/{m}" for m in llms]) if c in STRICT[s] else None
            if a is not None:
                res["change"][f"{s}|{c}|{k}|{g}"] = T.difference(a, y)
    (OUT / "analysis.json").write_text(json.dumps(res))
    print(f"{len(llms)} LLMs, {len(T.w)} resamples")
    for q, t in res["trend"].items():
        d = res["change"].get(q)
        tail = f" | minus all: slope {d['slope']:+.3f} [{d['slope_ci'][0]:+.3f},{d['slope_ci'][1]:+.3f}] rel {d['rel']:+.2f} [{d['rel_ci'][0]:+.2f},{d['rel_ci'][1]:+.2f}]" if d else ""
        print(f"{q:32s} mean {t['mean']:.3f} slope {t['slope']:+.3f} [{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}] p {t['p']:.4f} rel {t['rel']:.2f} [{t['rel_ci'][0]:.2f},{t['rel_ci'][1]:.2f}] r {t['r']:.2f}{tail}")


if __name__ == "__main__":
    main()
