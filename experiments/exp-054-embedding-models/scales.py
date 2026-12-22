"""exp-054 (local): size slopes and similar-size differences of embedding models and LLMs at other k/n and under linear CKA. Writes scales.json.

    uv run python experiments/exp-054-embedding-models/scales.py
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
from compare import BANDS, EMB, LLM, NOCAP, OUT, rep, slope_weights


def main() -> None:
    sp = importlib.util.spec_from_file_location("exp053_analyze", Path(__file__).resolve().parent.parent / "exp-053-trend-breakdown/analyze.py")
    A53 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(A53)
    S = {}
    for (s, c, k, v, r), x in A53.scores().items():  # the 19 LLMs
        S.setdefault((s, c, k), {})[v, r] = x
    for f in (OUT / d / f"{n}.jsonl" for d in "ab" for n in ("kn", "cka")):
        for r in map(json.loads, f.read_text().splitlines()) if f.exists() else ():
            S.setdefault((r["set"], r["condition"], r.get("k", "cka")), {})[r["vision"], r["rep"]] = r["raw"] - r["null"]
    wl, we = slope_weights(LLM), slope_weights({f: m for f, m in EMB.items() if len(m) > 1})
    par = {m: p for q in (LLM, EMB) for f in q.values() for m, p in f.items()}
    res = {}
    for (s, c, k), p in S.items():
        y = {m: [p.get((v, rep(m)), np.nan) for v in NOCAP] for m in par}
        y = {m: float(np.mean(v)) for m, v in y.items()}
        if np.isnan(sum(y.values())):
            print("incomplete", s, c, k, [m for m, v in y.items() if np.isnan(v)][:3])
            continue
        e = {"llm": sum(x * y[m] for m, x in wl.items()), "emb": sum(x * y[m] for m, x in we.items()), "level": float(np.mean([y[m] for m in wl]))}
        e["families"] = [sum(x * y[m] for m, x in slope_weights({f: ms}).items()) for f, ms in LLM.items()]
        e["bands"] = [float(np.mean([y[m] for m in we if lo < par[m] < hi]) - np.mean([y[m] for m in wl if lo < par[m] < hi])) for lo, hi in BANDS.values()]
        e["emb scores"] = {m: y[m] for f in EMB.values() for m in f}
        res[f"{s}|{c}|{k}"] = e
    (OUT / "scales.json").write_text(json.dumps(res))
    for q, e in sorted(res.items(), key=lambda x: (x[0].split("|")[:2], x[0].split("|")[2].zfill(6))):
        print(f"{q:26s} slope LLMs {e['llm']:+.3f} [{min(e['families']):+.3f},{max(e['families']):+.3f}] emb {e['emb']:+.3f} | minus LLMs of similar size " + " ".join(f"{b:+.3f}" for b in e["bands"]) + f" | LLM level {e['level']:.3f}")


if __name__ == "__main__":
    main()
