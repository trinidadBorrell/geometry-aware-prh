"""exp-046: tables of calibrated scores for the paper. Reads exp-046's own .jsonl files and the stored scores of exp-036 (E1),
exp-037 (capability panel), exp-038 (LLM pairs) and exp-045's interval rule. Writes `analysis.json` next to the rows.

    uv run python experiments/exp-046-unimodal/analyze.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT, R = Path(__file__).resolve().parent.parent, Path("results")
OUT = R / "exp-046-unimodal"
SETS = ["wit/orig", "coco/c1", "docci/dfull", "wit/gfull"]
VISION = ["dinov2g", "maeh", "ijepah", "augregl"]
VECTORS = ["glove", "glove24", "fasttext", "wiki300", "web300"]
BENCH = ["hellaswag", "arc_challenge", "logiqa2", "wikitext"]
N_PERM, N_BOOT = 10000, 2000


def module(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


I45 = module("exp045", ROOT / "exp-045-intervals/intervals.py")
A37 = module("exp037", ROOT / "exp-037-capability-panel/analyze.py")


def rows(name: str) -> list[dict]:
    return [json.loads(x) for x in (OUT / name).read_text().splitlines()]


def cal(r: dict) -> float:
    return r["raw"] - r["null"]


def summary(v) -> dict:
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": len(v), "values": v.round(5).tolist()}


def unimodal() -> dict:
    """(caption set) -> kind of pair -> scores. CLIP, trained on captions, is left out."""
    out = {}
    for s in SETS:
        g: dict[str, list] = {}
        for r in rows("pairs.jsonl"):
            if f"{r['dataset']}/{r['set']}" != s or "vision/cliph" in (r["a"], r["b"]):
                continue
            (ka, a), (kb, b) = (x.split("/", 1) for x in (r["a"], r["b"]))
            if ka == kb:
                if ka != "lexical":
                    g.setdefault(f"{ka}-{kb}", []).append(cal(r))
            elif ka == "lexical":
                kind = a if a in ("counts", "tfidf_wt") else "vectors_" + a.rsplit("_", 1)[1]
                if kb == "llm":
                    g.setdefault(f"{kind}-llm", []).append(cal(r))
                else:
                    g.setdefault(f"{kind}-vision", []).append(cal(r))
                    if b == "dinov2g":
                        g.setdefault(f"{kind}-dinov2g", []).append(cal(r))
            else:  # llm-vision
                g.setdefault("llm-vision", []).append(cal(r))
                if b == "dinov2g":
                    g.setdefault("llm-dinov2g", []).append(cal(r))
        if s != "coco/c1":  # LLMs against vision models: E1
            L = I45.ladder(R)
            for v in VISION:
                e = [x for k, x in L[f"{s}/{v}/knn10"].items() if k.endswith("/intact")]
                g.setdefault("llm-vision", []).extend(e)
                if v == "dinov2g":
                    g["llm-dinov2g"] = e
        out[s] = {k: summary(v) for k, v in g.items()}
    # PRH's 1,024 Wikipedia images: LLM pairs (exp-038), LLM-vision (exp-037), the rest exp-046; the ten main LLMs
    core = set(module("exp036_run", ROOT / "exp-036-regime-ladder/run.py").CORE_LLMS)
    f = lambda r: r["results"]["mutual_knn_k10"]["raw_score"] - r["results"]["mutual_knn_k10"]["mu0"]  # noqa: E731
    g = {"llm-llm": [f(r) for r in map(json.loads, (R / "exp-038-inter-llm/wit/reext/pairs.jsonl").read_text().splitlines()) if {r["a"], r["b"]} <= core],
         "llm-vision": [f(r) for r in map(json.loads, (R / "exp-037-capability-panel/wit/reext/calibrated_pairs.jsonl").read_text().splitlines())
                        if r["llm"] in core and "clip" not in r["lvm"]]}  # fmt: skip
    for r in rows("wit1024.jsonl"):
        (ka, a), (kb, b) = (x.split("/", 1) for x in (r["a"], r["b"]))
        if "clip" in a or "clip" in b or ka == kb == "lexical":
            continue
        kind = ka if ka == "vision" else a if a in ("counts", "tfidf_wt") else "vectors_" + a.rsplit("_", 1)[1]
        g.setdefault(f"{kind}-vision", []).append(cal(r))
    out["wit1024"] = {k: summary(v) for k, v in g.items()}
    return out


def captions() -> dict:
    """Two people's captions of the same COCO images, and each of the five caption sets."""
    D = rows("captions.jsonl")
    two, same, sets = {}, {}, {}
    for r in D:
        if r["a"] == r["b"]:
            two.setdefault(r["a"], []).append(cal(r))
            same.setdefault(r["a"], []).append(r["same_layer_raw"] - r["null"])
        else:
            sets.setdefault(f"{r['a']}|{r['b'].split('/')[1]}", {})[r["i"]] = cal(r)
    return {"two": {k: {"mean": float(np.mean(v)), "min": min(v), "max": max(v), "same_layer": float(np.mean(same[k]))} for k, v in two.items()},
            "sets": {k: [v[j] for j in range(5)] for k, v in sets.items()}}  # fmt: skip


def trend(y: np.ndarray, x: np.ndarray, fam: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    b = A37.slope_fe(x, y, fam)
    return {"slope": b, "ci": A37.ci(b, A37.boot_fe(x, y, fam, rng)), "p": A37.perm_fe(x, y, fam, rng), "n": len(x),
            "families_up": sum(bool(y[fam == f][x[fam == f].argmax()] > y[fam == f][x[fam == f].argmin()]) for f in sorted(set(fam)) if (fam == f).sum() > 1),
            "families": sum((fam == f).sum() > 1 for f in set(fam)).item(), "pooled_r": float(np.corrcoef(x, y)[0, 1]), "rank_r": float(stats.spearmanr(x, y)[0]), "x": x.tolist(), "y": y.tolist(), "family": fam.tolist()}  # fmt: skip


def capability() -> dict:
    """Calibrated alignment (mean over vision models without captions) against four benchmarks."""
    bench = json.loads((R / "exp-037-capability-panel/analysis_fixed/results.json").read_text())["bench"]
    L, Y = I45.ladder(R), {}
    short = {m.split("/")[1]: m for m in bench["hellaswag"]}
    for s in SETS:
        Y[s] = {short[k[:-7]]: np.mean([L[f"{s}/{v}/knn10"][k] for v in VISION]) for k in L[f"{s}/dinov2g/knn10"] if k.endswith("/intact")}
    extra: dict[str, list] = {}
    for r in rows("panel.jsonl"):
        if r["b"].split("/")[1] in VISION:
            extra.setdefault(r["a"][4:], []).append(cal(r))
    Y["coco/c1 (19)"] = Y["coco/c1"] | {k: np.mean(v) for k, v in extra.items()}
    for ds in ("wit", "coco"):
        g: dict[str, list] = {}
        for r in map(json.loads, (R / f"exp-037-capability-panel/{ds}/reext/calibrated_pairs.jsonl").read_text().splitlines()):
            if "clip" not in r["lvm"]:
                m = r["results"]["mutual_knn_k10"]
                g.setdefault(r["llm"], []).append(m["raw_score"] - m["mu0"])
        Y[f"{ds}1024"] = {k: np.mean(v) for k, v in g.items()}
    out = {}
    for s, y in Y.items():
        for b in BENCH:
            ms = sorted(m for m in y if m in bench[b])
            out[f"{s}|{b}"] = trend(np.array([y[m] for m in ms]), np.array([bench[b][m] for m in ms]), np.array([A37.family(m) for m in ms])) | {"llms": ms}
    return out


def capability_baselines() -> dict:
    """Word-level baselines averaged over the same vision models: TF-IDF and the median unweighted word vectors."""
    g: dict[str, dict] = {}
    for name, s in (("pairs.jsonl", None), ("wit1024.jsonl", "wit1024")):
        for r in rows(name):
            b = r["b"].split("/")[1]
            if r["a"].startswith("lexical/") and r["b"].startswith("vision/") and "clip" not in b:
                g.setdefault(s or f"{r['dataset']}/{r['set']}", {}).setdefault(r["a"][8:], []).append(cal(r))
    g["coco/c1 (19)"] = g["coco/c1"]
    return {s: {"tfidf": float(np.mean(v["tfidf_wt"])), "vectors": float(np.median([np.mean(v[f"{n}_mean"]) for n in VECTORS]))} for s, v in g.items()}


def vectors_contrast() -> dict:
    """LLMs minus the median of five sets of word vectors, per vision model; interval over LLM families only."""
    L, out = I45.ladder(R), {}
    lex = {(f"{r['dataset']}/{r['set']}", r["b"].split("/")[1], r["a"][8:]): cal(r) for r in rows("pairs.jsonl") if r["a"].startswith("lexical/") and r["b"].startswith("vision/")}
    for s in SETS:
        llms = sorted(k[:-7] for k in L[f"{s}/dinov2g/knn10"] if k.endswith("/intact"))
        for w in ("mean", "wt"):
            for cond in ("intact", "shuf"):
                d = [np.mean([L[f"{s}/{v}/knn10"][f"{x}/{cond}"] - np.median([lex[s, v, f"{n}_{w}"] for n in VECTORS]) for v in VISION]) for x in llms]
                out[f"{s}/{cond}-vectors_{w}"] = I45.interval(np.array(d), [I45.family(x) for x in llms])
            out[f"{s}/vectors_{w}"] = summary([lex[s, "dinov2g", f"{n}_{w}"] for n in VECTORS])
    return out


def disjoint() -> list[dict]:
    return [{**r, "score": cal(r)} for r in rows("disjoint.jsonl")]


def main() -> None:
    res = {"unimodal": unimodal(), "captions": captions(), "capability": capability(), "capability_baselines": capability_baselines(), "vectors": vectors_contrast(), "disjoint": disjoint()}
    (OUT / "analysis.json").write_text(json.dumps(res))
    for s, g in res["unimodal"].items():
        print(s)
        for k, v in sorted(g.items(), key=lambda t: -t[1]["median"]):
            print(f"   {k:24s} {v['median']:.3f} [{v['min']:.3f}, {v['max']:.3f}] n={v['n']}")
    print("two captions, own scores (same-layer only)")
    for k, v in res["captions"]["two"].items():
        print(f"   {k:40s} {v['mean']:.4f} [{v['min']:.4f}, {v['max']:.4f}] same layer {v['same_layer']:.4f}")
    for k, v in res["captions"]["sets"].items():
        if k.endswith("dinov2g"):
            print(f"   {k:48s}", np.round(v, 3), "range", round(max(v) - min(v), 4))
    for k, v in res["capability"].items():
        print(f"{k:28s} n={v['n']} slope {v['slope']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] p={v['p']:.4f} pooled r {v['pooled_r']:.2f}, more capable is higher in {v['families_up']} of {v['families']} families")
    for k, v in res["vectors"].items():
        print(k, {a: (round(b, 4) if not isinstance(b, list) else None) for a, b in v.items() if a in ("mean", "lo", "hi", "n_pos", "median", "min", "max")})


if __name__ == "__main__":
    main()
