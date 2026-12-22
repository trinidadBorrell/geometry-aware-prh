"""exp-052 stage 2 (GPU): calibrated alignment from the lists and features of `extract.py`.

- `knn`: every representation against six vision models, k = 10 and 100, for each caption set and condition (`all`
  candidates; `disjoint`, `noun`, ..: see common.CONDS; the vision model's neighbours are restricted in the same way). Score = maximum over layer pairs minus the mean of the same maximum over random pairings.
  Writes knn/<set>_<condition>_<vision>.npz (grids, nulls per text layer, per-item overlaps at the best cells),
  rows/*.jsonl, and top10/ (ten nearest neighbours at the best cells, for the pair accounting).
- `cka`: linear CKA for the pairs E1 does not have (DINOv3; Qwen3-Embedding's own output), all candidates only.
Both compare what E1 (exp-036) and exp-046 stored for the same pairs; differences go to checks.jsonl.

    python score.py knn,cka --e1 .. --exp046 .. --activations .. --lists .. --out ..
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import common as C
import numpy as np
import torch
from common import R36, SC, log


def load_lists(a, key: str, cond: str) -> dict:
    """rep -> [L, n, 100] int16 (CPU)."""
    d, out = a.lists / key.replace("/", "_"), {}
    for f in sorted(d.glob("*.pt")):
        z = torch.load(f, weights_only=True)
        if f.stem == "lexical":
            out |= {f"lexical/{r}": v[cond] for r, v in z.items() if cond in v}
        elif f.stem == "qwen3emb":
            out |= {f"qwen3emb/{r}": v[cond] for r, v in z.items() if cond in v}
        else:
            out[f"llm/{f.stem.replace('__', '/')}"] = z[cond]
    extra = a.pooling / key.replace("/", "_") / "qwen3emb.pt" if a.pooling else None
    if cond == "all" and extra and extra.exists():  # the embedding model's other poolings, every candidate only
        z = torch.load(extra, weights_only=True)
        out |= {f"qwen3emb/{r}": z[r]["all"] for r in ("last", "mean")}
    return out


def stored(a) -> dict:
    """(set, condition, vision, rep, measure) -> calibrated score of E1 and of exp-046's word-disjoint captions."""
    out = {}
    for f in [*a.e1.glob("rows-s*.jsonl"), a.e1 / "rows-fixed.jsonl"]:
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("role", "eval") != "eval" or not r.get("knn10_nullmax"):
                continue
            rep = f"llm/{r['rung'][:-7]}" if r["rung"].endswith("/intact") else f"lexical/{r['rung']}"
            for m, g in (("knn10", r["knn"]["10"]), ("knn100", r["knn"]["100"]), ("cka", r["cka"])):
                out[f"{r['dataset']}/{r['set']}", "all", r["target"], rep, m] = float(np.max(g) - np.mean(r[f"{m}_nullmax"]))
    for r in map(json.loads, (a.exp046 / "disjoint.jsonl").read_text().splitlines()):
        key = {"coco": "coco/c1", "wit": "wit/orig"}[r["dataset"]]
        out[key, "disjoint", r["target"], f"lexical/{r['rep']}", f"knn{r['k']}"] = r["raw"] - r["null"]
    return out


def check(a, st: dict, key, cond, v, rep, m, score) -> None:
    s = st.get((key, cond, v, rep, m))
    if s is None or a.limit:
        return
    C.append(a.out / f"checks-{key.replace('/', '_')}-{v}.jsonl", [{"set": key, "condition": cond, "vision": v, "rep": rep, "measure": m, "score": score, "stored": s}])
    if abs(score - s) > 0.004:
        log(f"CHECK: {key} {cond} {v} {rep} {m}: {score:.4f}, stored {s:.4f}")


@torch.no_grad()
def stage_knn(a) -> None:
    st, path = stored(a), lambda *k: a.out / "rows" / f"{'_'.join(k).replace('/', '_')}.jsonl"
    (a.out / "rows").mkdir(parents=True, exist_ok=True)
    for key in a.sets:
        for cond in [c for c in C.CONDS[key] if a.conds is None or c in a.conds]:
            todo = [v for v in a.vision if not path(key, cond, v).exists()]
            if not todo:
                continue
            reps = load_lists(a, key, cond)
            names, spans, s = list(reps), {}, 0
            for r in names:
                spans[r] = (s, s + len(reps[r]))
                s += len(reps[r])
            idx = torch.cat([reps[r] for r in names]).cuda()
            allowed = C.allowed_for(key, C.texts_of(a.e1, key, a.limit), cond, a.tags).cuda()
            valid = C.enough(allowed)
            log(f"{key} {cond}: {len(names)} representations, {len(idx)} layers, candidates min {int(allowed.sum(1).min())}, captions counted {valid.sum(1).tolist()}")
            for v in todo:
                t0 = time.time()
                vis = [x.cuda() for x in C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0]]
                res = C.score_all(idx, vis, allowed, a.perms)
                ranks = [C.ranks_of(u @ u.T, allowed) for u in vis]
                rows, items, top = [], {}, {}
                for r, (lo, hi) in spans.items():
                    for j, k in enumerate(C.KS):
                        g, nl = res["grid"][j, lo:hi], res["null"][:, j, lo:hi].max(1).values
                        t, vi = divmod(int(g.argmax()), g.shape[1])
                        rows.append({"set": key, "condition": cond, "vision": v, "rep": r, "k": k, "raw": float(g.max()), "null": float(nl.mean()),
                                     "null_sd": float(nl.std()), "cell": [t, vi], "layers": hi - lo, "n": idx.shape[1], "counted": int(valid[j].sum())})  # fmt: skip
                        items[f"{r}|{k}"] = C.overlaps(idx[lo + t], ranks[vi], k).half().cpu().numpy()
                        check(a, st, key, cond, v, r, f"knn{k}", rows[-1]["raw"] - rows[-1]["null"])
                        if k == 10:
                            top[r] = idx[lo + t, :, :10].cpu().numpy()
                vtop = torch.stack([(u @ u.T).masked_fill_(~allowed, float("-inf")).topk(10, 1).indices.short() for u in vis]).cpu().numpy()
                name = f"{key.replace('/', '_')}_{cond}_{v}.npz"
                for d in ("knn", "top10"):
                    (a.out / d).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(a.out / "knn" / name, counted=valid.cpu().numpy(), grid=res["grid"].numpy(), null=res["null"].numpy().astype(np.float32),
                                    names=np.array(names), spans=np.array(list(spans.values())), **{f"items|{q}": x for q, x in items.items()})  # fmt: skip
                np.savez_compressed(a.out / "top10" / name, vision=vtop, **top)
                C.append(path(key, cond, v), rows)
                best = {r["rep"]: r["raw"] - r["null"] for r in rows if r["k"] == 10}
                llm = [x for q, x in best.items() if q.startswith("llm/")]
                log(f"  {v}: counts {best.get('lexical/counts', 0):.4f}, TF-IDF {best.get('lexical/tfidf_wt', 0):.4f}, LLMs {np.median(llm) if llm else 0:.4f}, "
                    f"Qwen3-Embedding {best.get('qwen3emb/emb', 0):.4f}; {time.time() - t0:.0f}s, GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")  # fmt: skip
                del vis, ranks, res
                gc.collect()
                torch.cuda.empty_cache()


@torch.no_grad()
def cka_scores(layers: list, t, perms: list, chunk: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """(grid [L, Lv], null [P, L, Lv]) of linear CKA through unit centred Grams, `chunk` text layers at a time."""
    grid, null = [], []
    for s in range(0, len(layers), chunk):
        part = layers[s : s + chunk]
        g = torch.empty(len(part), t.n, t.n, device="cuda")
        for i, x in enumerate(part):
            x = R36._dense_unit(x.float() if torch.is_tensor(x) else x).cuda()
            g[i] = SC.unit_gram(SC._centred64(x) if x.shape[1] <= 8192 else x - x.double().mean(0, keepdim=True).float())
        grid.append(SC.gram_dots(g, t.grams).cpu())
        null.append(torch.stack([SC.gram_dots(g, t.grams[:, p][:, :, p]).cpu() for p in perms]))
        del g
    return torch.cat(grid), torch.cat(null, 1)


def stage_cka(a) -> None:
    st, path = stored(a), a.out / "cka.jsonl"
    have = {(r["set"], r["vision"], r["rep"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    d = None
    for key in a.sets:
        texts = C.texts_of(a.e1, key, a.limit)
        targets = {v: SC.Target.build(v, C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0], range(7), "cuda", grams=True)
                   for v in ("dinov3h", "dinov2g")}  # fmt: skip
        gen = torch.Generator().manual_seed(0)
        perms = [torch.randperm(len(texts), generator=gen).cuda() for _ in range(a.cka_perms)]

        def put(rep, layers, vs):
            for v in vs:
                if (key, v, rep) in have:
                    continue
                t0 = time.time()
                g, nl = cka_scores(layers, targets[v], perms)
                mx = nl.flatten(1).max(1).values
                r = {"set": key, "condition": "all", "vision": v, "rep": rep, "raw": float(g.max()), "null": float(mx.mean()),
                     "cell": list(divmod(int(g.argmax()), g.shape[1])), "n": len(texts)}  # fmt: skip
                C.append(path, [r])
                check(a, st, key, "all", v, rep, "cka", r["raw"] - r["null"])
                log(f"CKA {key} {v} {rep}: {r['raw'] - r['null']:.4f}, {time.time() - t0:.0f}s")

        if d is None:
            from types import SimpleNamespace

            R46 = R36._module("exp046_run", C.ROOT / "exp-046-unimodal" / "run.py")
            d = SimpleNamespace(a=SimpleNamespace(prep=a.exp046, out=a.out, exp029=a.exp029, vectors=a.vectors), five=[C.texts_of(a.e1, k, a.limit) for k in a.sets], _lex=None)
        for r, x in R46.Data.lexical(d, texts).items():
            put(f"lexical/{r}", [x], ["dinov3h", *(["dinov2g"] if r == "tfidf_wt" else [])])
        load = lambda f: torch.load(f, map_location="cpu", mmap=True, weights_only=False)  # noqa: E731
        for repo in R36.CORE_LLMS:
            f = C.feature_dir(a.activations, repo, key) / "features.pt"
            if key == "coco/c1":
                f = a.activations / repo.replace("/", "__") / "coco_eval_5captions" / "features_c0.pt"
            if (key, "dinov3h", f"llm/{repo}") in have:
                continue
            x = load(f)
            x = x["features"] if isinstance(x, dict) else x
            put(f"llm/{repo}", [x[: a.limit, i] for i in range(x.shape[1])], ["dinov3h", *(["dinov2g"] if "1.5B" in repo else [])])
        for v in [v for v in a.vision if v not in targets]:
            targets[v] = None
        q = load(C.feature_dir(a.activations, C.QWEN3, key) / "features_emb.pt")["features"]
        for v in a.vision:
            if targets[v] is None:
                targets[v] = SC.Target.build(v, C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0], range(7), "cuda", grams=True)
            put("qwen3emb/emb", [q[: a.limit, 0]], [v])
            targets[v] = None
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages")
    for x in ("e1", "exp029", "exp046", "vectors", "lists", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--sets", type=lambda s: s.split(","), default=C.SETS)
    p.add_argument("--vision", type=lambda s: s.split(","), default=C.VISION)
    p.add_argument("--tags", type=Path, required=True)
    p.add_argument("--conds", type=lambda s: s.split(","), default=None)
    p.add_argument("--pooling", type=Path, default=None, help="lists of the embedding model's other poolings")
    p.add_argument("--perms", type=int, default=50)
    p.add_argument("--cka_perms", type=int, default=20)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.stages.split(","):
        log(f"=== {s}")
        {"knn": stage_knn, "cka": stage_cka}[s](a)


if __name__ == "__main__":
    main()
