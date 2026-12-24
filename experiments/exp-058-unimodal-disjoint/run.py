"""exp-058 (GPU): alignment within and across modalities when captions may share no content word with their candidates.

Pools, lemmas and scorer of exp-055: every caption draws 1,000 candidates, 5 times, from the captions that share no content
lemma with it (`tau0`) or from all others (`free`). The images of a pair of vision models use the pools of their captions.
Every pair of representations: maximum over layer pairs minus the mean of that maximum over 200 random pairings.
`two`: one text representation of two people's captions of the same COCO images; no lemma of either caption may be shared.

    python run.py --e1 .. --exp029 .. --exp046 .. --exp055 .. --vectors .. --prep .. --two .. --out .. [--check]
Writes <set>_<part>.jsonl (one row per pair and condition) and .npz (per-image overlaps at the best layer pair;
`grid|..`: mean overlap of every layer pair).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "exp-052-word-disjoint"), str(HERE.parent / "exp-055-overlap-frontier")]
import common as C  # noqa: E402
from common import R36, log  # noqa: E402

_s = importlib.util.spec_from_file_location("exp055_run", HERE.parent / "exp-055-overlap-frontier" / "run.py")
X55 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(X55)

K = 10
CONDS = ("tau0", "free")
NOFUNC = ("counts", "tfidf_wt")  # also without function words, which the limit does not cover


# ---------------------------------------------------------------- representations: name -> (layers, layer -> similarities)


def unit(x) -> torch.Tensor:
    return R36._dense_unit(x.float() if torch.is_tensor(x) else x)


def jitter(sim: torch.Tensor, seed: int) -> torch.Tensor:
    """Breaks ties at random, differently for each representation. A shared tie rule would make two sparse representations
    pick the same candidates among equals, and so agree for no reason."""
    g = torch.Generator(device=sim.device).manual_seed(1000 + seed)
    return sim + 1e-5 * torch.rand(sim.shape, device=sim.device, generator=g)


def lexical(a, texts: list[str], tag: str = "lexical") -> dict:
    R46 = R36._module("exp046_run", C.ROOT / "exp-046-unimodal" / "run.py")
    if a.lex is None:
        five = [C.texts_of(a.e1, k) for k in a.sets]
        if a.two:
            five.append(json.loads(a.two.read_text(encoding="utf-8"))["second"])
        a.lex = SimpleNamespace(a=SimpleNamespace(prep=a.exp046, out=a.out, exp029=a.exp029, vectors=a.vectors), five=five, _lex=None)
    f = dict(R46.Data.lexical(a.lex, texts))
    bare = R46.Data.lexical(a.lex, C.without_function_words(texts))
    f |= {f"{r}_nofunc": bare[r] for r in NOFUNC}
    out = {}
    for s, (r, x) in enumerate(f.items(), 0 if tag == "lexical" else 500):  # the seed of the ties
        u = unit(x)
        out[f"{tag}/{r}"] = (1, lambda i, u=u, s=s: jitter((v := u.to(a.device)) @ v.T, s))
    return out


def llm(a, repo: str, key: str, caption: int = 0) -> tuple:
    f = X55.llm_file(a, repo, key)
    x = torch.load(f.with_name(f"features_c{caption}.pt") if caption else f, map_location="cpu", mmap=True, weights_only=False)
    x = (x["features"] if isinstance(x, dict) else x)[: a.limit]
    return x.shape[1], lambda i: (v := unit(x[:, i]).to(a.device)) @ v.T


def vision(a, v: str, key: str) -> tuple:
    xs = C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0]
    return len(xs), lambda i: (u := xs[i].to(a.device)) @ u.T


# ---------------------------------------------------------------- scores


def draw_pools(a, allowed: dict, n: int) -> dict:
    """(condition, draw) -> pool [n, m]; the same draws as exp-055."""
    gen, out = torch.Generator(device=a.device).manual_seed(0), {}
    for d in range(a.draws):
        keys = torch.rand(n, n, device=a.device, generator=gen).clamp_(1e-7)
        for c, m in allowed.items():
            out[c, d], ok = X55.pools(m, a.pool, keys)
            assert bool(ok.all()), f"{c}: {int((~ok).sum())} captions have fewer than {a.pool} candidates"
    return out


def lists_of(a, rep: tuple, pool: dict) -> dict:
    """(condition, draw) -> [L, n, K] positions in the pool."""
    layers, sim = rep
    out = {r: [] for r in pool}
    for i in range(layers):
        s = sim(i)
        for r, p in pool.items():
            out[r].append(X55.nearest(s, p, K, False))
    return {r: torch.stack(v) for r, v in out.items()}


def against(a, text: dict, rep: tuple, pool: dict, perms: list) -> dict:
    """condition -> [1 + perms, layers in `text`, layers of `rep`]: mean overlap, averaged over the draws."""
    n, (layers, sim) = len(perms[0]), rep
    ones, out = torch.ones(1, n, dtype=torch.bool, device=a.device), {}
    for s in range(0, layers, a.chunk):
        sims = torch.stack([sim(i) for i in range(s, min(s + a.chunk, layers))])
        for (c, d), p in pool.items():
            parts = [X55.score(t, p, sims, perms, ones, K, a.block)[0].cpu() for t in text[c, d].split(a.layers)]
            out.setdefault(c, {}).setdefault(s, []).append(torch.cat(parts, 1))
        del sims
    return {c: torch.cat([sum(v) for v in g.values()], 2) / (n * K * a.draws) for c, g in out.items()}


def row(g: torch.Tensor) -> dict:
    """g [1 + perms, La, Lb]"""
    null, best = g[1:].flatten(1).max(1).values, int(g[0].argmax())
    return {"raw": float(g[0].max()), "null": float(null.mean()), "null_sd": float(null.std()), "cell": list(divmod(best, g.shape[2])), "shape": list(g.shape[1:])}


def items(a, text: dict, c: str, layer: int, rep: tuple, cell: int, pool: dict) -> np.ndarray:
    s = rep[1](cell)
    return (sum(X55.items(text[c, d][layer], pool[c, d], s, K) for d in range(a.draws)) / a.draws).half().cpu().numpy()


def perms_for(a, n: int) -> list:
    return [torch.randperm(n, generator=torch.Generator().manual_seed(s)).to(a.device) for s in range(a.perms)]


def save(a, name: str, rows: list, it: dict) -> None:
    np.savez_compressed(a.out / f"{name}.npz", **it)
    tmp = a.out / f"{name}.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(a.out / f"{name}.jsonl")


def run_set(a, key: str, part: str) -> None:
    """`models`: every pair of LLMs and vision models. `lexical`: every word-level representation against those and each other."""
    t0, texts = time.time(), C.texts_of(a.e1, key, a.limit)
    n, (x, _) = len(texts), X55.incidence(a, key)
    pool = draw_pools(a, {"tau0": ((x @ x.T) == 0).fill_diagonal_(False), "free": ~torch.eye(n, dtype=torch.bool, device=a.device)}, n)
    del x
    reps = {f"llm/{r}": llm(a, r, key) for r in a.llms}
    reps = dict(sorted(reps.items(), key=lambda r: -r[1][0]))  # the deepest first: it is never the one that is re-paired
    reps |= {f"vision/{v}": vision(a, v, key) for v in a.vision}
    first = 1 if part == "models" else len(reps)
    reps |= lexical(a, texts) if part == "lexical" else {}
    lists, spans, at = [], {}, 0
    for r, rep in reps.items():
        lists.append(lists_of(a, rep, pool))
        spans[r], at = (at, at + rep[0]), at + rep[0]
    text = {c: torch.cat([q[c] for q in lists]) for c in pool}
    del lists
    log(f"{key} {part}: lists of {len(reps)} representations, {at} layers, {time.time() - t0:.0f}s")
    perms, rows, it = perms_for(a, n), [], {}
    for j, (b, rep) in enumerate(reps.items()):
        if j < first:
            continue
        before = {q: t[: spans[b][0]] for q, t in text.items()}
        for c, g in against(a, before, rep, pool, perms).items():
            for r in list(reps)[:j]:
                lo, hi = spans[r]
                z = row(g[:, lo:hi])
                rows.append({"set": key, "condition": c, "a": r, "b": b, "captions": "same", "n": n, "pool": a.pool, "draws": a.draws, "perms": a.perms, **z})
                it[f"grid|{c}|{r}|{b}"] = g[0, lo:hi].numpy().astype(np.float32)  # every layer pair
                it[f"{c}|{r}|{b}"] = items(a, text, c, lo + z["cell"][0], rep, z["cell"][1], pool)
        say = ", ".join(f"{r['condition']} {r['a'].split('/')[-1]} {r['raw'] - r['null']:.3f}" for r in rows[-1:] + rows[-1 - j : -j])
        log(f"{key} {b}: {say}; {time.time() - t0:.0f}s, GPU {torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.0f} GiB")
    save(a, f"{key.replace('/', '_')}_{part}", rows, it)


def run_two(a, part: str) -> None:
    t0, z, key = time.time(), json.loads(a.two.read_text(encoding="utf-8")), "coco/c1"
    first, second = z["first"][: a.limit], z["second"][: a.limit]
    assert [" ".join(t.split()) for t in C.texts_of(a.e1, key, a.limit)] == first
    n = len(first)
    allowed = torch.from_numpy(C.share_nothing([set(s) for s in z["lemmas"][: a.limit]])).to(a.device)
    log(f"two captions: at least {int(allowed.sum(1).min())} candidates")
    pool = draw_pools(a, {"tau0": allowed, "free": ~torch.eye(n, dtype=torch.bool, device=a.device)}, n)
    if part == "models":
        pairs = {f"llm/{r}": (llm(a, r, key), llm(a, r, key, 1)) for r in a.llms}
    else:
        one, two = lexical(a, first), lexical(a, second, "second")
        pairs = {r: (one[r], two[r.replace("lexical/", "second/")]) for r in one}
    perms, rows, it = perms_for(a, n), [], {}
    for r, (p, q) in pairs.items():
        text = lists_of(a, p, pool)
        for c, g in against(a, text, q, pool, perms).items():
            w = row(g)
            rows.append({"set": key, "condition": c, "a": r, "b": r, "captions": "1-2", "n": n, "pool": a.pool, "draws": a.draws, "perms": a.perms, **w})
            it[f"grid|{c}|{r}"] = g[0].numpy().astype(np.float32)
            it[f"{c}|{r}"] = items(a, text, c, w["cell"][0], q, w["cell"][1], pool)
        log(f"two captions {r}: " + ", ".join(f"{w['condition']} {w['raw'] - w['null']:.3f}" for w in rows[-2:]) + f"; {time.time() - t0:.0f}s")
    save(a, f"coco_two_{part}", rows, it)


# ---------------------------------------------------------------- checks


def check_vision(a) -> bool:
    """Two vision models on COCO with every other image as candidate: exp-046's stored scores."""
    ok, n = True, 5000
    every = torch.arange(n, device=a.device).expand(n, n)[~torch.eye(n, dtype=torch.bool, device=a.device)].view(n, n - 1).short()
    b = SimpleNamespace(**{**vars(a), "draws": 1, "perms": 10, "block": 32})
    pool, perms = {("all", 0): every}, perms_for(b, n)
    stored = {(r["a"], r["b"]): r["raw"] - r["null"] for r in map(json.loads, (a.exp046 / "pairs.jsonl").read_text().splitlines()) if (r["dataset"], r["set"], r.get("captions", "same")) == ("coco", "c1", "same")}
    for x, y in (("dinov2g", "maeh"), ("ijepah", "augregl")):
        text = lists_of(b, vision(b, x, "coco/c1"), pool)
        z = row(against(b, text, vision(b, y, "coco/c1"), pool, perms)["all"])
        want = stored.get((f"vision/{x}", f"vision/{y}"), stored.get((f"vision/{y}", f"vision/{x}")))
        bad = abs(z["raw"] - z["null"] - want) > 0.004
        ok &= not bad
        log(f"check {x} - {y}: {z['raw'] - z['null']:.4f}, exp-046 {want:.4f}{'  CHECK' if bad else ''}")
    return ok


def check_055(a, key: str, part: str) -> bool:
    """Text against vision: exp-055's stored scores, from the same pools."""
    name, ok, worst = key.replace("/", "_"), True, 0.0
    old = {(r["condition"], r["rep"], r["vision"]): r["raw"] - r["null"] for r in map(json.loads, (a.exp055 / f"{name}.jsonl").read_text().splitlines()) if r["k"] == K}
    for r in map(json.loads, (a.out / f"{name}_{part}.jsonl").read_text().splitlines()):
        x, v = (r["a"], r["b"]) if part == "models" else (r["b"], r["a"])
        was = old.get((r["condition"], x, v.removeprefix("vision/")))
        if v.startswith("vision/") and was is not None:
            worst = max(worst, gap := abs(r["raw"] - r["null"] - was))
            if gap > 0.004:
                ok = False
                log(f"  CHECK {r['condition']} {r['a']} {r['b']}: {r['raw'] - r['null']:.4f}, exp-055 {was:.4f}")
    log(f"check {key} {part} against exp-055: largest difference {worst:.4f}")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for x in ("e1", "exp029", "exp046", "exp055", "vectors", "prep", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--two", type=Path, default=None, help="coco_two.json (prep.py)")
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--sets", type=lambda s: [x for x in s.split(",") if x], default=["coco/c1", "wit/orig"])
    p.add_argument("--parts", type=lambda s: s.split(","), default=["models", "lexical"])
    p.add_argument("--vision", type=lambda s: s.split(","), default=C.VISION)
    p.add_argument("--llms", type=lambda s: s.split(","), default=list(R36.CORE_LLMS))
    p.add_argument("--pool", type=int, default=1000)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--chunk", type=int, default=8, help="layers of the re-paired side held at a time")
    p.add_argument("--block", type=int, default=128, help="captions scored at a time")
    p.add_argument("--layers", type=int, default=400, help="layers of the other side scored at a time")
    p.add_argument("--limit", type=int, default=None, help="smoke test: the first captions only")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    a.device, a.lex = "cuda" if torch.cuda.is_available() else "cpu", None
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    if a.check:
        assert check_vision(a), "scores differ from exp-046"
        return
    ok = True
    for part in a.parts:
        for key in a.sets:
            if not (a.out / f"{key.replace('/', '_')}_{part}.jsonl").exists():
                run_set(a, key, part)
            ok &= bool(a.limit) or check_055(a, key, part)
        if a.two and not (a.out / f"coco_two_{part}.jsonl").exists():
            run_two(a, part)
    assert ok, "scores differ from exp-055"


if __name__ == "__main__":
    main()
