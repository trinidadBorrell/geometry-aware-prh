"""exp-055 (GPU): alignment as the lexical overlap allowed between a caption and its candidate neighbours shrinks.

Overlap J(i, j): IDF-weighted Jaccard of the captions' content-word lemmas. A condition allows the candidates with J <= tau;
every caption then draws the same number of them (`--pool`, 1,000) at random, for itself and for its image, so k / pool never
changes. Captions with fewer candidates do not count. For every tau, `free@..` scores exactly the captions that count there
with candidates drawn from all others.

    python run.py --e1 .. --exp029 .. --exp046 .. --vectors .. --prep .. --out .. [--check]
Writes per caption set: <set>.jsonl (raw maximum over layer pairs, mean maximum over random pairings), <set>.npz (coverage:
the J a caption needs to reach a full pool; shared lemmas; per-image overlaps at the best layers). `--check`: every other
caption as candidate, compared with exp-052. Skips sets that are done.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "exp-052-word-disjoint"), str(HERE)]
import common as C  # noqa: E402
from common import R36, log  # noqa: E402
from prep import doc_freq  # noqa: E402

LLMS = [*R36.CORE_LLMS, *C.EXTRA]
TAUS = {"wit/orig": [0.0], "coco/c1": [0.0], "docci/dfull": [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15],
        "wit/gfull": [0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.15, 0.20]}  # fmt: skip
K100 = {"wit/orig": [0.0], "coco/c1": [0.0], "docci/dfull": [0.03, 0.05, 0.08], "wit/gfull": [0.08, 0.10, 0.15]}
EMBED = [C.QWEN3, "Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B", "unsloth/embeddinggemma-300m", "ibm-granite/granite-embedding-english-r2",
         "ibm-granite/granite-embedding-small-english-r2"]  # their own output (exp-052, exp-054)
COVERAGE = (0.5, 0.9)  # the other IDFs are compared where they leave as many captions
MIN_COUNT = 500
HALF = torch.half if torch.cuda.is_available() else torch.float32


# ---------------------------------------------------------------- overlap


def incidence(a, key: str) -> torch.Tensor:
    z = np.load(a.prep / f"{key.replace('/', '_')}.npz")
    n = len(z["indptr"]) - 1
    used, col = np.unique(z["indices"], return_inverse=True)
    x = torch.zeros(n, len(used), device=a.device)
    x[torch.from_numpy(np.repeat(np.arange(n), np.diff(z["indptr"]))).to(a.device), torch.from_numpy(col).to(a.device)] = 1
    return x[: a.limit], used


def overlap(x: torch.Tensor, w: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """[n, n] weighted Jaccard of the rows' supports; 1 on the diagonal, 0 for two empty captions."""
    w, out = w.to(x), torch.empty(len(x), len(x), device=x.device)
    s = x @ w
    for i in range(0, len(x), chunk):
        both = (x[i : i + chunk] * w) @ x.T
        out[i : i + chunk] = both / (s[i : i + chunk, None] + s[None] - both).clamp(min=1e-9)
    return out.fill_diagonal_(1.0)


def weights(a, key: str, used: np.ndarray) -> dict[str, torch.Tensor]:
    """IDF of the set's lemmas: WikiText (main), held-out descriptions of the same source, none."""
    import pandas as pd

    z = json.loads((a.prep / "lemmas.json").read_text())
    idf = lambda n, df: torch.from_numpy(np.log((1 + n) / (1 + np.asarray(df, float)[used])) + 1).float()  # noqa: E731
    out = {"wikitext": idf(z["wikitext_n"], z["wikitext_df"])}
    ds, c = key.split("/")
    if len(TAUS[key]) > 1:
        out["none"] = torch.ones(len(used))
        f = a.e1 / "data" / f"captions_{ds}_dev.parquet"
        if f.exists():
            texts = pd.read_parquet(f, columns=[c])[c].tolist()
            own = set(C.texts_of(a.e1, key))
            texts = [t for t in texts if t not in own]
            out["heldout"] = idf(len(texts), doc_freq(texts, z["surface"], np.array(z["lemma_of"]), len(z["lemmas"])))
            log(f"{key}: IDF from {len(texts)} held-out descriptions")
        else:
            log(f"{key}: no held-out descriptions ({f})")
    return out


# ---------------------------------------------------------------- pools


def pools(allowed: torch.Tensor, m: int, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(pool [n, m]: m random allowed items per row, in random order; counts [n]: whether the row has that many).
    `keys` [n, n] in (0, 1): the same keys give nested draws across conditions."""
    top = keys.masked_fill(~allowed, -1.0).topk(m, dim=1)
    return top.indices.short(), top.values[:, -1] >= 0


def nearest(sim: torch.Tensor, pool: torch.Tensor, k: int, ties: bool) -> torch.Tensor:
    """[n, k] int16 positions in the pool of the k most similar pool items. Ties: by position, which is random."""
    s = sim.gather(1, pool.long())
    return (s.sort(dim=1, descending=True, stable=True).indices[:, :k] if ties else s.topk(k, dim=1).indices).short()


@torch.no_grad()
def score(text: torch.Tensor, pool: torch.Tensor, vis: torch.Tensor, perms: list, masks: torch.Tensor, k: int, block: int = 512) -> torch.Tensor:
    """Summed overlap [masks, 1 + perms, L, V] of text lists [L, n, k] (positions in pool [n, m]) with the k nearest pool items
    of the images. vis [V, n, n]: similarities; under a pairing p, caption i has image p[i] and the pool stays with the caption."""
    n, m = pool.shape
    L, V, P = len(text), len(vis), len(perms) + 1
    ps = torch.stack([torch.arange(n, device=pool.device), *perms])  # [P, n]
    out = torch.zeros(len(masks), P, L, V, dtype=torch.float64, device=pool.device)
    for s in range(0, n, block):
        q = pool[s : s + block].long()
        b = len(q)
        t = torch.zeros(b, L, m, dtype=HALF, device=q.device)
        t.scatter_(2, text[:, s : s + block, :k].long().transpose(0, 1), 1)
        near = vis[:, ps[:, s : s + block, None], ps[:, q]].topk(k, dim=3).indices  # [V, P, b, k]
        v = torch.zeros(b, V * P, m, dtype=HALF, device=q.device)
        v.scatter_(2, near.permute(2, 0, 1, 3).reshape(b, V * P, k), 1)
        hits = torch.bmm(t, v.transpose(1, 2)).flatten(1).float()  # [b, L * V * P]; at most k, exact in fp16
        out += (masks[:, s : s + block].to(hits) @ hits).view(-1, L, V, P).permute(0, 3, 1, 2)
    return out


@torch.no_grad()
def items(lists: torch.Tensor, pool: torch.Tensor, sim: torch.Tensor, k: int) -> torch.Tensor:
    """Per-image overlap [n] of one text list [n, k] with one vision layer."""
    near = sim.gather(1, pool.long()).topk(k, dim=1).indices
    return (lists[:, :k].long()[:, :, None] == near[:, None]).any(2).float().mean(1)


# ---------------------------------------------------------------- representations


def sources(a, key: str, texts: list[str], j: torch.Tensor):
    """(name, number of layers, function giving layer i's similarity matrix, whether it has ties)."""
    unit = lambda x: R36._dense_unit(x.float() if torch.is_tensor(x) else x).to(a.device)  # noqa: E731
    gram = lambda u: u @ u.T  # noqa: E731
    R46 = R36._module("exp046_run", C.ROOT / "exp-046-unimodal" / "run.py")
    if a.lex is None:
        a.lex = SimpleNamespace(a=SimpleNamespace(prep=a.exp046, out=a.out, exp029=a.exp029, vectors=a.vectors), five=[C.texts_of(a.e1, k) for k in C.SETS], _lex=None)
    for r, x in R46.Data.lexical(a.lex, texts).items():
        yield f"lexical/{r}", 1, lambda i, x=x: gram(unit(x)), True
    yield "lexical/overlap", 1, lambda i: j, True
    load = lambda f: torch.load(f, map_location="cpu", mmap=True, weights_only=False)  # noqa: E731
    for repo in EMBED:
        q = load(C.feature_dir(a.activations, repo, key) / "features_emb.pt")["features"][: a.limit]
        yield "qwen3emb/emb" if repo == C.QWEN3 else f"emb/{repo}", 1, lambda i, q=q: gram(unit(q[:, 0])), False
    for repo in a.llms:
        x = load(llm_file(a, repo, key))
        x = (x["features"] if isinstance(x, dict) else x)[: a.limit]
        assert len(x) == len(texts), (repo, key, x.shape)
        yield f"llm/{repo}", x.shape[1], lambda i, x=x: gram(unit(x[:, i])), False


def llm_file(a, repo: str, key: str) -> Path:
    if key == "coco/c1":
        return a.activations / repo.replace("/", "__") / "coco_eval_5captions" / "features_c0.pt"
    return C.feature_dir(a.activations, repo, key) / "features.pt"


def vision(a, v: str, key: str) -> torch.Tensor:
    xs = C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0]
    out = torch.empty(len(xs), len(xs[0]), len(xs[0]), device=a.device)
    for i, x in enumerate(xs):
        u = x.to(a.device)
        out[i] = u @ u.T
    return out


def missing_files(a) -> list[str]:
    fs = [llm_file(a, r, k) for r in a.llms for k in a.sets] + [C.feature_dir(a.activations, r, k) / "features_emb.pt" for r in EMBED for k in a.sets]
    index = C.vision_index(a.e1, a.activations)
    fs += [Path(index[f"{v}/{k.split('/')[0]}_eval"]) for v in a.vision for k in a.sets]
    return [str(f) for f in fs if not f.exists()]


# ---------------------------------------------------------------- one caption set


def conditions(a, key: str, x: torch.Tensor, used: np.ndarray) -> tuple[dict, dict, torch.Tensor]:
    """({name: allowed [n, n] bool, CPU}, arrays for the npz, J under the main IDF)."""
    ws, m = weights(a, key, used), a.pool
    allowed, info, main = {}, {}, None
    for name, w in ws.items():
        j = overlap(x, w)
        need = j.kthvalue(m, dim=1).values  # the smallest tau that fills this caption's pool (the diagonal is 1)
        info[f"need|{name}"] = need.cpu().numpy()
        if name == "wikitext":
            main = j
            for t in a.taus or TAUS[key]:
                allowed[f"tau{t:g}"] = (j <= t).fill_diagonal_(False).cpu()
        else:
            for q in COVERAGE:
                t = float(need.sort().values[int(np.ceil(q * len(x))) - 1])
                allowed[f"{name}@{q:g}"] = (j <= t).fill_diagonal_(False).cpu()
                info[f"tau|{name}@{q:g}"] = t
    for q in COVERAGE if len(TAUS[key]) > 1 else ():  # the main IDF at the same two coverages
        t = float(np.sort(info["need|wikitext"])[int(np.ceil(q * len(x))) - 1])
        allowed[f"wikitext@{q:g}"] = (main <= t).fill_diagonal_(False).cpu()
        info[f"tau|wikitext@{q:g}"] = t
    allowed["free"] = ~torch.eye(len(x), dtype=torch.bool)
    return allowed, info, main


def run_set(a, key: str) -> None:
    t0, name = time.time(), key.replace("/", "_")
    texts, (x, used) = C.texts_of(a.e1, key, a.limit), incidence(a, key)
    n, m = len(texts), a.pool
    assert len(x) == n
    allowed, info, j = conditions(a, key, x, used)
    gen = torch.Generator(device=a.device).manual_seed(0)
    conds, pool, counts = list(allowed), {}, {}
    for d in range(a.draws):
        keys = torch.rand(n, n, device=a.device, generator=gen).clamp_(1e-7)
        for c in conds:
            pool[c, d], counts[c] = pools(allowed[c].to(a.device), m, keys)
    for c in conds:  # content lemmas a caption shares with its candidates
        cnt = [(x[s : s + 1024] @ x.T)[allowed[c][s : s + 1024].to(a.device) & counts[c][s : s + 1024, None]] for s in range(0, n, 1024)]
        cnt = torch.cat(cnt)
        cnt = cnt[torch.randint(len(cnt), (min(len(cnt), 1_000_000),), device=a.device)] if len(cnt) else cnt
        info[f"shared|{c}"] = np.percentile(cnt.cpu().numpy(), [5, 50, 95]) if len(cnt) else np.zeros(3)
        info[f"counts|{c}"] = counts[c].cpu().numpy()
        log(f"{key} {c}: {int(counts[c].sum())} captions count, allowed pairs {float(allowed[c].float().sum() / n / (n - 1)):.3f}, shared lemmas {info[f'shared|{c}']}")
    del x, allowed, keys
    conds = [c for c in conds if int(counts[c].sum()) >= min(MIN_COUNT, n // 20)]
    # (reported name, whose pools, which captions count)
    entries = [(c, c, counts[c]) for c in conds] + [(f"free@{c}", "free", counts[c]) for c in conds if c.startswith("tau") and not bool(counts[c].all())]
    wide = [c for c in conds if c == "free" or c in [f"tau{t:g}" for t in (a.taus or K100[key])]]  # also at k = 100, one draw
    runs = [(10, c, d) for c in conds for d in range(a.draws)] + [(100, c, 0) for c in wide]

    # text lists, once per run; allocated once, because joining many small tensors takes twice the memory
    reps, spans, at = list(sources(a, key, texts, j)), {}, 0
    lists = {(k, c, d): torch.empty(sum(r[1] for r in reps), n, k, dtype=torch.int16) for k, c, d in runs}
    for rep, layers, sim_of, ties in reps:
        for i in range(layers):
            s = sim_of(i)
            for k, c, d in runs:
                if k == 10 and (100, c, d) in lists:
                    continue
                near = nearest(s, pool[c, d], 100 if (100, c, d) in lists else k, ties).cpu()
                if (100, c, d) in lists:
                    lists[100, c, d][at + i] = near
                lists[10, c, d][at + i] = near[:, :10]
            del s
        spans[rep] = (at, at + layers)
        at += layers
        log(f"  lists {rep}: {time.time() - t0:.0f}s")
    del j, reps

    perms = [torch.randperm(n, generator=torch.Generator().manual_seed(s)).to(a.device) for s in range(a.perms)]
    rows = []
    for v in a.vision:
        vis = vision(a, v, key)
        for k in (10, 100):
            for c in conds:
                ds = [d for q, e, d in runs if (q, e) == (k, c)]
                es = [e for e in entries if e[1] == c]
                if not ds:
                    continue
                masks, total = torch.stack([e[2] for e in es]), 0
                for d in ds:
                    text = lists[k, c, d].to(a.device)
                    cut = [score(part, pool[c, d], vis, perms, masks, k, a.block) for part in text.split(a.layers)]
                    total = total + torch.cat(cut, 2)
                grid = (total / (masks.sum(1).double()[:, None, None, None] * k * len(ds))).cpu()  # [masks, 1 + P, L, V]
                for (label, _, ok), g in zip(es, grid, strict=True):
                    for rep, (lo, hi) in spans.items():
                        best, null = g[0, lo:hi], g[1:, lo:hi].flatten(1).max(1).values
                        t, u = divmod(int(best.argmax()), best.shape[1])
                        rows.append({"set": key, "condition": label, "vision": v, "rep": rep, "k": k, "raw": float(best.max()), "null": float(null.mean()), "null_sd": float(null.std()),
                                     "cell": [t, u], "layers": hi - lo, "counted": int(ok.sum()), "n": n, "pool": m, "draws": len(ds)})  # fmt: skip
                        if k == 10:
                            it = sum(items(lists[k, c, d][lo + t].to(a.device), pool[c, d], vis[u], k) for d in ds) / len(ds)
                            info[f"items|{label}|{v}|{rep}"] = it.half().cpu().numpy()
        say = lambda c: ", ".join(f"{r['rep'].split('/')[-1]} {r['raw'] - r['null']:.3f}" for r in rows if r["vision"] == v and r["condition"] == c and r["k"] == 10 and r["rep"] in ("lexical/counts", "lexical/overlap", "llm/Qwen/Qwen2.5-7B"))  # noqa: B023, E731
        log(f"{key} {v}: {conds[0]}: {say(conds[0])}; free: {say('free')}; {time.time() - t0:.0f}s, GPU {torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.0f} GiB")
        del vis
    np.savez_compressed(a.out / f"{name}.npz", **info)
    tmp = a.out / f"{name}.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(a.out / f"{name}.jsonl")


# ---------------------------------------------------------------- check


def check(a) -> bool:
    """Every other caption as candidate: exp-052's stored `all` scores (50 pairings there, 20 here)."""
    ok = True
    for key in a.sets:
        texts = C.texts_of(a.e1, key)
        n = len(texts)
        every = torch.arange(n, device=a.device).expand(n, n)[~torch.eye(n, dtype=torch.bool, device=a.device)].view(n, n - 1).short()
        sel = SimpleNamespace(**{**vars(a), "llms": ["Qwen/Qwen2.5-1.5B"], "limit": None})
        lists, spans, at = [], {}, 0
        for rep, layers, sim_of, ties in sources(sel, key, texts, torch.zeros(1)):
            if rep.startswith("emb/") or (rep.startswith("lexical/") and rep[8:] not in ("counts", "tfidf_wt", "fasttext_mean")):
                continue
            lists += [nearest(sim_of(i), every, 10, ties) for i in range(layers)]
            spans[rep], at = (at, at + layers), at + layers
        a.lex = sel.lex
        perms = [torch.randperm(n, generator=torch.Generator().manual_seed(s)).to(a.device) for s in range(a.perms)]
        g = score(torch.stack(lists), every, vision(a, "dinov2g", key), perms, torch.ones(1, n, dtype=torch.bool, device=a.device), 10, 32)[0] / n / 10
        stored = {r["rep"]: r["raw"] - r["null"] for r in map(json.loads, (a.exp052 / "rows" / f"{key.replace('/', '_')}_all_dinov2g.jsonl").read_text().splitlines()) if r["k"] == 10}
        for rep, (lo, hi) in spans.items():
            mine = float(g[0, lo:hi].max() - g[1:, lo:hi].flatten(1).max(1).values.mean())
            bad = abs(mine - stored[rep]) > 0.004
            ok &= not bad
            log(f"check {key} {rep}: {mine:.4f}, exp-052 {stored[rep]:.4f}{'  CHECK' if bad else ''}")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for x in ("e1", "exp029", "exp046", "exp052", "vectors", "prep", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--sets", type=lambda s: s.split(","), default=C.SETS)
    p.add_argument("--vision", type=lambda s: s.split(","), default=C.VISION)
    p.add_argument("--llms", type=lambda s: s.split(","), default=LLMS)
    p.add_argument("--taus", type=lambda s: [float(x) for x in s.split(",")], default=None)
    p.add_argument("--pool", type=int, default=1000)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--perms", type=int, default=20)
    p.add_argument("--block", type=int, default=256, help="captions scored at a time")
    p.add_argument("--layers", type=int, default=320, help="text layers scored at a time")
    p.add_argument("--limit", type=int, default=None, help="smoke test: the first captions only")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    a.device, a.lex = "cuda" if torch.cuda.is_available() else "cpu", None
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    gone = missing_files(a)
    assert not gone, f"{len(gone)} feature files missing: {gone[:5]}"
    log(f"all feature files found: {len(a.llms)} LLMs, {len(a.vision)} vision models, {a.sets}")
    if a.check:
        assert check(a), "scores differ from exp-052"
        return
    for key in a.sets:
        if not (a.out / f"{key.replace('/', '_')}.jsonl").exists():
            run_set(a, key)


if __name__ == "__main__":
    main()
