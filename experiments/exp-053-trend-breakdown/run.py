"""exp-053 (GPU): 19 LLMs' stored features against six vision models: mutual k-NN at many k, and linear CKA.

    python run.py kn,cka --e1 .. --exp046 .. --exp052 .. --activations .. --tags .. --out ..
Rows: kn.jsonl, cka.jsonl (raw maximum over layer pairs, mean maximum of the random pairings). Resumes per set and rule.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp-052-word-disjoint"))
import common as C
from common import R36, SC, log

FRACTIONS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
RULES = {"wit/orig": ["all", "disjoint"], "coco/c1": ["all", "disjoint"], "docci/dfull": ["all", "noun", "noun10"], "wit/gfull": ["all", "noun", "noun10"]}
LLMS = [*R36.CORE_LLMS, *C.EXTRA]
CHECK = "Qwen/Qwen2.5-1.5B"  # E1 has its CKA


def sizes(n: int) -> list[int]:
    return sorted({round(f * n) for f in FRACTIONS} | {10, 100})


def usable(allowed: torch.Tensor, ks: list[int], share: float = 0.9) -> tuple[list[int], torch.Tensor]:
    """The k at which at least `share` of the captions have 10 k candidates, and those captions: [ks, n] bool."""
    c, n = allowed.sum(1), allowed.shape[0]
    ok = {k: c >= min(C.MIN_CANDIDATES * k, n - 1) for k in ks}
    keep = [k for k in ks if ok[k].float().mean() >= share]
    return keep, torch.stack([ok[k] for k in keep])


def buckets(lists: torch.Tensor, n: int, ks: list[int]) -> torch.Tensor:
    """[..., K] ordered neighbour lists -> [..., n] uint8: index of the smallest k whose neighbourhood holds the item."""
    K = lists.shape[-1]
    code = torch.bucketize(torch.arange(K, device=lists.device), torch.tensor(ks, device=lists.device), right=True).to(torch.uint8)
    out = torch.full((*lists.shape[:-1], n), len(ks), dtype=torch.uint8, device=lists.device)
    return out.scatter_(-1, lists.long(), code.expand_as(lists).contiguous())


def pack(parts: list) -> torch.Tensor:
    """torch.stack that frees the parts on the way (the lists of one rule take up to 14 GB)."""
    out = torch.empty((len(parts), *parts[0].shape), dtype=parts[0].dtype)
    for i in range(len(parts)):
        out[i], parts[i] = parts[i], None
    return out


@torch.no_grad()
def overlap(text: torch.Tensor, vis: torch.Tensor, ks: list[int], valid: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Mean mutual k-NN [ks, T, V] of text lists [T, n, K] (int16, CPU) and vision buckets [V, n, n], over the valid captions."""
    T, n, _ = text.shape
    out = torch.zeros(len(ks), T, len(vis), dtype=torch.float64, device=vis.device)
    for s in range(0, n, block):
        t = buckets(text[:, s : s + block].to(vis.device, non_blocking=True).transpose(0, 1), n, ks)  # [b, T, n]
        v = vis[:, s : s + block].permute(1, 2, 0)  # [b, n, V]
        for j in range(len(ks)):
            hits = torch.bmm((t <= j).to(DTYPE), (v <= j).to(DTYPE))  # integers up to k <= 1024: exact in fp16
            out[j] += (hits.double() * valid[j, s : s + block, None, None]).sum(0)
    return out / (valid.sum(1).double() * torch.tensor(ks, device=vis.device))[:, None, None]


@torch.no_grad()
def vision_buckets(layers: list, allowed: torch.Tensor, ks: list[int], perm: torch.Tensor | None = None) -> torch.Tensor:
    """Caption i is paired with image perm[i]; `allowed` belongs to the captions (exp-052)."""
    out = []
    for u in layers:
        u = u if perm is None else u[perm]
        out.append(buckets((u @ u.T).masked_fill_(~allowed, float("-inf")).topk(max(ks), dim=1).indices, len(u), ks))
    return torch.stack(out)


DTYPE = torch.half if torch.cuda.is_available() else torch.float32


def llm_layers(a, repo: str, key: str) -> list:
    f = C.feature_dir(a.activations, repo, key) / "features.pt"
    if key == "coco/c1":
        f = a.activations / repo.replace("/", "__") / "coco_eval_5captions" / "features_c0.pt"
    x = torch.load(f, map_location="cpu", mmap=True, weights_only=False)
    x = x["features"] if isinstance(x, dict) else x
    return [x[: a.limit, i] for i in range(x.shape[1])]


def lexical(a, texts: list[str]) -> dict:
    RF = R36._module("exp036_fixed", C.ROOT / "exp-036-regime-ladder" / "run_fixed.py")
    vocab = json.loads((a.exp046 / "wikitext103_df.json").read_text())["df"]
    f = RF.rung_features(texts, RF.wikitext_idf(list(vocab), a.exp046 / "wikitext103_df.json"), {})
    return {"lexical/counts": [f["counts"]], "lexical/tfidf_wt": [f["tfidf_wt"]]}


def stage_kn(a) -> None:
    path = a.out / "kn.jsonl"
    done = {(r["set"], r["condition"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    stored = {}
    for f in (a.exp052 / "rows").glob("*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            stored[r["set"], r["condition"], r["vision"], r["rep"], r["k"]] = r["raw"] - r["null"]
    for key, group in [(k, g) for k in a.sets for g in (RULES[k][:1], RULES[k][1:])]:  # two passes: the lists of `all` alone take 14 GB
        todo = [c for c in group if (key, c) not in done]
        if not todo:
            continue
        texts = C.texts_of(a.e1, key, a.limit)
        n, rule = len(texts), {}
        for c in todo:
            m = C.allowed_for(key, texts, c, a.tags).cuda()
            rule[c] = (m, *usable(m, sizes(n)))
            log(f"{key} {c}: k {rule[c][1]}, captions counted {rule[c][2].sum(1).tolist()}")
        lists, spans, at, t0 = {c: [] for c in todo}, {}, 0, time.time()
        sources = [*lexical(a, texts).items(), *((f"llm/{r}", None) for r in a.llms)]
        for rep, layers in sources:
            layers = layers or llm_layers(a, rep[4:], key)
            spans[rep] = (at, at + len(layers))
            at += len(layers)
            for x in layers:
                u = R36._dense_unit(x.float() if torch.is_tensor(x) else x).cuda()
                for c, (m, ks, _) in rule.items():
                    lists[c].append(C.knn_within(u, m, max(ks)).short().cpu())
            log(f"  lists {rep}: {time.time() - t0:.0f}s")
        vis, names = [], []
        for v in a.vision:
            xs = [x.cuda() for x in C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0]]
            vis += xs
            names += [v] * len(xs)
        cols = {v: [i for i, q in enumerate(names) if q == v] for v in a.vision}
        for c in todo:
            m, ks, valid = rule[c]
            text, t0 = pack(lists.pop(c)), time.time()
            grid = overlap(text, vision_buckets(vis, m, ks), ks, valid).cpu()
            gen, null = torch.Generator().manual_seed(0), []
            for _ in range(a.perms):
                p = torch.randperm(n, generator=gen).cuda()
                null.append(overlap(text, vision_buckets(vis, m, ks, p), ks, valid).cpu())
            null, rows, worst = torch.stack(null), [], 0.0
            for rep, (lo, hi) in spans.items():
                for v, cc in cols.items():
                    for j, k in enumerate(ks):
                        g, z = grid[j, lo:hi][:, cc], null[:, j, lo:hi][:, :, cc].flatten(1).max(1).values
                        r = {"set": key, "condition": c, "vision": v, "rep": rep, "k": k, "frac": k / n, "raw": float(g.max()), "null": float(z.mean()),
                             "cell": list(divmod(int(g.argmax()), len(cc))), "layers": hi - lo, "n": n, "counted": int(valid[j].sum())}  # fmt: skip
                        rows.append(r)
                        if (key, c, v, rep, k) in stored and not a.limit:
                            worst = max(worst, abs(r["raw"] - r["null"] - stored[key, c, v, rep, k]))
            C.append(path, rows)
            log(f"{key} {c}: {time.time() - t0:.0f}s, GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB, largest difference from exp-052 {worst:.4f}{'  CHECK' if worst > 0.004 else ''}")
            del text


def centred(x) -> torch.Tensor:
    """Unit rows, centred in float64, scaled so that the centred Gram has Frobenius norm 1."""
    x = SC._centred64(R36._dense_unit(x.float() if torch.is_tensor(x) else x).cuda()).float()
    g = x.T @ x if x.shape[1] < x.shape[0] else x @ x.T
    return x / g.double().norm().sqrt().float()


@torch.no_grad()
def cka_row(x: torch.Tensor, ycat: torch.Tensor, splits: list[int], perms: list) -> torch.Tensor:
    """[1 + perms, V]: ||X'Y||^2 of unit-norm centred features; caption i with image perm[i]."""
    out = []
    for p in [None, *perms]:
        z = x.T @ (ycat if p is None else ycat[p])
        out.append(torch.stack([(q * q).sum(dtype=torch.float64) for q in z.split(splits, 1)]))
    return torch.stack(out).cpu()


def stage_cka(a) -> None:
    path = a.out / "cka.jsonl"
    done = {(r["set"], r["rep"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    e1 = {}
    for f in a.e1.glob("rows-s*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            if r["rung"] == f"{CHECK}/intact":
                e1[f"{r['dataset']}/{r['set']}", r["target"]] = float(torch.tensor(r["cka"]).max() - torch.tensor(r["cka_nullmax"]).mean())
    for key in a.sets:
        reps = [r for r in [CHECK, *C.EXTRA] if (key, f"llm/{r}") not in done and r in a.llms]
        if not reps:
            continue
        ys, names = [], []
        for v in a.vision:
            xs = C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0]
            ys += [centred(x) for x in xs]
            names += [v] * len(xs)
        splits, ycat = [y.shape[1] for y in ys], torch.cat(ys, 1)
        gen = torch.Generator().manual_seed(0)
        perms = [torch.randperm(len(ycat), generator=gen).cuda() for _ in range(a.perms)]
        for repo in reps:
            t0 = time.time()
            s = torch.stack([cka_row(centred(x), ycat, splits, perms) for x in llm_layers(a, repo, key)], 1)  # [1 + perms, L, V]
            rows = []
            for v in a.vision:
                q = s[:, :, [i for i, w in enumerate(names) if w == v]].flatten(1).max(1).values
                rows.append({"set": key, "condition": "all", "vision": v, "rep": f"llm/{repo}", "raw": float(q[0]), "null": float(q[1:].mean()), "n": len(ycat)})
                if repo == CHECK and (key, v) in e1 and not a.limit:
                    d = rows[-1]["raw"] - rows[-1]["null"] - e1[key, v]
                    log(f"  E1 check {key} {v}: difference {d:+.4f}{'  CHECK' if abs(d) > 0.004 else ''}")
            C.append(path, rows)
            log(f"CKA {key} {repo}: " + ", ".join(f"{r['vision']} {r['raw'] - r['null']:.3f}" for r in rows) + f"; {time.time() - t0:.0f}s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages")
    for x in ("e1", "exp046", "exp052", "tags", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--sets", type=lambda s: s.split(","), default=C.SETS)
    p.add_argument("--vision", type=lambda s: s.split(","), default=C.VISION)
    p.add_argument("--llms", type=lambda s: s.split(","), default=LLMS)
    p.add_argument("--perms", type=int, default=20)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.stages.split(","):
        log(f"=== {s}")
        {"kn": stage_kn, "cka": stage_cka}[s](a)


if __name__ == "__main__":
    main()
