"""exp-054 (GPU): text embedding models and the Qwen3 base models on the four caption sets: states, neighbour lists, linear CKA.

- `lists`: per model and readout, the 100 nearest captions of every caption under each candidate rule (exp-052's format), for exp-052's
  `score.py knn`. Files <lists>/<set>/<model>@<readout>.pt = {rule: [L, n, 100]}. Readouts:
    own    the model's documented embedding (one layer); Qwen3: last token, final layer; Granite: CLS token, final layer;
           EmbeddingGemma: token mean and two dense layers, with its document prompt; `plain`: the same without the prompt
    token  the token the model embeds with (Qwen3: last; Granite: CLS) at every layer
    mean   mean over the caption's tokens at every layer, as for the LLMs (Qwen3: without the added end token)
  `token` and `mean` get the LLMs' preparation (clamp at the 0.95 quantile over all layers, l2); `own` only l2, as documented.
  Before a model is used, its `own` output must match sentence-transformers' (cosine > .999 on 64 captions of the first set).
- Stored: `own` for every model; `mean` at every layer for the base models. <activations>/<model>/<set>/ with meta files.
- `kn`: mutual k-NN at exp-053's k/n (0.1 to 10%), from lists as deep as the largest k (<deep>), all models of a pod together; 20 pairings.
- `cka`: linear CKA (exp-053's feature-space form) of `own`, and of the base models' `mean`, with six vision models.

    python extract.py lists,kn,cka --models <repo,..> --e1 .. --tags .. --activations .. --lists <dir> --deep <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location("exp053_run", ROOT / "exp-053-trend-breakdown" / "run.py")
R53 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R53)
C, R36, log = R53.C, R53.R36, R53.log

BASE = ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base"]
QWEN = ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-8B"]
GRANITE = ["ibm-granite/granite-embedding-small-english-r2", "ibm-granite/granite-embedding-english-r2"]
GEMMA = "unsloth/embeddinggemma-300m"  # the same files (sha256) as google/embeddinggemma-300m
PROMPT = "title: none | text: "
MAX_TOKENS = 2048
END = "<|endoftext|>"


def tokens(tok, repo: str, texts: list[str]) -> list[list[int]]:
    """Qwen3: every caption ends with the end token that the embedding models read out. Others: the tokenizer's own special tokens."""
    if "Qwen3" not in repo:
        return tok(texts, truncation=True, max_length=MAX_TOKENS)["input_ids"]
    end = tok.convert_tokens_to_ids(END)
    ids = tok(texts, truncation=True, max_length=MAX_TOKENS - 1, add_special_tokens=False)["input_ids"]
    return [x if x and x[-1] == end else [*x, end] for x in ids]


def readouts(hs, last: torch.Tensor, mask: torch.Tensor, repo: str) -> dict:
    """One padded batch: hidden states (each [b, t, d]) and the final state -> {own [b, 1, d], token, mean [b, L, d]} float32."""
    qwen, m = "Qwen3" in repo, mask.clone()
    pos = (mask.shape[1] - 1 - mask.flip(1).argmax(1)) if qwen else mask.argmax(1)  # last or first real token
    rows = torch.arange(len(mask), device=mask.device)
    if qwen and mask.sum(1).min() > 1:
        m[rows, pos] = 0
    w = m.unsqueeze(-1).float()
    out = {"mean": torch.stack([(h.float() * w).sum(1) / w.sum(1) for h in hs], 1)}
    if repo == GEMMA:
        a = mask.unsqueeze(-1).float()
        return out | {"own": ((last.float() * a).sum(1) / a.sum(1))[:, None]}
    return out | {"own": last[rows, pos].float()[:, None], "token": torch.stack([h[rows, pos].float() for h in hs], 1)}


def batches(lengths: list[int], budget: int):
    return R36._module("exp020_extract", ROOT / "exp-020-lm-data-pilot" / "extract_lm.py")._batches(lengths, budget)


@torch.no_grad()
def states(model, tok, repo: str, texts: list[str], budget: int, dense=None) -> dict:
    """readout -> [n, L, d] float32 on the CPU."""
    ids, out, dev = tokens(tok, repo, texts), {}, next(model.parameters()).device
    for idx in batches([len(x) for x in ids], budget):
        b = tok.pad({"input_ids": [ids[j] for j in idx]}, return_tensors="pt").to(dev)
        h = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True)
        for r, x in readouts(h.hidden_states, h.last_hidden_state, b["attention_mask"], repo).items():
            if r == "own" and dense is not None:
                x = dense(x)
            if r not in out:
                out[r] = torch.empty(len(ids), *x.shape[1:])
            out[r][torch.from_numpy(idx.copy())] = x.cpu()
    assert all(torch.isfinite(x).all() for x in out.values())
    return out


def load(repo: str):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    big = "Qwen3" in repo  # as exp-052; the small encoders in full precision
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16 if big else torch.float32).cuda().eval()
    dense = None
    if repo == GEMMA:
        w = [load_file(hf_hub_download(repo, f"{i}_Dense/model.safetensors"))["linear.weight"].float().cuda() for i in (2, 3)]
        dense = lambda x: x @ w[0].T @ w[1].T  # noqa: E731  (no bias, identity activation)
    return model, tok, dense


@torch.no_grad()
def reference(repo: str, texts: list[str]) -> torch.Tensor:
    from sentence_transformers import SentenceTransformer

    s = SentenceTransformer(repo, model_kwargs={"torch_dtype": torch.bfloat16 if "Qwen3" in repo else torch.float32}, device="cuda")
    kw = {"prompt": PROMPT} if repo == GEMMA else {}
    x = s.encode(texts, batch_size=8, convert_to_tensor=True, **kw).float().cpu()
    del s
    free()
    return F.normalize(x, dim=-1)  # here, not in bf16, which leaves norms up to .2% off 1


def prepared(f: torch.Tensor):
    """The LLMs' preparation (exp-052 `prepare`), one layer at a time: clamp at the 0.95 quantile over all layers, then l2."""
    R26 = R36._module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
    v = float(R26.clamp_value(f, "cuda"))
    return (F.normalize(f[:, i].cuda().clamp(-v, v), dim=-1) for i in range(f.shape[1]))


def save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.rename(path)


def stored(a, repo: str, key: str, name: str) -> Path:
    """In --store if it was written there, else on the volume."""
    new = C.feature_dir(a.store or a.activations, repo, key) / f"{name}.pt"
    return new if new.exists() else C.feature_dir(a.activations, repo, key) / f"{name}.pt"


def store(a, repo: str, key: str, layers: list, name: str, pool: str) -> None:
    d, h = C.feature_dir(a.store or a.activations, repo, key), torch.stack([x.half().cpu() for x in layers], 1)
    assert torch.isfinite(h).all()
    save({"features": h, "pool": pool}, d / f"{name}.pt")
    (d / f"meta{'' if name == 'features' else '_' + name}.json").write_text(json.dumps(
        {"model": repo, "layer": "all hidden states, 0 = input embeddings" if h.shape[1] > 1 else "final", "dataset": key, "seed": None,
         "dtype": "float16", "shape": list(h.shape), "layout": "[n, layer, d], l2-normalised", "pool": pool, "made_by": "exp-054 extract.py"}, indent=1))  # fmt: skip


@torch.no_grad()
def deep_lists(layers, masks: dict, depth: dict) -> dict:
    """rule -> [L, n, depth] int16; the first 100 are exp-052's lists."""
    out = {c: [] for c in masks}
    for x in layers:
        u = R36._dense_unit(x.float()).cuda()
        for c, m in masks.items():
            out[c].append(C.knn_within(u, m, depth[c]).short().cpu())
    return {c: torch.stack(v) for c, v in out.items()}


def drop_weights(repo: str) -> None:
    """Container disk only (HF_HOME of the run script); the model is on the GPU by now."""
    p = Path("/root/hf-scratch/hub") / f"models--{repo.replace('/', '--')}"
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def stage_lists(a) -> None:
    file = lambda key, repo, r: a.lists / key.replace("/", "_") / f"{repo.replace('/', '__')}@{r}.pt"  # noqa: E731
    texts = {k: C.texts_of(a.e1, k, a.limit) for k in a.sets}
    for repo in a.models:
        todo = [k for k in a.sets if not file(k, repo, "all").with_suffix(".done").exists()]
        if not todo:
            continue
        t0, first = time.time(), texts[a.sets[0]][:64]
        ref = None if repo in BASE else reference(repo, first)  # before our copy is loaded: two 8B models do not fit
        model, tok, dense = load(repo)
        log(f"{repo}: loaded, {time.time() - t0:.0f}s")
        if ref is not None:
            t = [PROMPT + x if repo == GEMMA else x for x in first]
            got = F.normalize(states(model, tok, repo, t, a.tokens, dense)["own"][:, 0], dim=-1)
            low = float((got * ref).sum(1).min())
            log(f"{repo}: lowest cosine with sentence-transformers {low:.5f}")
            assert low > 0.999, repo
            free()
        if not a.limit:
            drop_weights(repo)
        for key in todo:
            t0 = time.time()
            masks = {c: C.allowed_for(key, texts[key], c, a.tags).cuda() for c in C.CONDS[key]}
            depth = {c: max([100, *R53.usable(m, R53.sizes(len(m)))[0]]) if c in R53.RULES[key] else 100 for c, m in masks.items()}
            f = states(model, tok, repo, texts[key], a.tokens, dense)
            if repo == GEMMA:
                f["plain"] = f["own"]
                f["own"] = states(model, tok, repo, [PROMPT + x for x in texts[key]], a.tokens, dense)["own"]
            t1 = time.time()
            for r in list(f):
                x = f.pop(r)
                single = r in ("own", "plain")
                layers = [F.normalize(x[:, 0], dim=-1)] if single else prepared(x)
                if not a.limit and (single or (repo in BASE and r == "mean")):
                    layers, x = [y.half().cpu() for y in layers], None  # frees the states: the 8B models' take 6 GB
                    pool = {"own": "documented readout", "plain": "documented readout without the prompt", "mean": "mean over tokens; clamped at the 0.95 quantile"}[r]
                    store(a, repo, key, layers, "features" if r == "mean" else {"own": "features_emb", "plain": "features_emb_plain"}[r], pool)
                lists = deep_lists(layers, masks, depth)
                save({c: v for c, v in lists.items() if c in R53.RULES[key]}, a.deep / file(key, repo, r).relative_to(a.lists))
                save({c: v[:, :, :100].clone() for c, v in lists.items()}, file(key, repo, r))
                x = layers = lists = None
                free()
            file(key, repo, "all").with_suffix(".done").touch()  # score.py reads every .pt file
            log(f"{repo} {key}: states {t1 - t0:.0f}s, lists {time.time() - t1:.0f}s, GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
        del model, tok, dense
        free()


@torch.no_grad()
def stage_kn(a) -> None:
    """exp-053's `kn` scores, from the deep lists."""
    path = a.out / "kn.jsonl"
    done = {(r["set"], r["condition"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    for key in a.sets:
        texts, vis, names = C.texts_of(a.e1, key, a.limit), [], []
        for v in C.VISION:
            xs = [x.cuda() for x in C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0]]
            vis += xs
            names += [v] * len(xs)
        for c in [c for c in R53.RULES[key] if (key, c) not in done]:
            t0, m, spans, parts, at = time.time(), C.allowed_for(key, texts, c, a.tags).cuda(), {}, [], 0
            ks, valid = R53.usable(m, R53.sizes(len(m)))
            for repo in a.models:
                for f in sorted((a.deep / key.replace("/", "_")).glob(f"{repo.replace('/', '__')}@*.pt")):
                    parts.append(torch.load(f, map_location="cpu", mmap=True)[c][:, :, : max(ks)])
                    spans["llm/" + f.stem.replace("__", "/")] = (at, at + len(parts[-1]))
                    at += len(parts[-1])
            text = torch.cat(parts)
            grid = R53.overlap(text, R53.vision_buckets(vis, m, ks), ks, valid).cpu()
            gen, null = torch.Generator().manual_seed(0), []
            for _ in range(a.perms):
                p = torch.randperm(len(m), generator=gen).cuda()
                null.append(R53.overlap(text, R53.vision_buckets(vis, m, ks, p), ks, valid).cpu())
            null, rows = torch.stack(null), []
            for rep, (lo, hi) in spans.items():
                for v in C.VISION:
                    cc = [i for i, q in enumerate(names) if q == v]
                    for j, k in enumerate(ks):
                        g, z = grid[j, lo:hi][:, cc], null[:, j, lo:hi][:, :, cc].flatten(1).max(1).values
                        rows.append({"set": key, "condition": c, "vision": v, "rep": rep, "k": k, "frac": k / len(m), "raw": float(g.max()), "null": float(z.mean()),
                                     "cell": list(divmod(int(g.argmax()), len(cc))), "layers": hi - lo, "n": len(m), "counted": int(valid[j].sum())})  # fmt: skip
            C.append(path, rows)
            log(f"k/n {key} {c}: k {ks}, {len(spans)} readouts, {at} layers, {time.time() - t0:.0f}s")
            del text, parts
            free()
        del vis
        free()


@torch.no_grad()
def stage_cka(a) -> None:
    path = a.out / "cka.jsonl"
    done = {(r["set"], r["rep"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    for key in a.sets:
        reps = [(f"llm/{m}@{r}", stored(a, m, key, n)) for m in a.models for r, n in (("own", "features_emb"), ("mean", "features")) if r == "own" or m in BASE]
        reps = [(r, f) for r, f in reps if (key, r) not in done]
        if not reps:
            continue
        ys, names = [], []
        for v in C.VISION:
            xs = C.vision_layers(a.e1, a.activations, v, key.split("/")[0], a.limit)[0]
            ys += [R53.centred(x) for x in xs]
            names += [v] * len(xs)
        splits, ycat, gen = [y.shape[1] for y in ys], torch.cat(ys, 1), torch.Generator().manual_seed(0)
        perms = [torch.randperm(len(ycat), generator=gen).cuda() for _ in range(a.perms)]
        for rep, f in reps:
            x = torch.load(f, map_location="cpu", mmap=True)["features"]
            s = torch.stack([R53.cka_row(R53.centred(x[: a.limit, i]), ycat, splits, perms) for i in range(x.shape[1])], 1)
            rows = []
            for v in C.VISION:
                q = s[:, :, [i for i, w in enumerate(names) if w == v]].flatten(1).max(1).values
                rows.append({"set": key, "condition": "all", "vision": v, "rep": rep, "raw": float(q[0]), "null": float(q[1:].mean()), "n": len(ycat)})
            C.append(path, rows)
            log(f"CKA {key} {rep}: " + ", ".join(f"{r['vision']} {r['raw'] - r['null']:.3f}" for r in rows))
        del ys, ycat
        free()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages")
    p.add_argument("--models", type=lambda s: s.split(","), required=True)
    for x in ("e1", "tags", "lists", "deep", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--store", type=Path, help="write features here instead (the volume has a 700 GB quota)")
    p.add_argument("--sets", type=lambda s: s.split(","), default=C.SETS)
    p.add_argument("--tokens", type=int, default=5000)
    p.add_argument("--perms", type=int, default=20)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first n captions, nothing stored")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.stages.split(","):
        log(f"=== {s}")
        {"lists": stage_lists, "kn": stage_kn, "cka": stage_cka}[s](a)


if __name__ == "__main__":
    main()
