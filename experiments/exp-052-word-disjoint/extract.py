"""exp-052 stage 1 (GPU): features and neighbour lists. Every stage skips what exists.

- `dinov3`: DINOv3 ViT-H+/16 on the three image sets, CLS after each block, E1's seven blocks and file format.
- `embed`: Qwen3-Embedding-8B, documents without instruction. `emb`: its own output (final layer, last token);
  `last`: the last token at every layer; `mean`: the mean over tokens at every layer, as for the LLMs.
- `feats`: LLMs on intact captions, E1's code (mean over tokens, clamp, l2), stored under
  <activations>/<model>/<dataset>_eval_<set>/features.pt as {"features": [n, L, d] float16} with meta.json.
- `lists`: the 100 nearest captions of every caption, per layer and candidate rule, for the word-level representations
  (exp-046's features; `_nofw`: function words removed), Qwen3-Embedding's output and the LLMs' stored features.

Lists: <lists>/<dataset>_<set>/<rep>.pt = {candidate rule: [L, n, 100] int16}.

    python extract.py dinov3,embed,feats,lists --e1 .. --exp016 .. --exp034 .. --exp029 .. --exp046 .. --tags .. \\
        --vectors <dir> --activations /workspace/activations --lists <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import common as C
import numpy as np
import torch
import torch.nn.functional as F
from common import R36, ROOT, log


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.rename(path)


def drop_weights(repo: str) -> None:
    """Container disk only: the shared caches on the volume are never touched."""
    for h in (Path("/root/hf-scratch/hub"), Path("/root/hf-scratch")):
        p = h / f"models--{repo.replace('/', '--')}"
        if p.exists() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)


class Masks:
    """Texts and candidate masks (GPU) of one caption set at a time."""

    def __init__(self, a):
        self.a, self.key, self.t = a, None, {}

    def texts(self, key: str) -> list[str]:
        if key not in self.t:
            self.t[key] = C.texts_of(self.a.e1, key, self.a.limit)
        return self.t[key]

    def __call__(self, key: str) -> dict:
        if key != self.key:
            self.m = None
            self.m = {c: C.allowed_for(key, self.texts(key), c, self.a.tags).cuda() for c in C.CONDS[key]}
            self.key = key
            for c, m in self.m.items():
                cnt = m.sum(1).cpu().numpy()
                log(f"{key} {c}: candidates min {cnt.min()}, 5% {np.percentile(cnt, 5):.0f}, median {np.median(cnt):.0f}")
        return self.m


def list_file(a, key: str, rep: str) -> Path:
    return a.lists / key.replace("/", "_") / f"{rep.replace('/', '__')}.pt"


# ---------------------------------------------------------------- vision


@torch.no_grad()
def stage_dinov3(a, masks) -> None:
    import timm
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    X16 = R36._module("exp016_extract", ROOT / "exp-016-positive-controls" / "extract.py")
    model = None
    for ds in ("coco", "docci", "wit"):
        if ds == "docci" and a.limit is None:  # the images were fetched again: same rows, same order as E1's captions?
            import pandas as pd

            d = pd.read_parquet(a.raw / "data" / "docci.parquet", columns=["caption", "role"])
            assert [" ".join(t.split()) for t in d[d.role == "eval"]["caption"]] == masks.texts("docci/dfull")
        out = a.activations / C.DINOV3 / f"{ds}_eval_7blocks"
        if (out / "features.pt").exists():
            continue
        if model is None:
            model = timm.create_model(C.DINOV3, pretrained=True).cuda().eval()
            tf = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
            log(f"DINOv3: {tf}")
        images = R36.PREP._images(SimpleNamespace(exp016=a.exp016, exp034=a.exp034, raw=a.raw, data=a.raw / "data"), ds, "eval")
        n, t0, feats = len(images) if a.limit is None else a.limit, time.time(), []
        idx = X16.layer_subset(len(model.blocks), max(n, X16.N_SMALL + 1))
        with ThreadPoolExecutor(a.workers) as pool:
            for s in range(0, n, a.batch):
                x = torch.stack(list(pool.map(lambda i: tf(images[i].convert("RGB")), range(s, min(s + a.batch, n))))).cuda()
                with torch.autocast("cuda", torch.bfloat16):
                    h = model.forward_intermediates(x, indices=idx, return_prefix_tokens=True, intermediates_only=True)
                feats.append(torch.stack([p[:, 0].float() for _, p in h], 1).cpu())
        f = torch.cat(feats)
        assert torch.isfinite(f).all() and f.shape[:2] == (n, 7)
        out.mkdir(parents=True, exist_ok=True)
        meta = {"model": C.DINOV3, "pool": "cls", "dataset": f"{ds}_eval", "n": n}
        save({"layers": X16._half(f), "layer_idx": idx, "meta": meta}, out / "features.pt")
        (out / "meta.json").write_text(json.dumps({**meta, "layers": idx, "seed": 0, "dtype": str(X16._half(f[:1]).dtype),
                                                   "shape": list(f.shape), "made_by": "exp-052 extract.py dinov3"}, indent=1))  # fmt: skip
        log(f"DINOv3 {ds}: {tuple(f.shape)}, blocks {idx}, {time.time() - t0:.0f}s")
    del model
    free()


# ---------------------------------------------------------------- embedding model


@torch.no_grad()
def embed_states(model, tok, texts: list[str], budget: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(last token, mean over tokens) at every hidden state, [n, L + 1, d] float32 on the CPU. Left padding; every
    text ends with the end-of-text token whose state the model was trained to use."""
    X20 = R36._module("exp020_extract", ROOT / "exp-020-lm-data-pilot" / "extract_lm.py")
    end = tok.convert_tokens_to_ids("<|endoftext|>")
    ids = tok(texts, truncation=True, max_length=2047, add_special_tokens=False)["input_ids"]
    ids = [x if x and x[-1] == end else [*x, end] for x in ids]
    last = mean = None
    for idx in X20._batches([len(x) for x in ids], budget):
        b = tok.pad({"input_ids": [ids[j] for j in idx]}, return_tensors="pt").to("cuda")
        assert bool((b["input_ids"][:, -1] == end).all()) and bool(b["attention_mask"][:, -1].all())
        hs = model(**b, output_hidden_states=True).hidden_states
        m = b["attention_mask"].unsqueeze(-1).float()
        f_l = torch.stack([h[:, -1].float() for h in hs], 1).cpu()
        f_m = torch.stack([(h.float() * m).sum(1) / m.sum(1) for h in hs], 1).cpu()
        if last is None:
            last, mean = torch.empty(len(ids), *f_l.shape[1:]), torch.empty(len(ids), *f_l.shape[1:])
        j = torch.from_numpy(idx.copy())
        last[j], mean[j] = f_l, f_m
    return last, mean


def prepare(f: torch.Tensor) -> tuple[list, float]:
    """E1's preparation (`R36.llm_layers`): clamp at the 0.95 quantile over all layers, then l2."""
    R26 = R36._module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
    v = float(R26.clamp_value(f, "cuda"))
    return [F.normalize(f[:, i].cuda().clamp(-v, v), dim=-1).cpu() for i in range(f.shape[1])], v


def store(a, repo: str, key: str, layers: list, name: str, meta: dict) -> None:
    d = C.feature_dir(a.activations, repo, key)
    h = torch.stack([x.half() for x in layers], 1)
    assert torch.isfinite(h).all()
    save({"features": h, **meta}, d / f"{name}.pt")
    (d / f"meta{'' if name == 'features' else '_' + name}.json").write_text(json.dumps(
        {"model": repo, "layer": "all hidden states, 0 = input embeddings", "dataset": key, "seed": None, "dtype": "float16",
         "shape": list(h.shape), "layout": "[n, layer, d]; LLMs: clamped at the 0.95 quantile over all layers; l2-normalised", **meta,
         "made_by": "exp-052 extract.py"}, indent=1))  # fmt: skip


def stage_embed(a, masks) -> None:
    from transformers import AutoModel, AutoTokenizer

    todo = [k for k in a.sets if not list_file(a, k, "qwen3emb").exists()]
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(C.QWEN3, padding_side="left")
    model = AutoModel.from_pretrained(C.QWEN3, torch_dtype=torch.bfloat16).cuda().eval()
    for key in todo:
        t0 = time.time()
        last, mean = embed_states(model, tok, masks.texts(key), a.tokens)
        out = {"emb": C.lists_for([last[:, -1]], masks(key))}
        for name, f in (("last", last), ("mean", mean)):
            layers, v = prepare(f)
            out[name] = C.lists_for(layers, masks(key))
            log(f"  {name}: clamp {v:.3f}")
        if a.limit is None:
            store(a, C.QWEN3, key, [F.normalize(last[:, -1], dim=-1)], "features_emb", {"pool": "last token, final layer; not clamped"})
        del last, mean, layers
        save(out, list_file(a, key, "qwen3emb"))
        log(f"Qwen3-Embedding {key}: {time.time() - t0:.0f}s")
        free()
    del model
    free()
    drop_weights(C.QWEN3)


# ---------------------------------------------------------------- neighbour lists from stored features


def features_of(a, repo: str, key: str) -> torch.Tensor:
    d = C.feature_dir(a.activations, repo, key) / "features.pt"
    if key == "coco/c1":
        d = a.activations / repo.replace("/", "__") / "coco_eval_5captions" / "features_c0.pt"
    x = torch.load(d, map_location="cpu", mmap=True)
    return x["features"] if isinstance(x, dict) else x


def stage_lists(a, masks) -> None:
    """Word-level representations (with and without function words), Qwen3-Embedding's output, then every LLM whose features
    are there; waits for the others up to a.wait seconds."""
    R46 = R36._module("exp046_run", ROOT / "exp-046-unimodal" / "run.py")
    d = SimpleNamespace(a=SimpleNamespace(prep=a.exp046, out=a.out, exp029=a.exp029, vectors=a.vectors), five=[masks.texts(k) for k in a.sets], _lex=None)
    for key in a.sets:
        if not list_file(a, key, "lexical").exists():
            t0 = time.time()
            f = R46.Data.lexical(d, masks.texts(key))
            out = {r: C.lists_for([f[r]], masks(key)) for r in R46.LEX}
            f = R46.Data.lexical(d, C.without_function_words(masks.texts(key)))
            out |= {f"{r}_nofw": C.lists_for([f[r]], masks(key)) for r in R46.LEX}
            save(out, list_file(a, key, "lexical"))
            log(f"word-level {key}: {time.time() - t0:.0f}s")
            del f
        if not list_file(a, key, "qwen3emb").exists():
            x = torch.load(C.feature_dir(a.activations, C.QWEN3, key) / "features_emb.pt", map_location="cpu")["features"]
            save({"emb": C.lists_for([x[:, 0]], masks(key))}, list_file(a, key, "qwen3emb"))
        free()
        left, t1 = [m for m in a.llms if not list_file(a, key, m).exists()], time.time()
        while left:
            ready = [m for m in left if key == "coco/c1" or (C.feature_dir(a.activations, m, key) / "meta.json").exists()]
            for repo in ready:
                t0, x = time.time(), features_of(a, repo, key)
                assert len(x) == len(masks.texts(key))
                save(C.lists_for((x[:, i] for i in range(x.shape[1])), masks(key)), list_file(a, key, repo))
                log(f"{repo} {key}: lists {tuple(x.shape)}, {time.time() - t0:.0f}s")
                del x
                free()
            left = [m for m in left if m not in ready]
            if left and not ready:
                assert time.time() - t1 < a.wait, f"{key}: no features of {left}"
                time.sleep(20)


# ---------------------------------------------------------------- LLMs


def stage_feats(a, masks) -> None:
    """Features only, no lists: every LLM on the three full caption sets (COCO is stored by exp-039)."""
    for repo in a.llms:
        todo = [k for k in ("wit/orig", "docci/dfull", "wit/gfull") if not (C.feature_dir(a.activations, repo, k) / "features.pt").exists()]
        if not todo:
            continue
        t0 = time.time()
        model, tok = R36.load_llm(repo)
        log(f"{repo}: loaded, {time.time() - t0:.0f}s")
        for key in todo:
            t0 = time.time()
            layers = R36.llm_layers(model, tok, masks.texts(key), a.tokens)
            store(a, repo, key, layers, "features", {"pool": "mean over tokens"})
            log(f"{repo} {key}: features stored, {time.time() - t0:.0f}s")
            del layers
            free()
        del model, tok
        free()
        drop_weights(repo)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages")
    for x in ("e1", "exp016", "exp034", "exp029", "exp046", "vectors", "lists", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--tags", type=Path, required=True, help="nouns per caption (tag.py)")
    p.add_argument("--wait", type=int, default=7200)
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--raw", type=Path, default=Path("/root/raw"))
    p.add_argument("--sets", type=lambda s: s.split(","), default=C.SETS)
    p.add_argument("--llms", type=lambda s: s.split(","), default=[*R36.CORE_LLMS, *C.EXTRA])
    p.add_argument("--tokens", type=int, default=5000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first n items; no features stored")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    masks = Masks(a)
    for s in a.stages.split(","):
        log(f"=== {s}")
        {"dinov3": stage_dinov3, "embed": stage_embed, "feats": stage_feats, "lists": stage_lists}[s](a, masks)


if __name__ == "__main__":
    main()
