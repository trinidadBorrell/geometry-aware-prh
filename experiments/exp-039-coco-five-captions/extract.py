"""exp-039: LLM features of all five COCO captions per image (COCO-5k, E1's image order).

Images: COCO val2017, the 5,000 images in exp-034's d2.parquet order, which is E1's COCO
evaluation order (vision features: /workspace/activations/<vit>/coco_eval_7blocks). Captions:
the first five by annotation id (`exp-034 prepare.captions_by_image`); caption 1 is E1's `c1`,
checked against d2.parquet. Images with fewer than five captions do not occur in val2017.

LLMs: E1's ten core LLMs. Features exactly as E1 (`exp-036 run.llm_layers`): bf16 forward, every
hidden state including layer 0, mean over all tokens (BOS included), clamp at q = 0.95 and l2 per
layer. The clamp value is computed once over all 25,000 captions, so the five caption sets share
one feature space. Stored as float16 (rows are unit vectors).

Output, per LLM, under `/workspace/activations/<llm>/coco_eval_5captions/`:
  - `features_c<j>.pt` for j = 0..4: [5000, L, d] float16, caption j+1 of each image;
  - `meta.json`: model, layers, dims, clamp value, caption source, image order, dtype.
Skips an LLM whose five files and meta exist.

    uv run python experiments/exp-039-coco-five-captions/extract.py --ann <captions_val2017.json> \\
        --order <exp-034 d2.parquet> --root /workspace/activations
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CORE = ["bigscience/bloomz-1b7", "bigscience/bloomz-7b1", "openlm-research/open_llama_3b",
        "openlm-research/open_llama_7b", "unsloth/Llama-3.2-3B", "NousResearch/Meta-Llama-3.1-8B",
        "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "unsloth/gemma-2-2b", "unsloth/gemma-2-9b"]  # fmt: skip
N_CAP = 5


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def captions(ann: Path, order: Path) -> tuple[list[int], list[list[str]]]:
    PC = _module("exp034_prepare", ROOT / "exp-034-coco-replication" / "prepare.py")
    by_id = PC.captions_by_image(ann)
    d2 = pd.read_parquet(order, columns=["caption", "file"])
    ids = [int(Path(f).stem) for f in d2["file"]]
    caps = [by_id[i][:N_CAP] for i in ids]
    assert all(len(c) == N_CAP for c in caps), "an image has fewer than five captions"
    bad = sum(c[0] != " ".join(x.split()) for c, x in zip(caps, d2["caption"]))
    assert bad == 0, f"caption 1 differs from E1's c1 for {bad} images"
    return ids, caps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ann", type=Path, required=True, help="captions_val2017.json")
    p.add_argument("--order", type=Path, required=True, help="exp-034 d2.parquet (E1's COCO order)")
    p.add_argument("--root", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--llms", default=",".join(CORE))
    p.add_argument("--tokens", type=int, default=16000)
    p.add_argument("--limit", type=int, default=0, help="first n images only (smoke test)")
    p.add_argument("--drop-weights", action="store_true")
    a = p.parse_args()
    R36 = _module("exp036_run", ROOT / "exp-036-regime-ladder" / "run.py")
    ids, caps = captions(a.ann, a.order)
    if a.limit:
        ids, caps = ids[: a.limit], caps[: a.limit]
    n = len(ids)
    texts = [caps[i][j] for j in range(N_CAP) for i in range(n)]  # caption-major: block j = caption j+1
    for repo in a.llms.split(","):
        out = a.root / repo.replace("/", "__") / ("coco_eval_5captions" if not a.limit else f"coco_eval_5captions_smoke{n}")
        if (out / "meta.json").exists() and all((out / f"features_c{j}.pt").exists() for j in range(N_CAP)):
            print(f"{repo}: done, skipping", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model, tok = R36.load_llm(repo)
        R26 = _module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
        P2 = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
        ids_tok = P2.tokenise(tok, texts, True)
        with torch.no_grad():
            f = P2.X20.mean_pooled_ids(model.base_model, tok, ids_tok, a.tokens)  # [5n, L, d] float32, CPU
        v = float(R26.clamp_value(f, "cuda"))
        L, d = f.shape[1], f.shape[2]
        for j in range(N_CAP):
            blk = f[j * n : (j + 1) * n]
            h = torch.stack([torch.nn.functional.normalize(blk[:, i].cuda().clamp(-v, v), dim=-1).half().cpu()
                             for i in range(L)], dim=1)  # fmt: skip
            torch.save(h, out / f"features_c{j}.pt")
        meta = {"model": repo, "num_layers": L, "dim": d, "n_images": n, "n_captions": N_CAP,
                "layout": "features_c<j>.pt: [n_images, num_layers, dim], caption j+1 by annotation id",
                "image_ids": ids, "order": "exp-034 d2.parquet (E1 COCO evaluation order)",
                "dataset": "COCO val2017 captions", "seed": None, "dtype": "float16",
                "pooling": "mean over all tokens incl. BOS; every hidden state incl. layer 0",
                "preprocess": f"clamp at q=0.95 (value {v:.6g}, over all {N_CAP * n} captions) then l2 per layer",
                "forward_dtype": "bfloat16", "seconds": round(time.time() - t0, 1)}  # fmt: skip
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{repo}: {N_CAP} x {n} captions, L = {L}, d = {d}, {time.time() - t0:.0f}s -> {out}", flush=True)
        del model, tok, f
        gc.collect()
        torch.cuda.empty_cache()
        if a.drop_weights:
            for c in (Path("/root/hf-scratch/hub"), Path("/root/hf-scratch")):
                shutil.rmtree(c / f"models--{repo.replace('/', '--')}", ignore_errors=True)


if __name__ == "__main__":
    main()
