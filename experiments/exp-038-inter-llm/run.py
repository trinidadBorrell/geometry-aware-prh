"""exp-038: inter-LLM alignment on the E2 text features (WIT-1024 and COCO-1024).

For every unordered pair of LLMs, per dataset and caption condition (intact `reext`, word
shuffles `shufw0-2`), the same score E2 computes for an LLM x ViT pair: `geoprh.prh_calibration`'s
feature preparation (clamp at q = 0.95, l2) and Gröger-gated calibration (max over the full
layer grid, null of the max from 200 permutations), with the second LLM in place of the ViT.
Calibrated score = raw_score - mu0. Exploratory (not in the frozen protocol).

Reads the E2 cache (`--text-root`, one `layer_XX/<variant>.pt` per layer). Appends one record
per pair to `<out>/<dataset>/<transform>/pairs.jsonl`; resumable.

    uv run python experiments/exp-038-inter-llm/run.py --text-root /root/exp037/activations \\
        --out /workspace/results/oddharak/exp-038-inter-llm
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import torch

from geoprh import activation_cache as ac
from geoprh.prh_calibration import _caches, _calibrate, _layers, parse_specs

LLMS = ("bigscience/bloomz-560m bigscience/bloomz-1b1 bigscience/bloomz-1b7 bigscience/bloomz-3b bigscience/bloomz-7b1 "
        "openlm-research/open_llama_3b openlm-research/open_llama_7b openlm-research/open_llama_13b huggyllama/llama-7b "
        "huggyllama/llama-13b Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B unsloth/Llama-3.2-1B "
        "unsloth/Llama-3.2-3B NousResearch/Meta-Llama-3.1-8B unsloth/gemma-2-2b unsloth/gemma-2-9b").split()  # fmt: skip
DATASETS = {"wit": ("minhuh/prh", "wit_1024"), "coco": ("coco", "coco_val2017_1024")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--datasets", default="wit,coco")
    p.add_argument("--transforms", default="reext,shufw0,shufw1,shufw2")
    p.add_argument("--llms", default=",".join(LLMS))
    p.add_argument("--metrics", default="mutual_knn,cka_lin")
    p.add_argument("--k", default="10")
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--q-outlier", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    specs = parse_specs(a.metrics, a.k)
    llms = a.llms.split(",")
    for tf in a.transforms.split(","):  # intact first, over both datasets, then the shuffles
        for ds in a.datasets.split(","):
            dataset, subset = DATASETS[ds]
            v = ac.Variant(dataset=dataset, subset=subset, pool="avg", caption_idx=0, transform=tf)
            have = [m for m in llms if ac.cached_layers(a.text_root, m, v)]
            out = a.out / ds / tf
            out.mkdir(parents=True, exist_ok=True)
            f = out / "pairs.jsonl"
            done = {(r["a"], r["b"]) for r in map(json.loads, f.open())} if f.exists() else set()
            todo = [(x, y) for x, y in itertools.combinations(have, 2) if (x, y) not in done]
            print(f"{ds}/{tf}: {len(have)} LLMs, {len(todo)} pairs to do", flush=True)
            if not todo:
                continue
            cache = {}
            for m in have:  # all models' caches once per condition
                cache[m] = _caches(_layers(m, v, a.text_root, a.q_outlier, a.device), specs)
            with f.open("a") as fh:
                for i, (x, y) in enumerate(todo):
                    t0 = time.time()
                    res = {s.key: _calibrate(s, cache[y], cache[x], permutations=a.permutations,
                                             alpha=a.alpha, seed=a.seed) for s in specs}  # fmt: skip
                    fh.write(json.dumps({"a": x, "b": y, "dataset": ds, "transform": tf, "results": res,
                                         "seconds": round(time.time() - t0, 1)}) + "\n")  # fmt: skip
                    fh.flush()
                    s = "  ".join(f"{k}: raw={r['raw_score']:.3f} cal={r['raw_score'] - r['mu0']:.3f}" for k, r in res.items())
                    print(f"[{ds}/{tf} {i + 1}/{len(todo)}] {x} x {y} {s} ({time.time() - t0:.1f}s)", flush=True)
            del cache
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
