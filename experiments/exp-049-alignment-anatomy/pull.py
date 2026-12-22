"""exp-049 stage 2 (CPU pod, copy only): the features the local anatomy analyses need, in one small folder.

- LLMs (the larger model of each family): exp-039's caption-1 features (clamp + l2 per layer, float16; CKA within 0.01
  of E1's grids, see exp-048), only layer 0 and the layers that are E1's best cell for some vision model and measure.
- Vision: E1's COCO evaluation files for the five vision models, copied whole (preprocessing runs locally with
  `exp-016 measure.prepared_layers`, as E1).
Standard library and torch only, so the template's Python runs it without the project environment.

    python3 pull.py --out /workspace/results/oddharak/exp-049-alignment-anatomy/features
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

LAYERS = {
    "bigscience/bloomz-7b1": [0, 28, 29, 30],
    "openlm-research/open_llama_7b": [0, 27, 29],
    "NousResearch/Meta-Llama-3.1-8B": [0, 24, 25, 27, 30],
    "Qwen/Qwen2.5-7B": [0, 25, 28],
    "unsloth/gemma-2-9b": [0, 34, 35, 36, 37],
}  # E1 best cells (k = 10, 100, CKA) over the five vision models, COCO caption 1, plus layer 0
VISION = ["dinov2g", "maeh", "ijepah", "augregl", "cliph"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--e1", type=Path, default=Path("/workspace/results/oddharak/exp-036-regime-ladder"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for repo, idx in LAYERS.items():
        dst = a.out / f"llm__{repo.replace('/', '__')}.pt"
        if dst.exists():
            continue
        src = a.activations / repo.replace("/", "__") / "coco_eval_5captions"
        f = torch.load(src / "features_c0.pt", map_location="cpu", mmap=True)
        torch.save({"layers": f[:, idx].clone(), "layer_idx": idx, "source": str(src / "features_c0.pt"),
                    "meta": json.loads((src / "meta.json").read_text())}, dst)  # fmt: skip
        print(repo, tuple(f.shape), "->", idx, flush=True)
    index = json.loads((a.e1 / "data" / "vision_index.json").read_text())
    for key in VISION:
        src = Path(index[f"{key}/coco_eval"])
        dst = a.out / f"vision__{key}.pt"
        if not dst.exists():
            shutil.copy(src, dst)
        print(key, src, dst.stat().st_size // 2**20, "MiB", flush=True)
    shutil.copy(a.e1 / "data" / "vision_index.json", a.out / "vision_index.json")
    print("done", flush=True)


if __name__ == "__main__":
    main()
