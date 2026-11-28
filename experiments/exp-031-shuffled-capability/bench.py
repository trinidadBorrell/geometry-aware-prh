"""exp-031 capability axis: lm-evaluation-harness benchmarks as in Koepke et al. (2026).

Koepke et al., App. F.1 / Table 3, harness default task configurations:
    HellaSwag      0-shot  accuracy
    WikiText       0-shot  1 - bits per byte
    ARC-Challenge  4-shot  accuracy
    LogiQA2        5-shot  accuracy
MMLU (5-shot) and GSM8K (5-shot) are deferred. One model per process; one HFLM instance serves
the three few-shot groups. Writes `<out>/bench/<org>__<model>.json`.

    python experiments/exp-031-shuffled-capability/bench.py --model <hf id> --out <dir> [--limit N]

Runs in its own environment with lm-eval (`infra/runpod/run_exp031_bench.sh`), not the project's.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

GROUPS = [(("hellaswag", "wikitext"), 0), (("arc_challenge",), 4), (("logiqa2",), 5)]
METRICS = {  # task -> harness metric key used as the benchmark score
    "hellaswag": "acc,none",
    "wikitext": "bits_per_byte,none",
    "arc_challenge": "acc,none",
    "logiqa2": "acc,none",
}
EAGER_MODEL_TYPES = {"gemma2"}  # attention-logit soft-capping is dropped by SDPA
MAX_LENGTH = 4096


def out_path(out: Path, model: str) -> Path:
    return out / "bench" / f"{model.replace('/', '__')}.json"


def run(model: str, name: str, out: Path, limit: int | None, batch_size: str) -> dict:
    """Evaluate `model` (hub id or local snapshot folder); results are recorded under `name`."""
    import lm_eval
    import torch
    import transformers
    from lm_eval.models.huggingface import HFLM

    kwargs = {}
    cfg = transformers.AutoConfig.from_pretrained(model)
    if cfg.model_type in EAGER_MODEL_TYPES:
        kwargs["attn_implementation"] = "eager"
    # WikiText is scored in rolling windows of the model's max length. Long-context models (Qwen2.5
    # 32k, Llama-3.x 128k, Gemma-2 8k) are capped at MAX_LENGTH so the vocab-sized logits fit one
    # GPU; 2k-context models are unchanged. Almost all WikiText-2 documents are shorter.
    ctx = getattr(cfg, "max_position_embeddings", None)
    max_length = MAX_LENGTH if ctx is not None and ctx > MAX_LENGTH else None
    lm = HFLM(
        pretrained=model, dtype="bfloat16", batch_size=batch_size, max_length=max_length, **kwargs
    )
    rec = {
        "model": name,
        "loaded_from": model,
        "lm_eval": lm_eval.__version__,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": "bfloat16",
        "limit": limit,
        "model_kwargs": kwargs,
        "max_length": lm.max_length,
        "max_length_capped": max_length is not None,
        "tasks": {},
    }
    for tasks, shots in GROUPS:
        t0 = time.time()
        res = lm_eval.simple_evaluate(
            model=lm,
            tasks=list(tasks),
            num_fewshot=shots,
            limit=limit,
            log_samples=False,
            bootstrap_iters=1000,
        )
        for task in tasks:
            r = res["results"][task]
            rec["tasks"][task] = {
                "num_fewshot": shots,
                "score_key": METRICS[task],
                "score": r[METRICS[task]],
                "metrics": {k: v for k, v in r.items() if isinstance(v, int | float)},
                "n": res.get("n-samples", {}).get(task),
                "version": res.get("versions", {}).get(task),
                "seconds": round(time.time() - t0, 1),
            }
        print(json.dumps({t: rec["tasks"][t]["score"] for t in tasks}), flush=True)
    path = out_path(out, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    print(f"[saved] {path}")
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="hub id or local snapshot folder")
    p.add_argument("--name", default=None, help="model id to record (default: --model)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="items per task (smoke tests only)")
    p.add_argument("--batch-size", default="auto")
    a = p.parse_args()
    run(a.model, a.name or a.model, a.out, a.limit, a.batch_size)


if __name__ == "__main__":
    main()
