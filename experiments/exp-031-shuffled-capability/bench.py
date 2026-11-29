"""exp-031 capability axis: lm-evaluation-harness benchmarks as in Koepke et al. (2026).

Koepke et al., App. F.1 / Table 3, harness default task configurations:
    HellaSwag      0-shot  accuracy
    WikiText       0-shot  1 - bits per byte
    ARC-Challenge  4-shot  accuracy
    LogiQA2        5-shot  accuracy
MMLU (5-shot) and GSM8K (5-shot) are deferred. One model per process; one HFLM instance serves
all tasks. Writes `<out>/bench/<org>__<model>.json`.

One departure, WikiText only: the harness scores each document in rolling windows whose first
input is a prefix token (BOS), and it encodes the document with the tokenizer's default special
tokens. Tokenizers that add BOS themselves (Llama, OpenLLaMA, Gemma) then read BOS twice and are
also scored on predicting the second one; Gemma-2 degrades badly on a doubled BOS. We encode
WikiText documents without special tokens, so every model reads exactly one BOS (or, without one,
EOS) before the text. Models whose tokenizer adds no BOS (BLOOMZ, Qwen2.5) are unchanged.

    python experiments/exp-031-shuffled-capability/bench.py --model <hf id> --out <dir> [--limit N]
    # re-run some tasks of an existing result (the old scores are kept under "previous"):
    python ... --model <hf id> --out <dir> --tasks wikitext --merge

Runs in its own environment with lm-eval (`infra/runpod/run_exp031_bench.sh`), not the project's.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

GROUPS = [("hellaswag", 0), ("wikitext", 0), ("arc_challenge", 4), ("logiqa2", 5)]
METRICS = {  # task -> harness metric key used as the benchmark score
    "hellaswag": "acc,none",
    "wikitext": "bits_per_byte,none",
    "arc_challenge": "acc,none",
    "logiqa2": "acc,none",
}
EAGER_MODEL_TYPES = {"gemma2"}  # attention-logit soft-capping is dropped by SDPA
# OpenLLaMA ships only a sentencepiece tokenizer and its model card warns that the auto-converted
# fast tokenizer can tokenize incorrectly: use the slow one.
SLOW_TOKENIZER = ("open_llama",)
MAX_LENGTH = 4096


def out_path(out: Path, model: str) -> Path:
    return out / "bench" / f"{model.replace('/', '__')}.json"


def run(
    model: str,
    name: str,
    out: Path,
    limit: int | None,
    batch_size: str,
    tasks: list[str] | None = None,
    merge: bool = False,
    harness_bos: bool = False,
) -> dict:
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
    use_fast = not any(k in f"{name} {model}" for k in SLOW_TOKENIZER)
    lm = HFLM(
        pretrained=model,
        dtype="bfloat16",
        batch_size=batch_size,
        max_length=max_length,
        use_fast_tokenizer=use_fast,
        **kwargs,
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
        "use_fast_tokenizer": use_fast,
        "batch_size": batch_size,
        "max_length": lm.max_length,
        "max_length_capped": max_length is not None,
        "tasks": {},
    }
    path = out_path(out, name)
    if merge and path.exists():
        old = json.loads(path.read_text())
        rec["tasks"] = old["tasks"]
    tok_bos = lm.tokenizer.bos_token_id
    adds_bos = tok_bos is not None and lm.tokenizer.encode("a")[:1] == [tok_bos]
    for task, shots in GROUPS:
        if tasks is not None and task not in tasks:
            continue
        single_bos = task == "wikitext" and not harness_bos
        if single_bos:
            lm.add_bos_token = False  # tok_encode then adds no special tokens; the prefix is BOS
        t0 = time.time()
        res = lm_eval.simple_evaluate(
            model=lm,
            tasks=[task],
            num_fewshot=shots,
            limit=limit,
            log_samples=False,
            bootstrap_iters=1000,
        )
        lm.add_bos_token = None
        r = res["results"][task]
        entry = {
            "num_fewshot": shots,
            "score_key": METRICS[task],
            "score": r[METRICS[task]],
            "metrics": {k: v for k, v in r.items() if isinstance(v, int | float)},
            "n": res.get("n-samples", {}).get(task),
            "version": res.get("versions", {}).get(task),
            "seconds": round(time.time() - t0, 1),
        }
        if task == "wikitext":
            entry["tokenizer_adds_bos"] = adds_bos
            entry["prefix_token_id"] = lm.prefix_token_id
            entry["single_bos"] = single_bos
        if task in rec["tasks"] and merge:
            entry["previous"] = rec["tasks"][task]
        rec["tasks"][task] = entry
        print(json.dumps({task: entry["score"]}), flush=True)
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
    p.add_argument("--tasks", default=None, help="comma-separated subset (default: all)")
    p.add_argument("--merge", action="store_true", help="update an existing result file")
    p.add_argument("--harness-bos", action="store_true", help="WikiText as the harness does it")
    a = p.parse_args()
    tasks = a.tasks.split(",") if a.tasks else None
    run(a.model, a.name or a.model, a.out, a.limit, a.batch_size, tasks, a.merge, a.harness_bos)


if __name__ == "__main__":
    main()
