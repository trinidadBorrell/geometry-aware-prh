"""exp-049 stage 3 (GPU pod): does letter case change an LLM's alignment with images? COCO caption 1, one LLM.

Exploratory, prompted by stage 1: the 25 all-caps COCO captions lose to word counts on average (counts lowercases).
Conditions: the captions as written, all lower case, all upper case. Each is read exactly as an E1 reader
(`exp-036 run.llm_layers`: bf16 forward, every hidden state, mean over all tokens with BOS, clamp at q = 0.95 over the
condition's own features, l2) and scored by E1's scorer against the five vision models: mutual 10-NN, 100-NN and
linear CKA, the maximum over all layer pairs, calibrated by the mean null maximum of 200 re-pairings.
'original' must reproduce E1's stored grid maxima (checked, mutual 10-NN to 5e-4).

    uv run python experiments/exp-049-alignment-anatomy/case.py --data <E1>/data --e1 <E1> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-036-regime-ladder"))
import run as R36  # noqa: E402
import scorer as SC  # noqa: E402

CONDITIONS = {"original": lambda t: t, "lower": str.lower, "upper": str.upper}


def stored(e1: Path, repo: str) -> dict:
    out = {}
    for f in e1.glob("rows-*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            if (r.get("dataset"), r.get("set"), r.get("rung"), r.get("role", "eval")) == ("coco", "c1", f"{repo}/intact", "eval"):
                out[r["target"]] = r
    return out


def summary(res: dict) -> dict:
    """Raw max, null-of-max mean, calibrated, and the max cell, per measure."""
    out = {}
    for j, k in enumerate(SC.KS):
        g = res["knn"][j]
        null = res["knn_nullmax"][:, j]
        out[f"knn{k}"] = {"raw": float(g.max()), "null": float(null.mean()), "cal": float(g.max() - null.mean()),
                          "cell": list(R36._argmax2(g))}  # fmt: skip
    g = res["cka"]
    out["cka"] = {"raw": float(g.max()), "null": float(res["cka_nullmax"].mean()),
                  "cal": float(g.max() - res["cka_nullmax"].mean()), "cell": list(R36._argmax2(g))}  # fmt: skip
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True, help="E1 prepare.py output (vision_index.json, captions)")
    p.add_argument("--e1", type=Path, required=True, help="E1 output (rows-*.jsonl), for the check")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llm", default="Qwen/Qwen2.5-7B")
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--tokens", type=int, default=16000)
    p.add_argument("--limit", type=int, default=0, help="first n images, no check (smoke)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    texts = R36.captions(a, "coco", "eval")["c1"].tolist()
    targets = R36.load_targets(a, "coco", "eval")
    if a.limit:
        texts = texts[: a.limit]
        for t in targets:  # rebuild on the subset
            t.__dict__.update(SC.Target.build(t.short, [x[: a.limit] for x in t.layers], t.names, "cuda").__dict__)
    model, tok = R36.load_llm(a.llm)
    ref = stored(a.e1, a.llm)
    report = {"llm": a.llm, "n": len(texts), "perms": a.perms, "conditions": {}}
    items = {}
    for cond, f in CONDITIONS.items():
        t0 = time.time()
        x = [f(s) for s in texts]
        n_tok = [len(i) for i in tok(x, add_special_tokens=True)["input_ids"]]
        layers = R36.llm_layers(model, tok, x, a.tokens)
        rep = SC.TextRep([layers], "cuda")
        report["conditions"][cond] = {"mean_tokens": float(np.mean(n_tok)), "scores": {}}
        for t in targets:
            res = SC.score(t, rep, a.perms, a.perms)
            s = summary(res)
            report["conditions"][cond]["scores"][t.short] = s
            for j, k in enumerate(SC.KS):
                li, vi = s[f"knn{k}"]["cell"]
                items[f"{cond}__{t.short}__knn{k}"] = res["items"][j, li, vi].half().cpu().numpy()
            if cond == "original" and not a.limit:
                want = float(np.max(ref[t.short]["knn"]["10"]))
                assert abs(s["knn10"]["raw"] - want) < 5e-4, (t.short, s["knn10"]["raw"], want)
            R36.log(f"{cond} {t.short}: " + ", ".join(f"{m} {v['cal']:.4f} (raw {v['raw']:.4f}, cell {v['cell']})" for m, v in s.items()))
            del res
        R36.log(f"{cond}: mean tokens {np.mean(n_tok):.1f}, {time.time() - t0:.0f}s")
        del layers, rep
        gc.collect()
        torch.cuda.empty_cache()
        (a.out / "case.json").write_text(json.dumps(report, indent=1))
        np.savez(a.out / "case_items.npz", **items)
    R36.log("done")


if __name__ == "__main__":
    main()
