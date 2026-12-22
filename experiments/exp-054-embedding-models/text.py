"""exp-054 (GPU): how far do text representations agree with each other? Mutual k-NN (k = 10) between the caption neighbourhoods of
LLMs, embedding models and word-level representations.

    python text.py --e1 .. --tags .. --lists52 <exp-052 lists> --lists54 <exp-054 lists> --out <dir>
Writes text.jsonl: per set, rule and pair, the maximum over layer pairs and its chance level. Among all captions the chance level is the
mean maximum over 10 random re-pairings; under a rule it is the expected overlap of random lists of permitted captions, k / candidates.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-052-word-disjoint"))
import common as C  # noqa: E402
from common import R36, log  # noqa: E402

K, WORDS = 10, ["counts", "tfidf_wt", *(f"{v}_{w}" for v in ("glove", "glove24", "wiki300", "web300", "fasttext") for w in ("mean", "wt"))]
RULES = {"wit/orig": ["all", "disjoint"], "coco/c1": ["all", "disjoint"], "docci/dfull": ["all", "noun"], "wit/gfull": ["all", "noun"]}
BASE = [f"Qwen/Qwen3-{s}-Base" for s in ("0.6B", "4B", "8B")]
EMB = [*(f"Qwen/Qwen3-Embedding-{s}" for s in ("0.6B", "4B", "8B")), "ibm-granite/granite-embedding-small-english-r2",
       "ibm-granite/granite-embedding-english-r2", "unsloth/embeddinggemma-300m"]  # fmt: skip


def lists(a, key: str, rules: list[str]) -> tuple[dict, dict]:
    """rule -> [T, n, k] int16; rep -> (first, last) row."""
    d52, d54, out, spans, at = a.lists52 / key.replace("/", "_"), a.lists54 / key.replace("/", "_"), {c: [] for c in rules}, {}, 0
    files = [(f"llm/{m}", d52 / f"{m.replace('/', '__')}.pt") for m in [*R36.CORE_LLMS, *C.EXTRA]]
    files += [(f"llm/{m}", d54 / f"{m.replace('/', '__')}@mean.pt") for m in BASE] + [(f"emb/{m}", d54 / f"{m.replace('/', '__')}@own.pt") for m in EMB]
    lex = torch.load(d52 / "lexical.pt", weights_only=True)
    for rep, z in [*((r, torch.load(f, weights_only=True)) for r, f in files), *((f"lexical/{w}", lex[w]) for w in WORDS)]:
        for c in rules:
            out[c].append(z[c][:, :, :K].clone())
        spans[rep] = (at, at + len(out[rules[0]][-1]))
        at = spans[rep][1]
    return {c: torch.cat(v) for c, v in out.items()}, spans


@torch.no_grad()
def agreement(x: torch.Tensor, y: torch.Tensor, block: int = 24) -> torch.Tensor:
    """Mean overlap [T, T] of the lists x and y [T, n, k]."""
    T, n, k = x.shape
    out = torch.zeros(T, T, dtype=torch.float64, device="cuda")
    for s in range(0, n, block):
        h = [torch.zeros(min(block, n - s), T, n, dtype=torch.half, device="cuda").scatter_(2, q[:, s : s + block].transpose(0, 1).long(), 1) for q in (x, y)]
        out += torch.bmm(h[0], h[1].transpose(1, 2)).double().sum(0)
    return (out / (n * k)).cpu()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for x in ("e1", "tags", "lists52", "lists54", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--perms", type=int, default=10)
    p.add_argument("--sets", type=lambda s: s.split(","), default=list(RULES))
    a = p.parse_args()
    for key in a.sets:
        X, spans = lists(a, key, RULES[key])
        for c in RULES[key]:
            t0, x = time.time(), X[c].cuda()
            T, n, _ = x.shape
            g = agreement(x, x)
            if c == "all":
                gen, null = torch.Generator().manual_seed(0), []
                for _ in range(a.perms):  # caption i of the first is paired with caption perm[i] of the second
                    q = torch.randperm(n, generator=gen)
                    null.append(agreement(x, torch.argsort(q).short().cuda()[x[:, q.cuda()].long()]))
            else:
                chance = float((K / C.allowed_for(key, C.texts_of(a.e1, key), c, a.tags).sum(1).clamp(min=K)).mean())
            rows, reps = [], list(spans)
            for i, r in enumerate(reps):
                for s in reps[i + 1 :]:
                    b = (slice(*spans[r]), slice(*spans[s]))
                    m = g[b]
                    z = sum(float(u[b].max()) for u in null) / len(null) if c == "all" else chance
                    rows.append({"set": key, "condition": c, "a": r, "b": s, "raw": float(m.max()), "null": z, "cell": list(divmod(int(m.argmax()), m.shape[1])), "n": n})
            C.append(a.out / "text.jsonl", rows)
            d = [abs(float(g[i, i]) - 1) for i in range(T)]
            log(f"{key} {c}: {len(reps)} representations, {T} layers, self-overlap within {max(d):.1e} of 1, chance {rows[0]['null']:.4f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
