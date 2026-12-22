"""exp-045: how far off is the image error taken from stored per-image overlaps? Simulated data, where the true error is known.

Each data set: an image space, one baseline text space and eight "LLM layers" that share a 12-d signal. Statistic: best layer
minus baseline, mutual k-NN. True error: SD of the statistic over fresh data sets. Estimated error: SD over images of the
per-image contrast at the chosen layer, divided by sqrt(n). Also the shift caused by resampling images with replacement.

    uv run python experiments/exp-045-intervals/simulate.py --out results/exp-045-intervals/simulation.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

DEV, LATENT, WIDTH, LAYERS = "cuda", 12, 64, 8
CASES = [(600, 10, 1500, False), (2000, 10, 1500, False), (2000, 40, 1500, False), (2000, 10, 1500, True), (5000, 10, 500, False), (5000, 100, 500, False), (10240, 10, 200, False), (10240, 100, 200, False)]  # fmt: skip


def randn(g, *s):
    return torch.randn(*s, generator=g, device=DEV)


def sample(g, maps, n: int, pairs: bool) -> list[torch.Tensor]:
    """[image, baseline, layer 0..7]; pairs: the items come as near-duplicate pairs."""
    z = randn(g, n // 2, LATENT).repeat_interleave(2, 0) + 0.25 * randn(g, n, LATENT) if pairs else randn(g, n, LATENT)
    shared = randn(g, n, WIDTH)
    layers = [z @ maps[0] + (2.2 + 0.12 * abs(i - 5)) * (0.9 * shared + 0.44 * randn(g, n, WIDTH)) for i in range(LAYERS)]
    return [z @ maps[1] + 2.0 * randn(g, n, WIDTH), z @ maps[2] + 3.2 * randn(g, n, WIDTH), *layers]


def neighbours(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.nn.functional.normalize(x, dim=1)
    return (x @ x.T).fill_diagonal_(-9).topk(k, 1).indices


def overlaps(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    """per-image share of common neighbours"""
    m = torch.zeros(len(a), len(a), dtype=torch.bool, device=DEV).scatter_(1, a, True)
    return m.gather(1, b).float().sum(1) / k


def contrast(spaces: list[torch.Tensor], k: int) -> tuple[float, float, float]:
    """best layer minus baseline, its SE from per-image overlaps, and the baseline's score"""
    img, base, *layers = [neighbours(x, k) for x in spaces]
    b, t = overlaps(img, base, k), torch.stack([overlaps(img, x, k) for x in layers])
    d = t[t.mean(1).argmax()] - b
    return d.mean().item(), (d.std() / len(d) ** 0.5).item(), b.mean().item()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    g = torch.Generator(DEV).manual_seed(0)
    maps = [randn(g, LATENT, WIDTH) for _ in range(3)]
    res = []
    for n, k, reps, pairs in CASES:
        t = time.time()
        r = torch.tensor([contrast(sample(g, maps, n, pairs), k) for _ in range(reps)], dtype=torch.float64)
        est, se, truth, sd = r[:, 0], r[:, 1], r[:, 0].mean(), r[:, 0].std()
        boot = []
        for _ in range(20):  # images drawn with replacement: a copy is its image's nearest neighbour
            s = sample(g, maps, n, pairs)
            i = torch.randint(0, n, (n,), generator=g, device=DEV)
            boot.append(contrast([x[i] for x in s], k)[2] - contrast(s, k)[2])
        e = {"n": n, "k": k, "near_duplicate_pairs": pairs, "data_sets": reps, "true_se": sd.item(), "estimated_se": se.mean().item(), "true_over_estimated": (sd / se.mean()).item(),
             **{f"coverage_x{w}": ((est - truth).abs() < 1.96 * w * se).double().mean().item() for w in (1, 1.5)},
             "baseline_score": r[:, 2].mean().item(), "baseline_shift_with_replacement": sum(boot) / len(boot)}  # fmt: skip
        res.append(e)
        print({x: round(y, 5) if isinstance(y, float) else y for x, y in e.items()}, f"{time.time() - t:.0f}s", flush=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
