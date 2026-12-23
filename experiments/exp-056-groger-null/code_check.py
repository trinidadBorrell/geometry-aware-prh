"""exp-056 (GPU, ~1 min): Groger et al.'s released `calibrate_layers` against our scorers, same features and permutations.

BLOOMZ-1b7 (every fourth layer) x DINOv2-S/14 (three blocks) on PRH's 1,024 Wikipedia pairs. Their function recomputes the similarity
from permuted features; ours permute neighbour lists or Gram matrices. Compared: the observed maximum, every permuted maximum,
their threshold, p-value and calibrated score. `restricted`: candidates limited per caption (word rule, overlap limits); their
function gets a similarity that applies the same limit.
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Aristotelian"), str(ROOT / "src"), str(ROOT / "experiments/exp-052-word-disjoint")]
import common as C  # noqa: E402
from common import R36, SC  # noqa: E402

from aristotelian.experiments import layerwise_engine as lwe  # noqa: E402
from aristotelian.prh.preprocess import prepare_features  # noqa: E402
from calibrated_similarity import calibrate_layers  # noqa: E402

R46 = R36._module("exp046_run", ROOT / "experiments/exp-046-unimodal/run.py")
R53 = R36._module("exp053_run", ROOT / "experiments/exp-053-trend-breakdown/run.py")
R55 = R36._module("exp055_run", ROOT / "experiments/exp-055-overlap-frontier/run.py")
B, n, FEATURES = 20, 1024, ROOT / "results/prh_small/aristotelian/features/minhuh/prh/wit_1024"


def load(name: str, cls: str) -> list:
    x = torch.load(FEATURES / f"{name}_pool-{cls}.pt", weights_only=False)
    x = x["feats"] if isinstance(x, dict) else x
    return [F.normalize(prepare_features(x[:, i].float(), q=0.95), dim=-1).cuda() for i in range(x.shape[1])]


X, Y = load("bigscience_bloomz-1b7", "avg_prompt-False_cid-0"), load("vit_small_patch14_dinov2.lvd142m", "cls_prompt-False")
X, Y = X[::4], [Y[i] for i in torch.linspace(0, len(Y) - 1, 3).round().long().tolist()]
gen = torch.Generator().manual_seed(0)
perms = [torch.randperm(n, generator=gen).cuda() for _ in range(B)]
off = ~torch.eye(n, dtype=torch.bool, device="cuda")
rule = (torch.rand(n, n, generator=torch.Generator().manual_seed(5)) < torch.linspace(.45, .95, n)[:, None]).cuda() & off


def knn_sim(k, allowed):
    def near(x):
        return torch.zeros(n, n, device="cuda").scatter_(1, (x @ x.T).masked_fill_(~allowed, float("-inf")).topk(k, 1).indices, 1)

    return lambda x, y: (near(x) * near(y)).sum() / (n * k)


def cka_sim(x, y):
    x, y = x.double() - x.double().mean(0), y.double() - y.double().mean(0)
    return (x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm())


def theirs(sim):
    """Their function; the similarities it computes are recorded, so its permuted maxima can be read off."""
    seen, order = [], iter(perms)

    def record(x, y):
        seen.append(float(sim(x, y)))
        return seen[-1]

    score, p, tau = calibrate_layers(X, Y, record, agg="max", K=B, alpha=0.05, perm_fn=lambda *_: next(order))
    m = torch.tensor(seen, dtype=torch.float64).view(B + 1, -1).max(1).values
    return m[0], m[1:], float(score), float(p), float(tau)


def gated(obs, null):
    s = torch.cat([null, obs.view(1)]).sort().values
    tau = float(s[-(-95 * (len(null) + 1) // 100) - 1])
    return max((float(obs) - tau) / (1 - tau), 0.0), float((1 + (null >= obs).sum()) / (len(null) + 1)), tau


def compare(name, ref, obs, null):
    obs, null = torch.as_tensor(obs, dtype=torch.float64).cpu(), torch.as_tensor(null, dtype=torch.float64).cpu()
    g, p, tau = gated(obs, null)
    print(f"{name:44s} observed {float(obs):.6f} diff {abs(float(obs - ref[0])):.1e} | permuted maxima, largest diff {float((null - ref[1]).abs().max()):.1e}"
          f" | threshold diff {abs(tau - ref[4]):.1e} | p diff {abs(p - ref[3]):.0e} | their score {ref[2]:.4f}, from our null {g:.4f} | observed - null mean {float(obs - null.mean()):.4f}")
    assert max(abs(float(obs - ref[0])), float((null - ref[1]).abs().max()), abs(g - ref[2]), abs(p - ref[3])) < 1e-5


if __name__ == "__main__":
    t0 = time.time()
    print(f"{len(X)} text layers x {len(Y)} vision layers, n = {n}, {B} permutations")
    target, text = SC.Target.build("dinov2", Y, range(3), "cuda"), SC.TextRep([X], "cuda")
    main_ = SC.score(target, text, B, B)
    lists = {c: torch.stack([C.knn_within(x, m, 100) for x in X]).short() for c, m in (("all", off), ("rule", rule))}
    C.MIN_CANDIDATES = 1
    s52 = {c: C.score_all(lists[c], Y, m, B) for c, m in (("all", off), ("rule", rule))}
    sims, every = torch.stack([y @ y.T for y in Y]), torch.arange(n, device="cuda")
    pool = torch.stack([every[off[i]] for i in range(n)]).short()  # exp-055 with every other caption as the pool
    s55 = {k: R55.score(torch.stack([R55.nearest(x @ x.T, pool, k, False) for x in X]), pool, sims, perms, torch.ones(1, n, dtype=torch.bool, device="cuda"), k)[0] / (n * k) for k in (10, 100)}
    for j, k in enumerate((10, 100)):
        ref = theirs(knn_sim(k, off))
        compare(f"k={k}: main comparison (exp-036)", ref, main_["knn"][j].max(), main_["knn_nullmax"][:, j])
        compare(f"k={k}: 19 LLMs, all candidates (exp-052)", ref, s52["all"]["grid"][j].max(), s52["all"]["null"][:, j].max(1).values)
        compare(f"k={k}: overlap limits (exp-055)", ref, s55[k][0].max(), s55[k][1:].flatten(1).max(1).values)
        for c, m in (("all", off), ("rule", rule)):
            ok, tl = torch.ones(1, n, dtype=torch.bool, device="cuda"), lists[c].cpu()
            v = lambda p=None: R53.overlap(tl, R53.vision_buckets(Y, m, [k], p), [k], ok)[0].max()  # noqa: B023, E731
            r = ref if c == "all" else theirs(knn_sim(k, rule))
            if c == "rule":
                compare(f"k={k}: word rule (exp-052)", r, s52[c]["grid"][j].max(), s52[c]["null"][:, j].max(1).values)
            compare(f"k={k}: {c}, k/N curves and added models (053/054)", r, v(), torch.stack([v(p) for p in perms]))
        if k == 10:
            r46 = R46.calibrated(lists["all"], R46.member(torch.stack([C.knn_within(y, off, 10) for y in Y])), perms)
            print(f"{'k=10: word vectors, unimodal (exp-046)':44s} observed diff {abs(r46['raw'] - float(ref[0])):.1e} | null mean diff {abs(r46['null'] - float(ref[1].mean())):.1e}")
            knn = [C.knn_within(z, off, 10) for z in (*X, *Y)]
            e = lwe.compute_alignment_gated_knn_cached(knn[: len(X)], knn[len(X) :], topk=10, num_permutations=200, seed=0)
            print(f"{'k=10: their PRH pipeline (own permutations)':44s} raw {e['raw_score']:.6f}, null mean {e['mu0']:.6f}, threshold {e['tau_alpha']:.6f}, score {e['g_score']:.4f}")
    compare("CKA: main comparison (exp-036)", theirs(cka_sim), main_["cka"].max(), main_["cka_nullmax"])
    print(f"{time.time() - t0:.0f}s")
