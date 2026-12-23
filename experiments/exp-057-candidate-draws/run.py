"""exp-057 (GPU, local): how much do scores at limited overlap vary with the random draw of 1,000 candidates?

COCO, tau = 0, five LLMs (one per family, the layers kept in exp-049), word counts with and without function words, and the
content lemmas themselves; exp-055's code for candidates, neighbours, scores and the null (20 pairings, the same in every draw).
    python run.py --draws 2                 null.npz: two draws with their nulls (nearly all of the time)
    python run.py --draws 25 --perms 0      draws.npz: 25 draws (the first two are the same), raw scores only
Both hold per-image overlaps at the best layers. text.json: permitted pairs that still share a word.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("exp055_run", ROOT / "experiments/exp-055-overlap-frontier/run.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
R, OUT = ROOT / "results", ROOT / "results/exp-057-candidate-draws"
FEATS = R / "exp-049-alignment-anatomy/features"
VISION = ["dinov2g", "maeh", "ijepah", "augregl"]
KS = (10, 100)


def unit(x) -> torch.Tensor:
    return E.R36._dense_unit(x.float() if torch.is_tensor(x) else x).cuda()


def word_level(texts: list[str]) -> dict:
    from sklearn.feature_extraction.text import CountVectorizer

    count = lambda t: CountVectorizer(lowercase=True, dtype=np.float32).fit_transform(t)  # noqa: E731
    return {"counts": count(texts), "counts_nofw": count(E.C.without_function_words(texts))}


def setup(key: str):
    a = SimpleNamespace(prep=R / "exp-055-overlap-frontier/prep", device="cuda", limit=None)
    texts, (x, used) = E.C.texts_of(R / "exp-036-regime-ladder", key), E.incidence(a, key)
    j = E.overlap(x, E.weights(a, key, used)["wikitext"])
    return texts, x, (j <= 0).fill_diagonal_(False)


@torch.no_grad()
def residual(key: str) -> dict:
    """Permitted pairs (no shared content lemma) with a non-zero similarity under word counts, with and without function words."""
    texts, _, ok = setup(key)
    out = {}
    for name, f in word_level(texts).items():
        u = unit(f)
        out[name] = sum(int(((u[s : s + 1024] @ u.T > 0) & ok[s : s + 1024]).sum()) for s in range(0, len(u), 1024)) / int(ok.sum())
        del u
    return out


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--draws", type=int, default=25)
    p.add_argument("--perms", type=int, default=20)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    text = {k: residual(k) for k in ("coco/c1", "wit/orig")}
    (OUT / "text.json").write_text(json.dumps(text))
    print("permitted pairs with a shared word", text, flush=True)
    texts, x, ok = setup("coco/c1")
    n, t0 = len(texts), time.time()
    sims, spans, at = [], {}, 0
    word = word_level(texts)
    for name, f in {**word, "content": x}.items():
        u = unit(f)
        sims.append((u @ u.T).half().cpu())
        spans[name], at = (at, at + 1), at + 1
    ties = at
    for f in sorted(FEATS.glob("llm__*.pt")):
        q = torch.load(f, map_location="cpu", weights_only=False)
        for i in range(q["layers"].shape[1]):
            u = unit(q["layers"][:, i])
            sims.append((u @ u.T).cpu())
        spans[f.stem], at = (at, at + q["layers"].shape[1]), at + q["layers"].shape[1]
    prepared, vis = E.R36._module("exp016_measure", ROOT / "experiments/exp-016-positive-controls/measure.py").prepared_layers, []
    for v in VISION:
        for q in prepared(FEATS / f"vision__{v}.pt")[0][:7]:  # with PRH's clipping, as in exp-055
            u = unit(q)
            vis.append(u @ u.T)
    vis, V = torch.stack(vis), len(vis) // len(VISION)
    masks = torch.ones(1, n, dtype=torch.bool, device="cuda")
    perms = [torch.randperm(n, generator=torch.Generator().manual_seed(s)).cuda() for s in range(a.perms)]
    raw, null = (np.zeros((a.draws, len(KS), len(spans), len(VISION))) for _ in range(2))
    per = np.zeros((a.draws, len(KS), len(spans), len(VISION), n), np.float16)
    gen = torch.Generator(device="cuda").manual_seed(57)
    print(f"{at} text layers, {len(vis)} vision layers, {time.time() - t0:.0f}s", flush=True)
    for d in range(a.draws):
        pool, full = E.pools(ok, 1000, torch.rand(n, n, device="cuda", generator=gen).clamp_(1e-7))
        assert bool(full.all())
        lists = torch.stack([E.nearest(s.cuda(), pool, 100, i < ties) for i, s in enumerate(sims)])
        for q, k in enumerate(KS):
            g = E.score(lists, pool, vis, perms, masks, k, 128)[0].cpu().numpy() / n / k  # [1 + P, L, V]
            for r, (lo, hi) in enumerate(spans.values()):
                for v in range(len(VISION)):
                    c = g[:, lo:hi, v * V : (v + 1) * V]
                    raw[d, q, r, v], null[d, q, r, v] = c[0].max(), c[1:].reshape(a.perms, -1).max(1).mean() if a.perms else np.nan
                    i, u = divmod(int(c[0].argmax()), V)
                    per[d, q, r, v] = E.items(lists[lo + i], pool, vis[v * V + u], k).cpu().numpy()
        print(f"draw {d}: {time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    np.savez(OUT / ("null.npz" if a.perms else "draws.npz"), raw=raw, null=null, per=per, reps=list(spans), vision=VISION)


if __name__ == "__main__":
    main()
