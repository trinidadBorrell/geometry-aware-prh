"""exp-046 on CPU, from features already on the volume (no forward passes). Same score as `run.py`: the maximum mutual
10-NN over all layer pairs minus the mean of the same maximum under 200 random pairings (Groger et al., Algorithm 2).

Stages (each appends to a .jsonl and skips what is there):
- `lists`: neighbour lists of the 12 lexical representations and 5 vision models on the four caption sets, and of ten LLMs
  and the lexical representations on COCO's five caption sets (exp-039's features).
- `pairs`: COCO: every pair among LLMs, vision models and lexical representations; other sets: the same without LLMs.
- `captions`: COCO: each of the five caption sets against each vision model, and one text representation on two
  people's captions of the same images (all layer pairs, and same-layer pairs only).
- `kn`: lexical representations against DINOv2 over exp-044's neighbourhood sizes (20 permutations, as there).
- `panel`: COCO: nine more LLMs against each vision model. `wit1024`: PRH's 1,024 Wikipedia images, its 17 vision models.
- `disjoint`: lexical representations against each vision model between captions without a shared content word (exp-040).

    uv run --with numba --with nltk python experiments/exp-046-unimodal/cpu.py lists,pairs,captions,kn,disjoint \\
        --e1 <dir> --prep <dir> --five <json> --exp029 <dir> --vectors <dir> --activations <dir> --out <dir> --lists <dir>
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import itertools
import json
import time
from pathlib import Path

import numba as nb
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location("exp046_run", Path(__file__).with_name("run.py"))
X = importlib.util.module_from_spec(_s)
_s.loader.exec_module(X)
R36, SC, K, LEX, SETS = X.R36, X.SC, X.K, X.LEX, X.SETS


# ---------------------------------------------------------------- the score


@nb.njit(parallel=True)
def _counts(a, b, p, inv, K):
    """Shared neighbours summed over items, [La, Lb]. Item inv[r] of a is paired with item r of b."""
    La, n, _ = a.shape
    Lb, T = b.shape[0], 64
    part = np.zeros((T, La, Lb), np.int64)
    for t in nb.prange(T):
        mark = np.full(n, -1, np.int32)
        for r in range(t * n // T, (t + 1) * n // T):
            q = inv[r]
            for v in range(Lb):
                s = r * Lb + v
                for j in range(K):
                    mark[b[v, r, j]] = s
                for u in range(La):
                    c = 0
                    for j in range(K):
                        c += mark[p[a[u, q, j]]] == s
                    part[t, u, v] += c
    out = np.zeros((La, Lb), np.int64)
    for t in range(T):
        out += part[t]
    return out


@nb.njit(parallel=True)
def _counts_ks(a, b, p, inv, ks):
    """As `_counts` for several neighbourhood sizes at once, [La, Lb, len(ks)]."""
    La, n, kmax = a.shape
    Lb, T = b.shape[0], 64
    part = np.zeros((T, La, Lb, len(ks)), np.int64)
    for t in nb.prange(T):
        rank = np.full(n, kmax, np.int32)
        for r in range(t * n // T, (t + 1) * n // T):
            q = inv[r]
            for v in range(Lb):
                for j in range(kmax):
                    rank[b[v, r, j]] = j
                for u in range(La):
                    for j in range(kmax):
                        m = max(j, rank[p[a[u, q, j]]])
                        for i in range(len(ks)):
                            part[t, u, v, i] += m < ks[i]
                for j in range(kmax):
                    rank[b[v, r, j]] = kmax
    out = np.zeros((La, Lb, len(ks)), np.int64)
    for t in range(T):
        out += part[t]
    return out


@nb.njit(parallel=True)
def _top_allowed(sim, allowed, p, k):
    """k nearest neighbours within `allowed` of each item, for the similarity matrix re-paired by p."""
    n = len(sim)
    out = np.empty((n, k), np.int32)
    for i in nb.prange(n):
        row, s = np.empty(n, np.float32), sim[p[i]]
        for j in range(n):
            row[j] = -s[p[j]] if allowed[i, j] else np.inf
        c = np.argpartition(row, k)[:k]
        out[i] = c[np.argsort(row[c])]
    return out


def _restricted(t, sim, allowed, p, ks) -> np.ndarray:
    """Overlap of text lists t [reps, n, k] with a vision layer re-paired by p, both within `allowed`: [reps, ks]."""
    one = np.arange(len(sim))
    return _counts_ks(t, _top_allowed(sim, allowed, p, int(ks.max()))[None], one, one, ks)[:, 0] / (len(sim) * ks)


def perms(n: int, count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    gen = torch.Generator().manual_seed(0)
    ps = [torch.randperm(n, generator=gen).numpy() for _ in range(count)]
    return [(p, np.argsort(p)) for p in ps]


def calibrated(a: np.ndarray, b: np.ndarray, ps: list, same_layer: bool = False) -> dict:
    n, one = a.shape[1], np.arange(a.shape[1])
    g = _counts(a, b, one, one, K) / (n * K)
    null = np.array([_counts(a, b, p, q, K).max() for p, q in ps]) / (n * K)
    i, j = np.unravel_index(g.argmax(), g.shape)
    out = {"raw": float(g.max()), "null": float(null.mean()), "null_sd": float(null.std(ddof=1)), "cell": [int(i), int(j)], "shape": list(g.shape), "n": n}
    if len(a) == 1:
        out["grid"] = g[0].round(6).tolist()  # per layer of b
    if same_layer:
        out["same_layer_raw"] = float(np.diag(g).max())
    return out


# ---------------------------------------------------------------- neighbour lists


def knn(x, k: int, ties: bool) -> np.ndarray:
    """[n, d] -> [n, k]. ties: exact ties broken as in E1 (sparse word representations); else a partial sort."""
    u = R36._dense_unit(x)
    if ties:
        return SC.knn_indices(u, k, SC.TIE_SEED, chunk=1024).numpy().astype(np.int32)
    out = []
    for s in range(0, len(u), 1024):
        sim = u[s : s + 1024] @ u.T
        sim[torch.arange(len(sim)), torch.arange(s, s + len(sim))] = float("-inf")
        out.append(sim.topk(k, dim=1).indices)
    return torch.cat(out).numpy().astype(np.int32)


class Lists:
    def __init__(self, a):
        self.a, self.d = a, X.Data(a)

    def vision_layers(self, ds: str, key: str):
        M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
        index = json.loads((self.a.e1 / "data/vision_index.json").read_text())
        return [x[: self.a.limit] for x in M16.prepared_layers(Path(index[f"{key}/{ds}_eval"]))[0][:7]]

    def get(self, name: str, make) -> np.ndarray:
        f = self.a.lists / f"{name.replace('/', '__')}.npy"
        if not f.exists():
            t0, v = time.time(), make()
            np.save(f, v)
            R36.log(f"lists {name} {v.shape}, {time.time() - t0:.0f}s")
        return np.load(f)

    def vision(self, ds: str) -> dict:
        kmax = self.a.kmax
        return {k: self.get(f"vision__{ds}__{k}", lambda k=k: np.stack([knn(x, kmax if k == "dinov2g" else 100, False) for x in self.vision_layers(ds, k)]))
                for k in R36.PREP.VISION}  # fmt: skip

    def lexical(self, tag: str, texts: list[str]) -> dict:
        names = {r: f"lexical__{tag}__{r}" for r in LEX}
        if not all((self.a.lists / f"{v}.npy").exists() for v in names.values()):
            f = self.d.lexical(texts)
            for r, v in names.items():
                self.get(v, lambda r=r, f=f: knn(f[r], self.a.kmax, True)[None])
        return {r: np.load(self.a.lists / f"{v}.npy") for r, v in names.items()}

    def llm(self, repo: str, j: int) -> np.ndarray:
        def make():
            x = torch.load(self.a.activations / repo.replace("/", "__") / "coco_eval_5captions" / f"features_c{j}.pt", map_location="cpu", mmap=True)[: self.a.limit]
            return np.stack([knn(x[:, i].float(), 100, False) for i in range(x.shape[1])])

        return self.get(f"llm__coco_c{j + 1}__{repo}", make)


def stage_lists(a, z: Lists) -> None:
    for ds, c in SETS:
        z.lexical(f"{ds}_{c}", z.d.texts[ds, c])
        z.vision(ds)
    for j, t in enumerate(z.d.five):
        z.lexical(f"coco_c{j + 1}", t)
    for repo in a.llms:
        for j in range(5):
            z.llm(repo, j)
        gc.collect()


# ---------------------------------------------------------------- scores


def stage_pairs(a, z: Lists) -> None:
    path, stored = a.out / "pairs.jsonl", X.e1_scores(a)
    have = X.seen(path, "dataset", "set", "a", "b")
    for ds, c in SETS:
        t0, n = time.time(), len(z.d.texts[ds, c])
        ps = perms(n, a.perms)
        reps = {f"lexical/{k}": v for k, v in z.lexical(f"{ds}_{c}", z.d.texts[ds, c]).items()}
        if ds == "coco":
            reps |= {f"llm/{r}": z.llm(r, 0) for r in a.llms}
        reps |= {f"vision/{k}": v for k, v in z.vision(ds).items()}
        reps = {k: np.ascontiguousarray(v[:, :, :K]) for k, v in reps.items()}
        gap = []
        for x, y in itertools.combinations(reps, 2):
            if (ds, c, x, y) in have:
                continue
            r = calibrated(reps[x], reps[y], ps)
            name = x.split("/", 1)[1] + ("/intact" if x.startswith("llm") else "")
            if y.startswith("vision") and (s := stored.get((ds, c, y.split("/")[1], name))) is not None:
                r["e1"] = s
                gap.append(abs(r["raw"] - r["null"] - s))
            X.append(path, [{"dataset": ds, "set": c, "a": x, "b": y, **r}])
        R36.log(f"pairs {ds}/{c}: {time.time() - t0:.0f}s; largest difference from E1 {max(gap, default=0):.5f} over {len(gap)} pairs")
        assert a.limit or max(gap, default=0) < 0.004


def stage_captions(a, z: Lists) -> None:
    path = a.out / "captions.jsonl"
    have, ps = X.seen(path, "a", "b", "i", "j"), perms(len(z.d.five[0]), a.perms)
    vis = {k: np.ascontiguousarray(v[:, :, :K]) for k, v in z.vision("coco").items()}
    lex = [z.lexical(f"coco_c{j + 1}", t) for j, t in enumerate(z.d.five)]
    for x in [*[f"lexical/{r}" for r in LEX], *[f"llm/{r}" for r in a.llms]]:
        kind, r = x.split("/", 1)
        idx = [np.ascontiguousarray((lex[j][r] if kind == "lexical" else z.llm(r, j))[:, :, :K]) for j in range(5)]
        for j in range(5):
            for k, v in vis.items():
                if (x, f"vision/{k}", j, j) not in have:
                    X.append(path, [{"a": x, "b": f"vision/{k}", "i": j, "j": j, **calibrated(idx[j], v, ps)}])
        for i, j in itertools.combinations(range(5), 2):
            if (x, x, i, j) not in have:
                X.append(path, [{"a": x, "b": x, "i": i, "j": j, **calibrated(idx[i], idx[j], ps, same_layer=True)}])
        R36.log(f"captions {x}")


def stage_kn(a, z: Lists) -> None:
    R44 = R36._module("exp044_run", ROOT / "exp-044-neighbourhood-size" / "run.py")
    path = a.out / "kn.jsonl"
    have = X.seen(path, "dataset", "set", "rep")
    for ds, c in SETS:
        n = len(z.d.texts[ds, c])
        ks = np.array(sorted(k for k in R44.sizes(n) if k <= a.kmax))
        m, one, ps = int(ks.max()), np.arange(n), perms(n, 20)
        v = np.ascontiguousarray(z.vision(ds)["dinov2g"][:, :, :m])
        for r, x in z.lexical(f"{ds}_{c}", z.d.texts[ds, c]).items():
            if (ds, c, r) in have:
                continue
            x = np.ascontiguousarray(x[:, :, :m])
            raw = (_counts_ks(x, v, one, one, ks) / (n * ks)).max((0, 1))
            null = np.mean([(_counts_ks(x, v, p, q, ks) / (n * ks)).max((0, 1)) for p, q in ps], 0)
            X.append(path, [{"dataset": ds, "set": c, "rep": r, "target": "dinov2g", "n": n, "ks": ks.tolist(), "raw": raw.tolist(), "null": null.tolist()}])
        R36.log(f"kn {ds}/{c}")


def stage_disjoint(a, z: Lists) -> None:
    R40 = R36._module("exp040", ROOT / "exp-040-beyond-words" / "beyond_words.py")
    path, ks = a.out / "disjoint.jsonl", np.array(R40.KS)
    have = X.seen(path, "dataset", "target")
    for ds, c in SETS[:2]:
        texts = z.d.texts[ds, c]
        n, one = len(texts), np.arange(len(texts))
        allowed, _ = R40.disjoint_mask(texts)
        if allowed.sum(1).min() <= ks.max():
            assert a.limit
            continue
        f = z.d.lexical(texts)
        t = np.stack([_top_allowed((u @ u.T).numpy(), allowed, one, int(ks.max())) for u in (R36._dense_unit(f[r]) for r in LEX)])
        del f
        ps = perms(n, 100)
        for key in R36.PREP.VISION:
            if (ds, key) in have:
                continue
            t0, obs, null = time.time(), [], []
            for x in z.vision_layers(ds, key):
                u = R36._dense_unit(x)
                s = (u @ u.T).numpy()
                obs.append(_restricted(t, s, allowed, one, ks))
                null.append([_restricted(t, s, allowed, p, ks) for p, _ in ps])
            raw, mu = np.max(obs, 0), np.max(null, 0).mean(0)  # maximum over vision layers: [reps, ks]
            X.append(path, [{"dataset": ds, "target": key, "rep": r, "k": int(k), "raw": float(raw[i, q]), "null": float(mu[i, q])}
                            for i, r in enumerate(LEX) for q, k in enumerate(ks)])  # fmt: skip
            R36.log(f"disjoint {ds} {key}: {time.time() - t0:.0f}s")


def stage_panel(a, z: Lists) -> None:
    """COCO: the nine LLMs outside the main comparison against the vision models (capability trends)."""
    path = a.out / "panel.jsonl"
    have, ps = X.seen(path, "a", "b"), perms(len(z.d.five[0]), a.perms)
    vis = {k: np.ascontiguousarray(v[:, :, :K]) for k, v in z.vision("coco").items()}
    for r in X.EXTRA:
        if a.limit and r not in a.llms:
            continue
        x = np.ascontiguousarray(z.llm(r, 0)[:, :, :K])
        X.append(path, [{"a": f"llm/{r}", "b": f"vision/{k}", **calibrated(x, v, ps)} for k, v in vis.items() if (f"llm/{r}", f"vision/{k}") not in have])
        R36.log(f"panel {r}")


def stage_wit1024(a, z: Lists) -> None:
    """PRH's 1,024 Wikipedia images (exp-037, exp-038): its 17 vision models, all blocks, against each other and against the
    lexical representations. LLM scores on this set are exp-037's and exp-038's."""
    from geoprh import activation_cache as ac
    from geoprh import prh_calibration as PC

    path, texts = a.out / "wit1024.jsonl", json.loads(a.wit1024.read_text(encoding="utf-8"))
    have, ps = X.seen(path, "a", "b"), perms(len(texts), a.perms)
    var = ac.Variant(dataset="minhuh/prh", subset="wit_1024", pool="cls", caption_idx=None, modality="vision")
    f = z.d.lexical(texts)
    reps = {f"lexical/{r}": knn(f[r], K, True)[None] for r in LEX}
    for d in sorted(a.activations.glob("vit_*")):
        if ac.cached_layers(a.activations, d.name, var):
            x = PC._layers(d.name, var, a.activations, 0.95, "cpu")
            assert len(x) == len(texts)
            reps[f"vision/{d.name}"] = np.stack([knn(x[:, i], K, False) for i in range(x.shape[1])])
    R36.log(f"wit1024: {len(reps) - len(LEX)} vision models")
    for x, y in itertools.combinations(reps, 2):
        if (x, y) not in have:
            X.append(path, [{"a": x, "b": y, **calibrated(reps[x], reps[y], ps)}])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages")
    for x in ("e1", "prep", "five", "exp029", "vectors", "activations", "out", "lists"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--wit1024", type=Path, help="captions of PRH's 1,024 Wikipedia images")
    p.add_argument("--llms", type=lambda s: s.split(","), default=R36.CORE_LLMS)
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--kmax", type=int, default=1024)
    p.add_argument("--limit", type=int, default=None, help="first images only (smoke test)")
    a = p.parse_args()
    for x in (a.out, a.lists):
        x.mkdir(parents=True, exist_ok=True)
    z = Lists(a)
    for s in a.stages.split(","):
        R36.log(f"=== {s}")
        {"lists": stage_lists, "pairs": stage_pairs, "captions": stage_captions, "kn": stage_kn, "disjoint": stage_disjoint,
         "panel": stage_panel, "wit1024": stage_wit1024}[s](a, z)


if __name__ == "__main__":
    main()
