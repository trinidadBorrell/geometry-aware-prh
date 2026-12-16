"""exp-047: what alignment is sensitive to - objects, attributes, relations, and what belongs to what.

For each representation (an LLM, or `lexical`: word counts, TF-IDF, five sets of word vectors) and each vision model:
A. SugarCrepe++, all items. A caption (original P1, false N, P1 without the edited words D, another person's O) looks for its
   neighbours among the original captions of all 1,542 images, its own image left out. Per caption: share of its k nearest
   that are also the image's k nearest, at the layer pair that is best for the original captions (same pair for all).
   `pair`: correlation of the caption's and the image's similarities to the pool. `set_*`: the paper's older scoring, all
   captions of a category replaced at once.
B. COCO-5k, each of the five caption sets: calibrated alignment, and per-image overlaps at one layer pair for the five.
C. COCO-5k caption 1 with word classes kept or removed: calibrated alignment at its own best layer pair.

LLM layers: every hidden state, mean over tokens, one clamp value per LLM (q = 0.95 over caption 1), l2.
With --paraphrases <dir of an earlier run>: A only, for P1, N and the dataset's paraphrase P2, with that run's clamp values.
Writes <out>/<rep>.npz and <out>/<rep>.json; skips a representation whose files exist.

    uv run python experiments/exp-047-objects-binding/run.py --reps lexical,Qwen/Qwen2.5-7B --texts <texts.json.gz> \\
        --e1 <exp-036 dir> --exp029 <dir> --vectors <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
K, KS, TIE = 10, (10, 100), 0
VECTORS = ["glove", "glove24", "fasttext", "wiki300", "web300"]
LEX = ["counts", "tfidf_wt", *[f"{v}_{w}" for w in ("mean", "wt") for v in VECTORS]]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


# ---------------------------------------------------------------- scores


@torch.no_grad()
def pool_knn(q: torch.Tensor, pool: torch.Tensor, own: torch.Tensor, k: int) -> torch.Tensor:
    """[m, k] nearest rows of `pool` for each query, its own image left out; exact ties in one fixed random order."""
    perm = torch.randperm(len(pool), generator=torch.Generator().manual_seed(TIE)).to(q.device)
    s = (q.double() @ pool.double().T).round(decimals=9)  # equal cosines stay equal whatever the rounding
    s[torch.arange(len(q), device=q.device), own] = -torch.inf
    return perm[s[:, perm].sort(dim=1, descending=True, stable=True).indices[:, :k]]


def overlap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Shared entries of two neighbour lists per row, as a share."""
    return (a[:, :, None] == b[:, None, :]).any(-1).float().mean(1)


@torch.no_grad()
def profile_score(q, pool, vis, own) -> torch.Tensor:
    """Correlation over the pool of the caption's similarities and the image's, its own image left out."""

    def unit(s):
        s = s.double()
        m = torch.ones_like(s)
        m[torch.arange(len(s), device=s.device), own] = 0
        s = (s - (s * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)) * m
        return F.normalize(s, dim=1)

    return (unit(q.double() @ pool.double().T) * unit(vis[own] @ vis.T)).sum(1).float()


def member(idx: torch.Tensor, k: int) -> torch.Tensor:
    L, n, _ = idx.shape
    return torch.zeros(L, n, n, dtype=torch.bool, device=idx.device).scatter_(2, idx[:, :, :k].long(), True)


@torch.no_grad()
def calibrated(a: torch.Tensor, mb: torch.Tensor, perms: list, k: int = K) -> tuple[dict, torch.Tensor]:
    """Maximum mutual k-NN over all layer pairs minus the mean of the same maximum under random pairings (Groger et al.,
    Algorithm 2), as exp-046. a: lists [La, n, >=k]; mb: member(b) [Lb, n, n]. Also the overlap counts [Lb, n, La]."""
    La, n, _ = a.shape
    x = a[:, :, :k].long()

    def counts(p=None):
        y = x
        if p is not None:
            inv = torch.empty_like(p)
            inv[p] = torch.arange(n, device=p.device)
            y = p[x[:, inv]]
        flat = y.permute(1, 0, 2).reshape(n, La * k)
        return torch.stack([m.gather(1, flat).view(n, La, k).sum(-1) for m in mb])

    obs = counts()
    g = obs.double().mean(1) / k
    b, i = divmod(int(g.argmax()), La)
    null = torch.stack([counts(p).sum(1).max() for p in perms]).double() / (n * k)
    return {"raw": float(g.max()), "null": float(null.mean()), "cell": [i, b]}, obs


def lists(layers: list[torch.Tensor], k: int) -> torch.Tensor:
    from geoprh.metrics import knn_indices

    return torch.stack([knn_indices(x.to(DEV).float(), k, TIE) for x in layers])


# ---------------------------------------------------------------- captions and images


class Data:
    def __init__(self, path: Path, limit: int | None = None):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            z = json.load(fh)
        self.five, self.masks, self.items = z["five"], z["masks"], z["items"]
        self.pool, self.pool_text, self.files = z["pool"], z["pool_text"], z["files"]
        if limit:  # smoke test: first images only
            keep = [i for i, p in enumerate(self.pool) if p < limit]
            self.pool, self.pool_text = self.pool[: len(keep)], self.pool_text[: len(keep)]
            self.items = [x for x in self.items if x["image"] < len(keep)]
            self.five, self.masks = [c[:limit] for c in self.five], {k: v[:limit] for k, v in self.masks.items()}
        self.uniq = sorted({t for t in self.pool_text} | {x[k] for x in self.items for k in ("P1", "N", "D", "P2") if x.get(k)})
        self.row = {t: i for i, t in enumerate(self.uniq)}
        self.own = torch.tensor([x["image"] for x in self.items])

    def all_texts(self) -> list[str]:
        return self.uniq + [t for c in self.five for t in c]


def vision(e1: Path, n: int, files: list[str]) -> dict:
    sys.path.insert(0, str(ROOT / "exp-036-regime-ladder"))
    import run as R36

    M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
    index = json.loads((e1 / "data/vision_index.json").read_text())
    out = {}
    for key in R36.PREP.VISION:
        layers, _ = M16.prepared_layers(Path(index[f"{key}/coco_eval"]))
        assert len(layers[0]) == len(files) == 5000
        out[key] = [x[:n].contiguous() for x in layers[:7]]
    return out


class LLM:
    def __init__(self, repo: str, c1: list[str], tokens: int, clamp: float | None = None):
        import run as R36

        self.R26 = R36._module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
        self.P2 = R36._module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
        self.repo, self.tokens = repo, tokens
        self.model, self.tok = R36.load_llm(repo)
        self.clamp = clamp or float(self.R26.clamp_value(self._raw(c1), DEV))

    def _raw(self, texts):
        ids = self.P2.tokenise(self.tok, [t if t.strip() else "." for t in texts], True)
        with torch.no_grad():
            return self.P2.X20.mean_pooled_ids(self.model.base_model, self.tok, ids, self.tokens)

    def __call__(self, texts) -> dict:
        f = self._raw(texts)
        return {self.repo: [F.normalize(f[:, i].to(DEV).clamp(-self.clamp, self.clamp), dim=-1).cpu() for i in range(f.shape[1])]}


class Lexical:
    """Word counts, TF-IDF (WikiText IDF) and word vectors, unweighted and weighted; nothing fitted on the captions."""

    def __init__(self, texts, exp029: Path, vectors: Path, out: Path):
        import run_fixed as RF
        import scipy.sparse as sp
        from sklearn.feature_extraction.text import CountVectorizer

        R43 = RF.R36._module("exp043_run", ROOT / "exp-043-lexical-ladder" / "run.py")
        self.cv = CountVectorizer(lowercase=True, dtype=np.float32).fit(texts)
        words = self.cv.get_feature_names_out()
        idf = RF.wikitext_idf(list(words), out / "wikitext103_df.json")
        self.w = sp.diags(np.array([idf[t] for t in words], dtype=np.float32))
        self.m = {}
        tables = dict(RF.load_vectors(exp029))
        for k, f in R43.VECTORS.items():
            tables[k] = R43.read_vectors(vectors / f, set(words))
        for v in VECTORS:
            m = np.zeros((len(words), 300), dtype=np.float32)
            for i, t in enumerate(words):
                if isinstance(tables[v], tuple):
                    r = tables[v][0].get(str(t), -1)
                    if r >= 0:
                        m[i] = tables[v][1][r]
                elif t in tables[v]:
                    m[i] = tables[v][t]
            self.m[v] = m

    def __call__(self, texts) -> dict:
        x = self.cv.transform(texts)
        s = x.copy()
        s.data = 1 + np.log(s.data)
        out = {"counts": x.toarray(), "tfidf_wt": (s @ self.w).toarray()}
        for v in VECTORS:
            out[f"{v}_mean"], out[f"{v}_wt"] = x @ self.m[v], (x @ self.w) @ self.m[v]
        return {r: [F.normalize(torch.as_tensor(np.asarray(f)).double(), dim=-1)] for r, f in out.items()}


# ---------------------------------------------------------------- the three studies


@torch.no_grad()
def study_a(d: Data, feats: list, five: list | None, vis: dict) -> tuple[dict, dict]:
    """feats: layers of d.uniq; five: [5][layers] for the pool images. Returns arrays [items] and the layer pairs."""
    own, arr, cells = d.own.to(DEV), {}, {}
    ref, n = torch.tensor([d.row[t] for t in d.pool_text]), len(d.pool)
    me, kmax = torch.arange(n, device=DEV), max(KS)
    rows = {c: torch.tensor([d.row[x[c]] if x[c] else 0 for x in d.items]) for c in (("P1", "N", "D") if five else ("P1", "N", "P2"))}
    none = torch.tensor([not x["D"] for x in d.items])
    other = torch.tensor([x["O"] for x in d.items])
    base = [pool_knn(x[ref].to(DEV), x[ref].to(DEV), me, kmax) for x in feats]
    for key, layers in vis.items():
        V = [x[d.pool].to(DEV) for x in layers]
        kv = [pool_knn(v, v, me, kmax) for v in V]
        for k in KS:
            g = torch.tensor([[float(overlap(b[:, :k], q[:, :k]).mean()) for q in kv] for b in base])
            i, j = divmod(int(g.argmax()), len(kv))
            cells[f"{key}/k{k}"] = {"cell": [i, j], "raw": float(g.max()), "chance": k / (n - 1)}
            X, kvj = feats[i], kv[j][own, :k]
            P = X[ref].to(DEV)
            q = {c: X[r].to(DEV) for c, r in rows.items()}
            q |= {} if five is None else {f"O{o}": torch.stack([five[c][i][m] for c, m in zip(other[:, o].tolist(), d.own.tolist(), strict=True)]).to(DEV) for o in range(4)}
            for c, x in q.items():
                s = overlap(pool_knn(x, P, own, k), kvj)
                p = profile_score(x, P, V[j], own) if k == K else None
                if c == "D":
                    s[none.to(DEV)] = torch.nan
                    if p is not None:
                        p[none.to(DEV)] = torch.nan
                arr[f"A/{key}/k{k}/{c}"] = s.cpu().numpy()
                if p is not None:
                    arr[f"A/{key}/pair/{c}"] = p.cpu().numpy()
            if k == K:  # the older scoring: every caption of a category replaced at once, first item of each image
                for cat in sorted({x["cat"] for x in d.items}):
                    first = {}
                    for t, x in enumerate(d.items):
                        if x["cat"] == cat:
                            first.setdefault(x["image"], t)
                    t = torch.tensor(list(first.values()))
                    if len(t) <= K + 1:
                        continue
                    z, e = V[j][own[t.to(DEV)]], torch.arange(len(t), device=DEV)
                    kz = pool_knn(z, z, e, K)
                    for c in set(rows) - {"D"}:
                        x = X[rows[c][t]].to(DEV)
                        arr[f"set/{key}/{cat}/{c}"] = overlap(pool_knn(x, x, e, K), kz).cpu().numpy()
    return arr, cells


def study_c(layers: list, vis_members: dict, perms: list, few: list) -> tuple[dict, dict, dict]:
    idx = lists(layers, max(KS) if few else K)
    out, items, grids = {}, {}, {}
    for key, m in vis_members.items():
        r, obs = calibrated(idx, m[K], perms)
        i, b = r["cell"]
        out[key], items[key], grids[key] = r, obs[b, :, i].byte().cpu().numpy(), obs
        if few and key == "dinov2g":
            out[f"{key}/k100"] = calibrated(idx, m[100], few, 100)[0]
    return out, items, grids


def run_paraphrases(reps: str, a, d: Data, vis: dict) -> None:
    old = lambda r: json.loads((a.paraphrases / f"{r.replace('/', '__')}.json").read_text())  # noqa: E731
    enc = Lexical(d.uniq, a.exp029, a.vectors, a.out) if reps == "lexical" else LLM(reps, [], a.tokens, old(reps)["clamp"])
    for r, layers in enc(d.uniq).items():
        arr, cells = study_a(d, layers, None, vis)
        z = np.load(a.paraphrases / f"{r.replace('/', '__')}.npz")
        off = max(float(np.abs(arr[f"A/{v}/k10/{c}"].mean() - z[f"A/{v}/k10/{c}"].astype(float).mean())) for v in vis for c in ("P1", "N"))
        log(f"{r}: largest change of a P1 or N mean against the earlier run {off:.5f}")
        np.savez_compressed(a.out / f"{r.replace('/', '__')}.npz", **arr)
        (a.out / f"{r.replace('/', '__')}.json").write_text(json.dumps({"rep": r, "A": cells, "off": off}))


def run(reps: str, a, d: Data, vis: dict, members: dict, perms: list) -> None:
    n, t0 = len(d.five[0]), time.time()
    enc = Lexical(d.all_texts(), a.exp029, a.vectors, a.out) if reps == "lexical" else LLM(reps, d.five[0], a.tokens)
    log(f"{reps}: ready, {time.time() - t0:.0f}s")
    names = LEX if reps == "lexical" else [reps]
    arr, meta = {r: {} for r in names}, {r: {"clamp": getattr(enc, "clamp", None), "B": {}, "C": {}} for r in names}
    pooled, grids = {r: [] for r in names}, {r: {} for r in names}
    for j, texts in enumerate(d.five):
        for r, layers in enc(texts).items():
            pooled[r].append([x[d.pool].clone() for x in layers])
            meta[r]["B"][f"c{j + 1}"], own, g = study_c(layers, members, perms, perms[:20] if j == 0 else [])
            for key in members:
                grids[r].setdefault(key, []).append(g[key].byte().cpu())
                if j == 0:
                    arr[r][f"C/{key}/intact"] = own[key]
    for r in names:
        for key, g in grids[r].items():
            m = sum(x.float().mean(1) for x in g)
            b, i = divmod(int(m.argmax()), m.shape[1])
            meta[r]["B"][f"{key}/cell"] = [i, b]
            arr[r][f"B/{key}"] = np.stack([x[b, :, i].numpy() for x in g])
    del grids
    log(f"{reps}: five captions, {time.time() - t0:.0f}s")
    for r, layers in enc(d.uniq).items():
        z, meta[r]["A"] = study_a(d, layers, pooled[r], vis)
        arr[r] |= z
    del pooled
    log(f"{reps}: SugarCrepe++, {time.time() - t0:.0f}s")
    for name, texts in d.masks.items():
        for r, layers in enc(texts).items():
            meta[r]["C"][name], own, _ = study_c(layers, members, perms, perms[:20])
            for key in members:
                arr[r][f"C/{key}/{name}"] = own[key]
    for r in names:
        f = r.replace("/", "__")
        np.savez_compressed(a.out / f"{f}.npz", **{k: v.astype(np.float16) if v.dtype == np.float32 and "/pair/" not in k else v for k, v in arr[r].items()})
        (a.out / f"{f}.json").write_text(json.dumps({"rep": r, "n": n, "pool": len(d.pool), "gpu": torch.cuda.get_device_name() if DEV == "cuda" else "cpu", **meta[r]}))
    log(f"{reps}: done, {time.time() - t0:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reps", type=lambda s: s.split(","), required=True)
    for x in ("texts", "e1", "exp029", "vectors", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=5000)
    p.add_argument("--paraphrases", type=Path, default=None)
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    d = Data(a.texts, a.limit)
    n = len(d.five[0])
    vis = vision(a.e1, n, d.files)
    members = {}
    for key, layers in vis.items() if not a.paraphrases else ():
        idx = lists(layers, max(KS))
        members[key] = {k: member(idx, k) for k in (KS if key == "dinov2g" else (K,))}
    gen = torch.Generator().manual_seed(0)
    perms = [torch.randperm(n, generator=gen).to(DEV) for _ in range(a.perms)]
    log(f"{n} images, {len(d.pool)} in SugarCrepe++, {len(d.items)} items, {len(d.uniq)} captions there")
    for r in a.reps:
        done = [a.out / f"{x.replace('/', '__')}.json" for x in (LEX if r == "lexical" else [r])]
        if all(f.exists() for f in done):
            log(f"{r}: already there")
            continue
        run_paraphrases(r, a, d, vis) if a.paraphrases else run(r, a, d, vis, members, perms)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        h = Path("/root/hf-scratch/hub") / f"models--{r.replace('/', '--')}"  # container disk only, never the volume
        for q in (h, h.parent.parent / h.name):
            if q.exists() and not q.is_symlink():
                shutil.rmtree(q, ignore_errors=True)


if __name__ == "__main__":
    main()
