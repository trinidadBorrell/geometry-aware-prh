"""exp-046: one score for every pair of representations: the calibrated alignment, i.e. the maximum mutual 10-NN over
all layer pairs minus the mean of the same maximum under 200 random pairings (Groger et al., Algorithm 2).

Same captions, models, features and tie rule as exp-036. Stages:
- `lexical`: word counts, TF-IDF and five sets of word vectors (unweighted, WikiText-weighted): per-image overlaps
  against the vision models (exp-043's scorer), the k/N sweep (exp-044's grid) and word-disjoint scores (exp-040's).
- `llm`: per LLM, one model load: neighbour lists of the four caption sets (19 LLMs), scored against the five vision
  models; for the ten main LLMs also COCO captions 2-5; for two LLMs the noun masks of exp-043.
- `pairs`: within a modality (LLM-LLM, vision-vision, lexical-LLM, lexical-lexical) on every caption set, and one
  representation reading two people's captions of the same COCO images.

    uv run python experiments/exp-046-unimodal/run.py lexical,llm,pairs --e1 <dir> --prep <exp-043 prep> --five <json> \\
        --exp029 <dir> --vectors <dir> --out <dir> --lists <dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-036-regime-ladder"))
import run as R36  # noqa: E402
import run_fixed as RF  # noqa: E402
import scorer as SC  # noqa: E402

K = 10
SETS = [("coco", "c1"), ("wit", "orig"), ("docci", "dfull"), ("wit", "gfull")]
EXTRA = ["bigscience/bloomz-560m", "bigscience/bloomz-1b1", "bigscience/bloomz-3b", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-3B",
         "unsloth/Llama-3.2-1B", "huggyllama/llama-7b", "openlm-research/open_llama_13b", "huggyllama/llama-13b"]  # fmt: skip
MASKED = ["bigscience/bloomz-7b1", "openlm-research/open_llama_7b"]
MASKS = ["nouns", "ctrl_nouns", "nonouns", "ctrl_nonouns", "nofunc", "ctrl_nofunc"]
VECTORS = ["glove", "glove24", "fasttext", "wiki300", "web300"]
LEX = ["counts", "tfidf_wt", *[f"{v}_{w}" for w in ("mean", "wt") for v in VECTORS]]


# ---------------------------------------------------------------- the score


def lists(layers, k: int = 100) -> torch.Tensor:
    """Neighbour lists [layer, n, k], int16 on the CPU."""
    return torch.stack([SC.knn_indices(R36._dense_unit(x).cuda(), k, SC.TIE_SEED).short().cpu() for x in layers])


def perms_for(n: int, count: int) -> list:
    gen = torch.Generator().manual_seed(0)
    return [torch.randperm(n, generator=gen).cuda() for _ in range(count)]


@torch.no_grad()
def member(idx: torch.Tensor) -> torch.Tensor:
    """[layer, n, n] bool: is column j among row i's K nearest neighbours?"""
    L, n, _ = idx.shape
    m = torch.zeros(L, n, n, dtype=torch.bool, device="cuda")
    return m.scatter_(2, idx[:, :, :K].cuda().long(), True)


@torch.no_grad()
def calibrated(a: torch.Tensor, mb: torch.Tensor, perms: list, items: bool = False) -> dict:
    """a: lists [La, n, >=K]; mb: member(b) [Lb, n, n]. Under a permutation p, item i of a is paired with item p[i] of b."""
    La, n, _ = a.shape
    x = a[:, :, :K].cuda().long()

    def overlap(p=None):
        y = x
        if p is not None:
            inv = torch.empty_like(p)
            inv[p] = torch.arange(n, device=p.device)
            y = p[x[:, inv]]
        flat = y.permute(1, 0, 2).reshape(n, La * K)
        return torch.stack([m.gather(1, flat).view(n, La, K).sum(-1) for m in mb])  # [Lb, n, La]

    obs = overlap()
    g = obs.double().mean(1) / K
    b, i = divmod(int(g.argmax()), La)
    null = torch.stack([overlap(p).sum(1).max() for p in perms]).double() / (n * K)
    out = {"raw": float(g.max()), "null": float(null.mean()), "null_sd": float(null.std()), "cell": [i, b], "shape": [La, len(mb)], "n": n}
    if items:
        out["items"] = (obs[b, :, i].float() / K).half().cpu().numpy()
    return out


def append(path: Path, rows: list[dict]) -> None:
    with path.open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


def seen(path: Path, *keys) -> set:
    return {tuple(r[k] for k in keys) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- inputs


class Data:
    def __init__(self, a):
        self.a = a
        self.texts = {(ds, c): R36.captions(argparse.Namespace(data=a.e1 / "data"), ds, "eval")[c].tolist()[: a.limit] for ds, c in SETS}
        self.five = [x[: a.limit] for x in json.loads(a.five.read_text(encoding="utf-8"))]  # five lists of captions
        assert self.five[0] == [" ".join(t.split()) for t in self.texts["coco", "c1"]]
        self._vis, self._lex = {}, None

    def vision(self, ds: str) -> dict:
        """vision model -> neighbour lists [7, n, 100]"""
        if ds not in self._vis:
            M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
            index = json.loads((self.a.e1 / "data/vision_index.json").read_text())
            self._vis[ds] = {}
            for key in R36.PREP.VISION:
                layers, _ = M16.prepared_layers(Path(index[f"{key}/{ds}_eval"]))
                self._vis[ds][key] = lists([x[: self.a.limit] for x in layers[:7]])
            R36.log(f"{ds}: vision lists")
        return self._vis[ds]

    def lexical(self, texts: list[str]) -> dict:
        """LEX -> features"""
        import scipy.sparse as sp
        from sklearn.feature_extraction.text import CountVectorizer

        R43 = R36._module("exp043_run", ROOT / "exp-043-lexical-ladder" / "run.py")
        if self._lex is None:
            z = json.loads((self.a.prep / "wikitext103_df.json").read_text())["df"]
            vocab = list(z)
            more = [t for c in self.five for t in c] + (json.loads(w.read_text(encoding="utf-8")) if (w := getattr(self.a, "wit1024", None)) else [])
            extra = set(RF.vocabulary(more)) - set(vocab)
            R36.log(f"{len(extra)} words outside exp-043's vocabulary")
            idf = RF.wikitext_idf(vocab + sorted(extra), self.a.out / "wikitext103_df.json")
            tables = dict(RF.load_vectors(self.a.exp029))  # glove, wiki300, web300: (word -> row, matrix)
            for k, f in R43.VECTORS.items():
                tables[k] = R43.read_vectors(self.a.vectors / f, set(idf))
            self._lex = idf, tables
        idf, tables = self._lex
        base = RF.rung_features(texts, idf, {})
        out = {"counts": base["counts"], "tfidf_wt": base["tfidf_wt"]}
        cv = CountVectorizer(lowercase=True, dtype=np.float32)
        x = cv.fit_transform(texts)
        words = cv.get_feature_names_out()
        w = sp.diags(np.array([idf[t] for t in words], dtype=np.float32))
        for v in VECTORS:
            t = tables[v]
            if isinstance(t, tuple):
                row, mat = t
                m = np.zeros((len(words), mat.shape[1]), dtype=np.float32)
                hit = np.array([row.get(str(q), -1) for q in words])
                m[hit >= 0] = mat[hit[hit >= 0]]
                t = m
            out[f"{v}_mean"], out[f"{v}_wt"] = R43.pooled(x, w, words, t)
        return out


def e1_scores(a) -> dict:
    """E1's calibrated mutual 10-NN, to check against."""
    out = {}
    for f in [*a.e1.glob("rows-s*.jsonl"), a.e1 / "rows-fixed.jsonl"]:
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("role", "eval") == "eval" and r.get("knn10_nullmax"):
                out[r["dataset"], r["set"], r["target"], r["rung"]] = float(np.max(r["knn"]["10"]) - np.mean(r["knn10_nullmax"]))
    return out


# ---------------------------------------------------------------- stages


def against_vision(a, d: Data, ds: str, reps: dict, perms: list, base: dict, stored: dict, targets=None, items: bool = False):
    """reps: name -> lists. Returns rows, and per-image overlaps {name__vision model}."""
    rows, it = [], {}
    for key, v in d.vision(ds).items():
        if targets and key not in targets:
            continue
        mv = member(v)
        for name, idx in reps.items():
            r = calibrated(idx, mv, perms, items)
            if items:
                it[f"{name}__{key}"] = r.pop("items")
            s = stored.get((ds, base.get("set"), key, name)) if "variant" not in base else None
            if s is not None and not a.limit:
                r["e1"] = s
                assert abs(r["raw"] - r["null"] - s) < 0.004, (ds, base, name, key, r, s)
            rows.append({"dataset": ds, **base, "target": key, "rep": name, **r})
        del mv
        free()
    return rows, it


def stage_lexical(a, d: Data) -> None:
    stored = e1_scores(a)
    R44 = R36._module("exp044_run", ROOT / "exp-044-neighbourhood-size" / "run.py")
    R40 = R36._module("exp040", ROOT / "exp-040-beyond-words" / "beyond_words.py")
    path, sweep, dis = a.out / "lexical.jsonl", a.out / "kn.jsonl", a.out / "disjoint.jsonl"
    have, have_kn, have_dis = seen(path, "dataset", "set"), seen(sweep, "dataset", "set"), seen(dis, "dataset")
    for ds, c in SETS:
        tx, t0 = d.texts[ds, c], time.time()
        f = d.lexical(tx)
        reps = {r: lists([f[r]]) for r in LEX}
        torch.save(reps, a.lists / f"lexical__{ds}_{c}.pt")
        perms = perms_for(len(tx), a.perms)
        if (ds, c) not in have:
            rows, it = against_vision(a, d, ds, reps, perms, {"set": c}, stored, items=True)
            np.savez_compressed(a.out / f"lexical_items_{ds}_{c}.npz", **it)
            append(path, rows)
            R36.log(f"{ds}/{c}: lexical against vision, {time.time() - t0:.0f}s")
        if (ds, c) not in have_kn:  # k/N sweep, DINOv2, as exp-044
            ks = [k for k in R44.sizes(len(tx)) if k < len(tx)]
            vis = {"dinov2g": list(lists_of(a, d, ds, "dinov2g", max(ks)))}
            rows = []
            for r in LEX:
                big = [SC.knn_indices(R36._dense_unit(f[r]).cuda(), max(ks), SC.TIE_SEED).short().cpu()]
                rows += R44.rows_for({"dataset": ds, "set": c, "rep": r}, big, vis, ks, 20)
            append(sweep, rows)
            R36.log(f"{ds}/{c}: k/N sweep, {time.time() - t0:.0f}s")
        if (ds, c) in (("coco", "c1"), ("wit", "orig")) and (ds,) not in have_dis:
            disjoint(a, R40, dis, ds, tx, f)
            R36.log(f"{ds}/{c}: word-disjoint, {time.time() - t0:.0f}s")
        del f, reps
        free()
    f5 = a.lists / "lexical__coco_five.pt"
    if not f5.exists():
        torch.save([{r: lists([x]) for r, x in d.lexical(t).items()} for t in d.five], f5)


def lists_of(a, d: Data, ds: str, key: str, k: int) -> torch.Tensor:
    M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
    index = json.loads((a.e1 / "data/vision_index.json").read_text())
    layers, _ = M16.prepared_layers(Path(index[f"{key}/{ds}_eval"]))
    return lists([x[: a.limit] for x in layers[:7]], k)


def disjoint(a, R40, path: Path, ds: str, texts: list[str], feats: dict) -> None:
    m, _ = R40.disjoint_mask(texts)
    if m.sum(1).min() <= max(R40.KS):
        R36.log(f"{ds}: too few candidates, word-disjoint scores skipped (only in a smoke test)")
        assert a.limit
        return
    allowed = torch.from_numpy(m).cuda()
    reps = {r: R40.topk_within(R36._dense_unit(feats[r]).cuda(), allowed, max(R40.KS))[None] for r in LEX}
    M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
    index = json.loads((a.e1 / "data/vision_index.json").read_text())
    rows, items = [], {}
    for key in R36.PREP.VISION:
        layers, _ = M16.prepared_layers(Path(index[f"{key}/{ds}_eval"]))
        vis = [torch.nn.functional.normalize(v[: a.limit].float().cuda(), dim=-1) for v in layers[:7]]
        for name, e in R40.restricted_scores(reps, vis, allowed, 100).items():
            for k, v in e.items():
                items[f"{key}__{k}__{name}"] = v.pop("items")
                rows.append({"dataset": ds, "target": key, "rep": name, "k": k, **v})
        del vis
        free()
    np.savez_compressed(a.out / f"disjoint_items_{ds}.npz", **items)
    append(path, rows)


def stage_llm(a, d: Data) -> None:
    stored, path = e1_scores(a), a.out / "llm.jsonl"
    R43 = R36._module("exp043_run", ROOT / "exp-043-lexical-ladder" / "run.py")
    masks = {k: v[: a.limit] for k, v in R43.load_texts(a.prep).items() if k.split("/")[0] == "wit" and k.split("/")[2] in MASKS}
    core = [x for x in R36.CORE_LLMS if x in a.llms]
    for repo in [*core, *[x for x in EXTRA if x in a.llms]]:
        have = seen(path, "rep", "dataset", "set", "variant")
        jobs = [(ds, c, "intact", d.texts[ds, c], None) for ds, c in SETS]
        if repo in core:
            jobs += [("coco", f"c{j}", "intact", d.five[j - 1], ("dinov2g", "cliph")) for j in range(2, 6)]
        if repo in MASKED:
            jobs += [("wit", k.split("/")[1], k.split("/")[2], t, ("dinov2g", "cliph")) for k, t in masks.items() if sum(not x.strip() for x in t) < len(t) / 20]
        name = repo.replace("/", "__")
        file = lambda ds, c, v, name=name: a.lists / f"{name}__{ds}_{c}_{v}.pt"  # noqa: E731
        todo = [j for j in jobs if (repo, *j[:3]) not in have or (j[2] == "intact" and not file(*j[:3]).exists())]
        if not todo:
            continue
        model, tok = R36.load_llm(repo)
        for ds, c, variant, texts, targets in todo:
            t0 = time.time()
            idx = lists(R36.llm_layers(model, tok, [x if x.strip() else "." for x in texts], a.tokens))
            t1 = time.time()
            if variant == "intact":
                torch.save(idx, file(ds, c, variant))
            if (repo, ds, c, variant) not in have:
                st = {(ds, c, k, repo): stored[ds, c, k, f"{repo}/intact"] for k in R36.PREP.VISION if (ds, c, k, f"{repo}/intact") in stored} if variant == "intact" else {}
                rows, it = against_vision(a, d, ds, {repo: idx}, perms_for(len(texts), a.perms), {"set": c}, st, targets, items=c.startswith("c") and ds == "coco")
                if it:
                    (a.out / "items").mkdir(exist_ok=True)
                    np.savez_compressed(a.out / "items" / f"{name}__{ds}_{c}.npz", **it)
                append(path, [{**r, "variant": variant} for r in rows])
            R36.log(f"{repo} {ds}/{c}/{variant}: lists {t1 - t0:.0f}s, scores {time.time() - t1:.0f}s")
            del idx
            free()
        del model, tok
        free()
        for h in (Path("/root/hf-scratch/hub"), Path("/root/hf-scratch")):  # container disk only; links to the volume are kept
            p = h / f"models--{repo.replace('/', '--')}"
            if p.exists() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)


def stage_pairs(a, d: Data) -> None:
    path = a.out / "pairs.jsonl"
    core = [x for x in R36.CORE_LLMS if x in a.llms]
    load = lambda repo, ds, c: torch.load(a.lists / f"{repo.replace('/', '__')}__{ds}_{c}_intact.pt")  # noqa: E731
    for ds, c in SETS:
        have, t0 = seen(path, "dataset", "set", "a", "b", "captions"), time.time()
        reps = {f"vision/{k}": v for k, v in d.vision(ds).items()}
        reps |= {f"lexical/{k}": v for k, v in torch.load(a.lists / f"lexical__{ds}_{c}.pt").items()}
        reps |= {f"llm/{x}": load(x, ds, c) for x in core}
        perms, names = perms_for(len(d.texts[ds, c]), a.perms), list(reps)
        for j, y in enumerate(names):
            my, rows = None, []
            for x in names[:j]:
                if (x.startswith("vision") and not y.startswith("vision")) or (ds, c, x, y, "same") in have:
                    continue  # vision against text: stages lexical and llm
                my = member(reps[y]) if my is None else my
                rows.append({"dataset": ds, "set": c, "a": x, "b": y, "captions": "same", **calibrated(reps[x], my, perms)})
            append(path, rows)
            del my
            free()
        R36.log(f"{ds}/{c}: pairs within a modality, {time.time() - t0:.0f}s")
    # one representation, two people's captions of the same images
    have, perms = seen(path, "dataset", "set", "a", "b", "captions"), perms_for(len(d.five[0]), a.perms)
    lex = torch.load(a.lists / "lexical__coco_five.pt")
    for x in [*[f"lexical/{r}" for r in LEX], *[f"llm/{r}" for r in core]]:
        kind, r = x.split("/", 1)
        idx = [lex[j][r] if kind == "lexical" else load(r, "coco", f"c{j + 1}") for j in range(5)]
        rows = []
        for j in range(1, 5):
            m = member(idx[j])
            rows += [{"dataset": "coco", "set": "five", "a": x, "b": x, "captions": f"{i + 1}-{j + 1}", **calibrated(idx[i], m, perms)}
                     for i in range(j) if ("coco", "five", x, x, f"{i + 1}-{j + 1}") not in have]  # fmt: skip
            del m
            free()
        append(path, rows)
        R36.log(f"{x}: two captions per image")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages")
    for x in ("e1", "prep", "five", "exp029", "vectors", "out", "lists"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--llms", type=lambda s: s.split(","), default=[*R36.CORE_LLMS, *EXTRA])
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--tokens", type=int, default=5000)
    p.add_argument("--limit", type=int, default=None, help="first images only (smoke test)")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    for x in (a.out, a.lists):
        x.mkdir(parents=True, exist_ok=True)
    d = Data(a)
    for s in a.stages.split(","):
        R36.log(f"=== {s}")
        {"lexical": stage_lexical, "llm": stage_llm, "pairs": stage_pairs}[s](a, d)


if __name__ == "__main__":
    main()
