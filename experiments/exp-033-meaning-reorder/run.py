"""exp-033: SugarCrepe++ (COCO val2017) through the representation ladder.

Stages:
- `items`  (CPU): one item per image per comparison set (the lowest id), conditions P1, P2, N, S
           (S = P1 word-shuffled, seed 0). Writes `<out>/items.json`.
- `vit`    (GPU): fetch the COCO val2017 images of all sets, CLS of every block of DINOv2-g and
           CLIP-H (exp-016's `vit_cls`), 7 evenly spaced layers kept (as WIT's `d2l`).
- `score`  (GPU): per set, rung and condition, every (text layer, ViT layer) cell scored with
           exp-026's scorer (mutual kNN k = 10, 100; linear CKA; exact nulls). Then one cell per
           (rung, ViT, measure) is chosen on the mean over the four conditions, so no condition
           gets its own selection, and a paired bootstrap over images (resampling with
           replacement; copies of an image are never each other's neighbours) gives the SE of
           P1 - X and P2 - N; CIs are estimate +/- 1.96 SE. Also each condition's text geometry: share of 10-NN captions kept vs P1.

Rungs: `tfidf` (words, English stopwords removed: exp-029's F__word_nostop), `ngram` (TF-IDF 1-2
grams, stopwords removed first, sublinear, min_df 2: exp-032 N2__stop__sub__df2), `glove`
(TF-IDF-weighted GloVe 6B 300d, exp-029), the LLMs (every hidden state, mean over all tokens,
BOS included; PRH clamp over all layers). TF-IDF/GloVe are fitted per condition on that
condition's captions, so a swap negative with P1's words gets P1's vector exactly.

    python experiments/exp-033-meaning-reorder/run.py --stages items --out <dir> --data <sugarcrepe_pp dir>
    python experiments/exp-033-meaning-reorder/run.py --stages vit,score --out <dir> --data <dir> --images <dir>
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SETS = {
    "swap": ["swap_att", "swap_obj"],
    "replace_rel": ["replace_rel"],
    "replace_att": ["replace_att"],
    "replace_obj": ["replace_obj"],
}
CONDS = ("P1", "P2", "N", "S")
FIELDS = {"P1": "caption", "P2": "caption2", "N": "negative_caption"}
VITS = {
    "dino": "vit_giant_patch14_dinov2.lvd142m",
    "clip": "vit_huge_patch14_clip_224.laion2b",
}
LMS = ["openlm-research/open_llama_7b", "bigscience/bloomz-7b1"]
KS = (10, 100)
MEASURES = ("k10", "k100", "cka")
COCO_URL = "http://images.cocodataset.org/val2017/"
N_VIT_LAYERS = 7


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- items


def load_subset(data: Path, name: str) -> list[dict]:
    d = json.loads((data / f"{name}.json").read_text(encoding="utf-8"))
    rows = list(d.values()) if isinstance(d, dict) else list(d)
    return sorted(rows, key=lambda x: int(x["id"]))


def select_items(data: Path, subsets: list[str]) -> list[dict]:
    """One item per image: the lowest id, subsets in the given order."""
    seen, out = set(), []
    for s in subsets:
        for x in load_subset(data, s):
            if x["filename"] in seen:
                continue
            seen.add(x["filename"])
            out.append({"subset": s, "id": int(x["id"]), "filename": x["filename"],
                        **{c: x[f] for c, f in FIELDS.items()}})  # fmt: skip
    return out


def stage_items(args) -> None:
    from geoprh.word_shuffle import shuffle_texts

    from collections import Counter

    from sklearn.feature_extraction.text import TfidfVectorizer

    an = TfidfVectorizer(lowercase=True, stop_words="english").build_analyzer()
    sets = {}
    for name, subs in SETS.items():
        it = select_items(args.data, subs)
        shuf = shuffle_texts([x["P1"] for x in it], 0, [x["id"] for x in it])
        for x, s in zip(it, shuf, strict=True):
            x["S"] = s
            x["same_bag"] = Counter(an(x["P1"])) == Counter(an(x["N"]))
        sets[name] = it
        log(f"set {name}: {len(it)} images")
    # Primary swap set: negatives with exactly P1's content words. Swapping number words forces
    # inflection changes ("two plates and a glass" -> "a plate and two glasses"), so 27% of swap
    # negatives differ lexically; on swap_exact the lexical rungs are blind to N by construction.
    sets = {"swap_exact": [x for x in sets["swap"] if x["same_bag"]], **sets}
    log(f"set swap_exact: {len(sets['swap_exact'])} images")
    (args.out / "items.json").write_text(json.dumps(sets, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- vit


def evenly(n_layers: int, k: int = N_VIT_LAYERS) -> list[int]:
    return sorted(set(np.rint(np.linspace(0, n_layers - 1, k)).astype(int).tolist()))


def fetch(images: Path, names: list[str]) -> None:
    import urllib.request

    images.mkdir(parents=True, exist_ok=True)

    def one(n):
        p = images / n
        if not p.exists() or p.stat().st_size == 0:
            urllib.request.urlretrieve(COCO_URL + n, p)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, names))


def stage_vit(args) -> None:
    from PIL import Image

    X16 = _module("exp016_extract", ROOT / "exp-016-positive-controls" / "extract.py")
    sets = json.loads((args.out / "items.json").read_text(encoding="utf-8"))
    names = sorted({x["filename"] for it in sets.values() for x in it})
    t0 = time.time()
    fetch(args.images, names)
    log(f"images: {len(names)} in {args.images} ({time.time() - t0:.0f}s)")
    images = X16.LazyImages(len(names), lambda i: Image.open(args.images / names[i]))
    for short, name in VITS.items():
        path = args.out / "vit" / f"{short}.pt"
        if path.exists():
            continue
        feats = X16.vit_cls(name, images, args.vit_batch, "cuda")  # [n, L, d]
        idx = evenly(feats.shape[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"layers": feats[:, idx].half(), "layer_idx": idx, "files": names,
                    "meta": {"model": name, "source": "COCO val2017", "pool": "cls"}}, path)  # fmt: skip
        log(f"vit {short}: {tuple(feats.shape)} -> layers {idx}")
        del feats
        gc.collect()
        torch.cuda.empty_cache()


def load_lm(X20, RB, repo: str, dev: str):
    """exp-020's loader; Gemma-2 switched to eager attention (SDPA drops its soft-capping)."""
    model, dec, head, tok = X20.load(repo, None, "causal", dev, RB.cache_dir_for(repo))
    if model.config.model_type == "gemma2":
        model.set_attn_implementation("eager")
    return model, dec, head, tok


# ---------------------------------------------------------------- representations


LEX = {
    "tfidf": {"lowercase": True, "stop_words": "english"},
    "ngram": {"lowercase": True, "stop_words": "english", "ngram_range": (1, 2), "sublinear_tf": True},
}
NGRAM_MIN_DF = 2


def lexical_by_condition(texts: dict[str, list[str]], rung: str, glove=None) -> dict[str, torch.Tensor]:
    """{cond: [n, d]} l2 rows. One vocabulary for all conditions (columns line up); idf from each
    condition's own captions. GloVe: TF-IDF-weighted word vectors (exp-029)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    if rung == "glove":
        R29 = _module("exp029_run", ROOT / "exp-029-ood-word-vectors" / "run.py")
        gv, ge = glove
        return {c: F.normalize(R29.caption_vectors(t, gv[1:], ge[1:]), dim=-1) for c, t in texts.items()}
    kw = LEX[rung]
    # the vocabulary of each condition on its own (n-grams: in >= 2 of its captions, as exp-032),
    # then their union, so columns line up across conditions
    min_df = NGRAM_MIN_DF if rung == "ngram" else 1
    terms = sorted({w for t in texts.values() for w in TfidfVectorizer(**kw, min_df=min_df).fit(t).vocabulary_})
    vocab = {w: i for i, w in enumerate(terms)}
    out = {}
    for c, t in texts.items():
        x = normalize(TfidfVectorizer(**kw, vocabulary=vocab, dtype=np.float32).fit_transform(t))
        out[c] = torch.from_numpy(np.asarray(x.todense(), dtype=np.float32))
    return out


def same_bag_share(a: list[str], b: list[str]) -> float:
    """Share of caption pairs with the same multiset of content words (English stopwords out)."""
    from collections import Counter

    from sklearn.feature_extraction.text import TfidfVectorizer

    an = TfidfVectorizer(lowercase=True, stop_words="english").build_analyzer()
    return float(np.mean([Counter(an(x)) == Counter(an(y)) for x, y in zip(a, b, strict=True)]))


# ---------------------------------------------------------------- bootstrap


def _knn(x: torch.Tensor, r: torch.Tensor, k: int) -> torch.Tensor:
    s = x[r] @ x[r].T
    same = r[:, None] == r[None, :]
    s = s.masked_fill(same, float("-inf"))
    return s.topk(k, dim=1).indices


def mutual_knn(x: torch.Tensor, y: torch.Tensor, r: torch.Tensor, k: int) -> float:
    """Mean share of shared k-NN (by position in the resample), minus the null k / (n - 1)."""
    a, b = _knn(x, r, k), _knn(y, r, k)
    hit = (a[:, :, None] == b[:, None, :]).any(-1).float().sum(1) / k
    return float(hit.mean()) - k / (len(r) - 1)


def cka(x: torch.Tensor, y: torch.Tensor, r: torch.Tensor, lex) -> float:
    """Linear CKA of the resample minus its exact null (exp-022)."""
    a = lex.centred_unit_gram(x[r] @ x[r].T)
    b = lex.centred_unit_gram(y[r] @ y[r].T)
    n = len(r)
    return float((a * b).sum()) - float(a.trace()) * float(b.trace()) / (n - 1)


def measure(m: str, x, y, r, lex) -> float:
    return cka(x, y, r, lex) if m == "cka" else mutual_knn(x, y, r, int(m[1:]))


def geometry_kept(x: torch.Tensor, x1: torch.Tensor, k: int = 10) -> float:
    """Share of each caption's k-NN captions kept relative to P1's features."""
    r = torch.arange(len(x), device=x.device)
    a, b = _knn(x, r, k), _knn(x1, r, k)
    return float(((a[:, :, None] == b[:, None, :]).any(-1).float().sum(1) / k).mean())


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired difference a - b: estimate on all images, bootstrap SE, normal 95% CI.

    Resampling with replacement duplicates images, which biases Gram-based scores (CKA) in the
    resamples, so percentile intervals can miss the estimate; the SE is less affected."""
    est = float(a[0] - b[0])
    se = float(np.std(a[1:] - b[1:], ddof=1))
    return {"est": est, "se": se, "ci": [est - 1.96 * se, est + 1.96 * se]}


# ---------------------------------------------------------------- score


def grid(row: dict, m: str) -> np.ndarray:
    if m == "cka":
        return np.array(row["cka"]) - np.array(row["cka_mu0"])
    return np.array(row["knn"][m[1:]]) - row["knn_mu0"][m[1:]]


def stage_score(args) -> None:
    from geoprh import knn_sweep as ksw
    from geoprh import lexical as lex

    R26 = _module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
    P2 = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    RB = _module("exp032_run_b", ROOT / "exp-032-ngram-graded-order" / "run_b.py")
    M16 = P2.P1.M16
    X20 = P2.X20
    dev = "cuda"
    sets = json.loads((args.out / "items.json").read_text(encoding="utf-8"))
    vit = {}
    for short in VITS:
        obj = torch.load(args.out / "vit" / f"{short}.pt", weights_only=False)
        layers, names = M16.prepared_layers(args.out / "vit" / f"{short}.pt")
        vit[short] = (layers, names, {f: i for i, f in enumerate(obj["files"])})
    R29 = _module("exp029_run", ROOT / "exp-029-ood-word-vectors" / "run.py")
    glove = R29.load_glove() if "glove" in args.rungs else None
    rows_path, boot_path = args.out / "rows.jsonl", args.out / "bootstrap.jsonl"
    done = set()
    if boot_path.exists():
        for line in boot_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["set"], r["rung"]))

    def write(path, recs):
        with path.open("a") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    def run_rung(set_name, items, rung, feats_by_cond, scorer, targets, vit_layers):
        """feats_by_cond: {cond: [L, n, d] list of l2-normalised layers}."""
        rows = {}
        for c, layers in feats_by_cond.items():
            res = scorer.score(iter(layers))
            for r in R26.rows_from(res, scorer, {"set": set_name, "rung": rung, "condition": c,
                                                   "n_text_layers": len(layers)}):  # fmt: skip
                rows[(c, r["target"])] = r
        write(rows_path, rows.values())
        n = len(items)
        g = torch.Generator().manual_seed(0)
        resamples = [torch.arange(n)] + [torch.randint(0, n, (n,), generator=g) for _ in range(args.boot)]
        out = []
        for t in targets:
            for m in MEASURES:
                mean_grid = np.mean([grid(rows[(c, t.short)], m) for c in CONDS], 0)
                li, vi = np.unravel_index(np.nanargmax(mean_grid), mean_grid.shape)
                y = vit_layers[t.short][vi].to(dev)
                xs = {c: feats_by_cond[c][li].to(dev) for c in CONDS}
                vals = {c: [] for c in CONDS}
                for r in resamples:
                    r = r.to(dev)
                    for c in CONDS:
                        vals[c].append(measure(m, xs[c], y, r, lex))
                vals = {c: np.array(v) for c, v in vals.items()}
                # the identity resample should reproduce the scorer's cell; sparse TF-IDF ties
                # (many captions at similarity 0) can be broken differently, so log, not assert
                scorer_val = {c: float(grid(rows[(c, t.short)], m)[li, vi]) for c in CONDS}
                gap = max(abs(vals[c][0] - scorer_val[c]) for c in CONDS)
                if gap > 2e-3:
                    log(f"note {set_name} {rung} {t.short} {m}: bootstrap vs scorer differ by {gap:.4f}")
                rec = {"set": set_name, "rung": rung, "target": t.short, "measure": m, "n": n,
                       "text_layer": int(li), "vit_layer": t.names[vi], "boot": args.boot,
                       "value": {c: float(vals[c][0]) for c in CONDS}, "scorer_value": scorer_val,
                       "geometry_kept_vs_P1": {c: geometry_kept(xs[c], xs["P1"]) for c in CONDS}}  # fmt: skip
                for a_, b_ in (("P1", "P2"), ("P1", "N"), ("P1", "S"), ("P2", "N")):
                    rec[f"{a_}-{b_}"] = contrast(vals[a_], vals[b_])
                out.append(rec)
                log(f"{set_name} {rung} {t.short} {m}: " + " ".join(f"{c} {vals[c][0]:.3f}" for c in CONDS)
                    + f" | P1-N {rec['P1-N']['est']:.3f} {np.round(rec['P1-N']['ci'], 3).tolist()}")  # fmt: skip
        write(boot_path, out)

    checks = {}
    for set_name, items in sets.items():
        n = len(items)
        log(f"=== set {set_name}, n = {n}")
        vit_layers = {}
        targets = []
        for short, (layers, names, pos) in vit.items():
            idx = torch.as_tensor([pos[x["filename"]] for x in items])
            vit_layers[short] = [x[idx] for x in layers]
            targets.append(R26.Target(short, vit_layers[short], names, max(KS), dev, ksw, lex))
        scorer = R26.Scorer(targets, list(KS), dev, ksw, lex)
        texts = {c: [x[c] for x in items] for c in CONDS}
        for rung in args.rungs:
            if (set_name, rung) in done:
                continue
            lexf = lexical_by_condition(texts, rung, glove)
            feats = {c: [lexf[c]] for c in CONDS}
            if rung in ("tfidf", "glove"):
                cos = float((lexf["N"] * lexf["P1"]).sum(1).mean())
                checks[f"{set_name}/{rung}/N_vs_P1_mean_cosine"] = cos
                log(f"check {set_name} {rung}: mean cosine(N, P1) = {cos:.4f}")
            run_rung(set_name, items, rung, feats, scorer, targets, vit_layers)
        share = same_bag_share(texts["P1"], texts["N"])
        checks[f"{set_name}/N_same_content_bag_share"] = share
        log(f"check {set_name}: N has P1's content words in {share:.3f} of items")
        del scorer, targets
        gc.collect()
        torch.cuda.empty_cache()
    (args.out / "checks.json").write_text(json.dumps(checks, indent=1))

    for repo in args.repos:
        todo = [s for s in sets if (s, repo) not in done]
        if not todo:
            continue
        model, dec, _, tok = load_lm(X20, RB, repo, dev)
        for set_name in todo:
            items = sets[set_name]
            vit_layers, targets = {}, []
            for short, (layers, names, pos) in vit.items():
                idx = torch.as_tensor([pos[x["filename"]] for x in items])
                vit_layers[short] = [x[idx] for x in layers]
                targets.append(R26.Target(short, vit_layers[short], names, max(KS), dev, ksw, lex))
            scorer = R26.Scorer(targets, list(KS), dev, ksw, lex)
            feats = {}
            for c in CONDS:
                ids = P2.tokenise(tok, [x[c] for x in items], True)
                f = X20.mean_pooled_ids(dec, tok, ids, args.tokens)  # [n, L, d]
                v = R26.clamp_value(f, dev)
                feats[c] = [F.normalize(f[:, i].clamp(-v, v), dim=-1) for i in range(f.shape[1])]
                del f
            run_rung(set_name, items, repo, feats, scorer, targets, vit_layers)
            del feats, scorer, targets
            gc.collect()
            torch.cuda.empty_cache()
        del model, dec
        gc.collect()
        torch.cuda.empty_cache()


def stage_feats(args) -> None:
    """LLM features at the text layers chosen in `score` (k10 and CKA, both ViTs), every set and
    condition, PRH clamp over all layers as in `score`; fp16 to `--feats` (container disk)."""
    P2 = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    R26 = _module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
    RB = _module("exp032_run_b", ROOT / "exp-032-ngram-graded-order" / "run_b.py")
    X20 = P2.X20
    sets = json.loads((args.out / "items.json").read_text(encoding="utf-8"))
    boot = [json.loads(x) for x in (args.out / "bootstrap.jsonl").read_text().splitlines()]
    args.feats.mkdir(parents=True, exist_ok=True)
    for repo in args.repos:
        key = repo.replace("/", "__")
        model, dec, _, tok = load_lm(X20, RB, repo, "cuda")
        for set_name, items in sets.items():
            path = args.feats / f"{key}__{set_name}.pt"
            if path.exists():
                continue
            layers = sorted({r["text_layer"] for r in boot if r["rung"] == repo and r["set"] == set_name
                             and r["measure"] in ("k10", "cka")})  # fmt: skip
            out = {"layers": layers, "ids": [x["id"] for x in items], "files": [x["filename"] for x in items]}
            for c in CONDS:
                ids = P2.tokenise(tok, [x[c] for x in items], True)
                f = X20.mean_pooled_ids(dec, tok, ids, args.tokens)
                v = R26.clamp_value(f, "cuda")
                out[c] = {li: F.normalize(f[:, li].clamp(-v, v), dim=-1).half() for li in layers}
                del f
            torch.save(out, path)
            log(f"feats {key} {set_name}: layers {layers}")
        del model, dec
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="SugarCrepe++ json folder")
    p.add_argument("--images", type=Path, default=Path("/root/coco_val2017"))
    p.add_argument("--stages", default="items,vit,score")
    p.add_argument("--repos", type=lambda s: [x for x in s.split(",") if x], default=LMS)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--rungs", type=lambda s: s.split(","), default=["tfidf", "ngram", "glove"])
    p.add_argument("--tokens", type=int, default=3000)
    p.add_argument("--feats", type=Path, default=Path("/root/exp033_feats"))
    p.add_argument("--vit-batch", type=int, default=8)  # ViT-g keeps 40 block outputs; 32 OOMs on 32 GB
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in args.stages.split(","):
        log(f"=== stage {stage}")
        {"items": stage_items, "vit": stage_vit, "score": stage_score, "feats": stage_feats}[stage](args)
        log(f"=== stage {stage} done")


if __name__ == "__main__":
    main()
