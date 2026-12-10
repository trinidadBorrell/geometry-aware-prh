"""exp-032 Part B (and exp-033's gate): word-level shuffles through LLMs on WIT-10k.

Caption sets:
- `orig`, `gemini`: WIT-10k original and Gemini captions (exp-016 `d2.parquet`), all 10240 images;
- `gemrel`: one relational sentence per Gemini caption (exp-033 `relational.py`), only the images
  that have one.

Conditions (text level; then tokenized with the model's special tokens, as in exp-026):
- `intact`, `nofunc` (function words removed, exp-026 `masks.py`);
- `wshuf<s>`, `nofunc_wshuf<s>`: whitespace words permuted within the caption, rng keyed by
  (seed, image row) (`geoprh.word_shuffle`, as in exp-031). `gemrel` has `intact` and `wshuf<s>`.

Scoring is exp-026's: mean-pooled features of every hidden state, PRH's clamp over all layers, then
mutual kNN and linear CKA of every LM layer against the 7 stored layers of DINOv2 and CLIP, with exact
nulls. Each condition is scored on all its images (`split` = all) and on two fixed halves (A, B;
seed 0), so the analysis can choose a layer on one half and read it on the other. Unshuffled
conditions also get their TF-IDF floor; a word shuffle leaves the bag of words, so shuffled
conditions share it. Only rows are written, not features.

Check: `intact` of orig and gemini, split all, must reproduce exp-026's stored rows (same LM, same
target) within 0.003, for the two LMs exp-026 ran, or the job stops. `nofunc` is compared and logged
only: it depends on spaCy's tagging, which can differ between spaCy versions. Skipped with --limit.

    python experiments/exp-032-ngram-graded-order/run_b.py --stages prep --out <dir> --exp016 <dir> --scratch <dir>
    python experiments/exp-032-ngram-graded-order/run_b.py --stages score --out <dir> --exp016 <dir> \\
        --exp018 <dir> --exp026 <dir> --scratch <dir>
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LMS = ["openlm-research/open_llama_7b", "bigscience/bloomz-7b1", "Qwen/Qwen2.5-7B"]
CACHES = ["/workspace/.cache/huggingface/hub", "/workspace/hf/hub"]  # read-only model caches
SCRATCH_HF = "/root/hf-scratch"  # downloads of models in neither cache (container disk)
SEEDS = (0, 1)
CAPTIONS = ("orig", "gemrel", "gemini")  # gemini last: the long forward passes


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def parse_only(spec: str | None) -> dict[str, list[str]] | None:
    """'orig:intact,wshuf0;gemini:wshuf0' -> {'orig': ['intact', 'wshuf0'], 'gemini': ['wshuf0']}."""
    if not spec:
        return None
    return {c: conds.split(",") for c, conds in (part.split(":") for part in spec.split(";"))}


# exp-026's other deletions (no word order change), for caption sets named in --extra-for (exp-034)
EXTRA = ["nonouns", "nouns", "ctrl_nofunc", "ctrl_nonouns", "ctrl_nouns"]
EXTRA_FOR: set[str] = set()


def conditions(caption: str) -> list[str]:
    shuf = [f"wshuf{s}" for s in SEEDS]
    if caption == "gemrel":
        return ["intact", *shuf]
    extra = EXTRA if caption in EXTRA_FOR else []
    return ["intact", "nofunc", *extra, *shuf, *[f"nofunc_wshuf{s}" for s in SEEDS]]


def base_and_seed(cond: str) -> tuple[str, int | None]:
    """'nofunc_wshuf1' -> ('nofunc', 1); 'intact' -> ('intact', None)."""
    if "wshuf" in cond:
        head, seed = cond.split("wshuf")
        return (head.rstrip("_") or "intact"), int(seed)
    return cond, None


def halves(n: int) -> dict[str, np.ndarray]:
    perm = np.random.default_rng(0).permutation(n)
    return {"A": np.sort(perm[: n // 2]), "B": np.sort(perm[n // 2 :])}


# ---------------------------------------------------------------- prep (CPU; spaCy forks)


def stage_prep(args) -> None:
    import pandas as pd
    import spacy

    from geoprh.word_shuffle import shuffle_texts

    MK = _module("exp026_masks", ROOT / "exp-026-word-masking" / "masks.py")
    REL = _module("exp033_relational", ROOT / "exp-033-meaning-reorder" / "relational.py")
    sets = dict(x.split(":") for x in args.caption_sets.split(","))  # name -> column
    df = pd.read_parquet(args.data or args.exp016 / "d2.parquet", columns=list(sets.values()))
    df = df.iloc[: args.limit or len(df)]
    raw = {name: df[col].tolist() for name, col in sets.items()}
    texts, rows, stats = {}, {}, {}

    tagger = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    tagger.max_length = max(tagger.max_length, max(len(t) for v in raw.values() for t in v) + 1)
    for c, xs in raw.items():
        t0 = time.time()
        docs = [
            [(t.text_with_ws, t.is_alpha, t.pos_) for t in d]
            for d in tagger.pipe(xs, batch_size=16, n_process=args.processes)
        ]
        built = MK.build(docs, xs)
        texts[c] = {k: built[k] for k in ("intact", "nofunc", *(EXTRA if c in EXTRA_FOR else []))}
        rows[c] = list(range(len(xs)))
        log(f"tagged {c}: {time.time() - t0:.0f}s")

    parser = spacy.load("en_core_web_sm", disable=["ner"])
    parser.max_length = tagger.max_length
    t0 = time.time()
    found = []
    for i, d in enumerate(parser.pipe(raw.get("gemini", []), batch_size=16, n_process=args.processes)):
        r = REL.first_relational(d)
        if r is not None:
            found.append({"row": i, **r})
    if "gemini" in raw:
        log(f"relational sentences: {len(found)} of {len(raw['gemini'])} ({time.time() - t0:.0f}s)")
        texts["gemrel"] = {"intact": [f["sentence"] for f in found]}
        rows["gemrel"] = [f["row"] for f in found]
    (args.out / "gemrel.jsonl").write_text(
        "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in found), encoding="utf-8"
    )

    for c in texts:
        for cond in conditions(c):
            base, seed = base_and_seed(cond)
            if seed is not None:
                texts[c][cond] = shuffle_texts(texts[c][base], seed, rows[c])
        stats[c] = {
            cond: {
                "n": len(v),
                "words_mean": float(np.mean([len(x.split()) for x in v])),
                "empty": sum(1 for x in v if not x.strip()),
                "changed_by_shuffle": (
                    sum(a != b for a, b in zip(texts[c][base_and_seed(cond)[0]], v, strict=True))
                    if "wshuf" in cond
                    else None
                ),
            }
            for cond, v in texts[c].items()
        }
    types = {}
    for f in found:
        for t in f["types"]:
            types[t] = types.get(t, 0) + 1
    stats["gemrel_types"] = types
    args.scratch.mkdir(parents=True, exist_ok=True)
    (args.scratch / "texts.pkl").write_bytes(pickle.dumps({"texts": texts, "rows": rows}))
    (args.out / "prep_stats.json").write_text(json.dumps(stats, indent=1))
    samples = {c: {k: v[:3] for k, v in t.items()} for c, t in texts.items()}
    (args.out / "prep_samples.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False))
    log(f"prep stats: {json.dumps(stats)}")


# ---------------------------------------------------------------- score (GPU)


def cache_dir_for(repo: str) -> str | None:
    """A read-only volume cache holding the model, else container disk; off a pod (no
    /workspace), None: the default Hugging Face cache."""
    name = "models--" + repo.replace("/", "--")
    for c in CACHES:
        if (Path(c) / name / "snapshots").exists():
            return c
    return SCRATCH_HF if Path("/workspace").exists() else None


def stored_rows(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[(r["lm"], r["caption"], r["condition"], r["kind"], r["target"])] = r
    return out


def compare(new: dict, old: dict) -> dict:
    return {
        "max_abs_cka": float(np.abs(np.array(new["cka"]) - np.array(old["cka"])).max()),
        "max_abs_knn10": float(
            np.abs(np.array(new["knn"]["10"]) - np.array(old["knn"]["10"])).max()
        ),
    }


def stage_score(args) -> None:
    from geoprh import knn_sweep as ksw
    from geoprh import lexical as lex

    R26 = _module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
    P2 = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    P1, X20 = P2.P1, P2.X20
    dev = P2.device()
    data = pickle.loads((args.scratch / "texts.pkl").read_bytes())
    texts, rows = data["texts"], data["rows"]
    vit = {}
    for short, key in (("dino", P1.DINO), ("clip", P1.CLIP)):
        layers, names = P1.load_layers(P1.feature_path(args, key))
        vit[short] = (layers, names)
    log("ViT layers loaded")

    def scorers_for(caption: str) -> dict:
        """{split: (Scorer, image positions within the caption set)}."""
        idx = np.asarray(rows[caption])
        parts = {"all": np.arange(len(idx)), **halves(len(idx))}
        parts = {k: v for k, v in parts.items() if k in args.splits}
        out = {}
        for split, pos in parts.items():
            n = len(pos)
            ks = [k for k in R26.KS if k < n // 2]
            targets = [
                R26.Target(s, [x[idx[pos]] for x in layers], names, max(ks), dev, ksw, lex)
                for s, (layers, names) in vit.items()
            ]
            out[split] = (R26.Scorer(targets, ks, dev, ksw, lex), pos)
        return out

    path = args.out / "rows.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["lm"], r["caption"], r["condition"], r["kind"], r["split"]))
    old = stored_rows(args.exp026 / "rows.jsonl") if args.exp026 else {}
    checks = json.loads((args.out / "checks.json").read_text()) if (args.out / "checks.json").exists() else {}

    def write(rs) -> None:
        with path.open("a") as fh:
            for r in rs:
                fh.write(json.dumps(r) + "\n")

    only = parse_only(args.only)

    def wanted(caption: str) -> list[str]:
        conds = conditions(caption)
        return [c for c in conds if only is None or c in only.get(caption, [])]

    t_start = time.time()
    for repo in args.repos:
        key = repo.replace("/", "__")
        todo = [
            (c, cond)
            for c in args.captions
            for cond in wanted(c)
            if any((repo, c, cond, "lm", s) not in done for s in args.splits)
        ]
        if not todo:
            continue
        model, dec, _, tok = X20.load(repo, None, "causal", dev, cache_dir_for(repo))
        special = set(tok.all_special_ids)
        for caption in args.captions:
            if not any(c == caption for c, _ in todo):
                continue
            sc = scorers_for(caption)
            n = len(rows[caption])
            log(f"targets ready: {caption}, n = {n}")
            for cond in conditions(caption):
                if (caption, cond) not in todo:
                    continue
                t0 = time.time()
                ids = P2.tokenise(tok, texts[caption][cond], True)
                keep = [i for i, x in enumerate(ids) if R26.real_tokens(x, special)]
                keep_set = set(keep)
                feats = X20.mean_pooled_ids(dec, tok, [ids[i] for i in keep], args.tokens)
                t1 = time.time()
                full = torch.zeros(n, *feats.shape[1:])
                full[torch.as_tensor(keep)] = feats
                del feats
                v = R26.clamp_value(full, dev)
                L = full.shape[1]
                base, seed = base_and_seed(cond)
                meta = {
                    "lm": repo,
                    "caption": caption,
                    "condition": cond,
                    "base": base,
                    "seed": seed,
                    "tokens_mean": float(np.mean([len(x) for x in ids])),
                    "empty_rows": n - len(keep),
                    "n_lm_layers": L,
                    "clamp": float(v),
                }
                for split, (scorer, pos) in sc.items():
                    pos_t = torch.as_tensor(pos)
                    res = scorer.score(
                        F.normalize(full[pos_t, i].clamp(-v, v), dim=-1) for i in range(L)
                    )
                    rs = R26.rows_from(res, scorer, {**meta, "kind": "lm", "split": split})
                    write(rs)
                    checkable = cond in ("intact", "nofunc") and caption in ("orig", "gemini")
                    if split == "all" and checkable and args.limit is None:
                        for r in rs:
                            o = old.get((repo, caption, cond, "lm", r["target"]))
                            if o is not None:
                                rep = compare(r, o)
                                checks[f"{key}/{caption}/{cond}/{r['target']}"] = rep
                                log(f"exp-026 check {key} {caption} {cond} {r['target']}: {rep}")
                                if cond == "intact":
                                    assert max(rep.values()) < args.tol, "differs from exp-026"
                        (args.out / "checks.json").write_text(json.dumps(checks, indent=1))
                    if seed is None:  # floor of the same tokens; shuffles share their base's
                        sub = [int(i) for i in pos if i in keep_set]
                        x = lex.to_unit_rows(lex.tfidf(lex.count_matrix([ids[i] for i in sub])[0]))
                        fl = torch.zeros(len(pos), x.shape[1])
                        where = {p: j for j, p in enumerate(pos)}
                        fl[torch.as_tensor([where[i] for i in sub])] = x
                        write(
                            R26.rows_from(
                                scorer.score([fl]), scorer, {**meta, "kind": "floor", "split": split}
                            )
                        )
                        del x, fl
                del full
                gc.collect()
                torch.cuda.empty_cache()
                log(
                    f"done {key} {caption} {cond}: forward {t1 - t0:.0f}s, "
                    f"score {time.time() - t1:.0f}s, total {time.time() - t_start:.0f}s"
                )
            del sc
            gc.collect()
            torch.cuda.empty_cache()
        del model, dec
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exp016", type=Path, required=True)
    p.add_argument("--exp018", type=Path, default=None)
    p.add_argument("--exp026", type=Path, default=None, help="exp-026 output dir (rows.jsonl)")
    p.add_argument("--stages", default="prep,score")
    p.add_argument("--scratch", type=Path, default=Path("/root/exp032b"))
    p.add_argument("--repos", type=lambda s: s.split(","), default=LMS)
    p.add_argument("--captions", type=lambda s: s.split(","), default=list(CAPTIONS))
    p.add_argument("--data", type=Path, default=None, help="captions parquet (default: exp016/d2.parquet)")
    p.add_argument("--caption-sets", default="orig:caption,gemini:gemini_caption",
                   help="name:column pairs read from the parquet")  # fmt: skip
    p.add_argument("--extra-for", default="", help="caption sets that also get exp-026's other deletions")
    p.add_argument("--tokens", type=int, default=3000)
    p.add_argument("--processes", type=int, default=6)
    p.add_argument("--tol", type=float, default=0.003)
    p.add_argument("--splits", type=lambda s: s.split(","), default=["all", "A", "B"])
    p.add_argument("--only", default=None, help="caption:cond,cond;caption:cond (default: all)")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    EXTRA_FOR.update(x for x in args.extra_for.split(",") if x)
    if args.exp018 is None:
        args.exp018 = args.exp016
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in args.stages.split(","):
        log(f"=== stage {stage}")
        {"prep": stage_prep, "score": stage_score}[stage](args)
        log(f"=== stage {stage} done")


if __name__ == "__main__":
    main()
