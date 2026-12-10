"""exp-034 A and D: the representation ladder on COCO-5k, and two human captions of one image.

Rungs (each configuration scored separately; the analysis picks one on half A and reads half B,
and the reverse, as in exp-029 / exp-032 A):
- `tfidf`:  word TF-IDF, English stopwords removed or kept x plain or sublinear TF;
- `ngram`:  TF-IDF 1-2-grams, stopwords removed or kept, sublinear, min_df 2;
- `static`: exp-029's general-text vectors (every `vectors/*.npz` except caption-fitted ones) at
            128-1024 dims, and GloVe 6B 300d, TF-IDF-weighted over the caption (exp-029);
- `same`:   the same recipe fitted on COCO train2017 captions (exp-028/029 "same-source");
- LLMs:     every hidden state, mean over all tokens (BOS included), PRH clamp over all layers.
Every feature set is scored with exp-026's scorer against the 7 stored layers of DINOv2 and CLIP
on two fixed halves of the images (seed 0); rows carry the full [text layer, ViT layer] grids.

D (`texttext`): mutual 10-NN and linear CKA between a representation of caption 1 and of
caption 2 of the same images (same configuration, same layer), all images.

    python experiments/exp-034-coco-replication/ladder.py --data <prepare out> --exp029 <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LLMS = [
    "bigscience/bloomz-1b7",
    "bigscience/bloomz-7b1",
    "openlm-research/open_llama_7b",
    "huggyllama/llama-13b",
    "NousResearch/Meta-Llama-3.1-8B",
    "Qwen/Qwen2.5-7B",
]
CAPTIONS = ("caption", "caption_2")
KS = (10, 100, 1000)
DIMS = (128, 256, 512, 1024)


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


def halves(n: int) -> dict[str, np.ndarray]:
    perm = np.random.default_rng(0).permutation(n)
    return {"A": np.sort(perm[: n // 2]), "B": np.sort(perm[n // 2 :])}


# ---------------------------------------------------------------- lexical and static rungs


def lexical(texts: list[str]) -> dict[str, torch.Tensor]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    out = {}
    for stop in (True, False):
        for sub in (False, True):
            v = TfidfVectorizer(lowercase=True, stop_words="english" if stop else None, sublinear_tf=sub)
            out[f"tfidf__{'stop' if stop else 'all'}__{'sub' if sub else 'plain'}"] = v.fit_transform(texts)
        v = TfidfVectorizer(lowercase=True, stop_words="english" if stop else None, ngram_range=(1, 2),
                            sublinear_tf=True, min_df=2)  # fmt: skip
        out[f"ngram__{'stop' if stop else 'all'}__sub"] = v.fit_transform(texts)
    return {k: torch.from_numpy(np.asarray(normalize(x).todense(), dtype=np.float32)) for k, x in out.items()}


def fit_same_source(train_txt: Path, out: Path) -> Path:
    """exp-029's recipe (vocab 50k, min count 5, +-5 window, PPMI, SVD) on COCO train captions."""
    WD = _module("exp029_words", ROOT / "exp-029-ood-word-vectors" / "words.py")
    path = out / "vectors_coco_train.npz"
    if path.exists():
        return path
    an = WD.analyzer()
    lines = train_txt.read_text(encoding="utf-8").splitlines()
    docs = lambda: (an(t) for t in lines)  # noqa: E731
    vocab = WD.build_vocab(docs(), 50000, 5)
    index = {w: i for i, w in enumerate(vocab)}
    p = WD.ppmi_sparse(WD.cooc_window(WD.to_ids(docs(), index), len(vocab), 5))
    np.savez(path, vocab=np.array(vocab), vecs=WD.vectors(p, max(DIMS)).astype(np.float16))
    log(f"same-source vectors: {len(vocab)} words from {len(lines)} COCO train captions")
    return path


def static(texts: list[str], exp029: Path | None, same: Path, glove) -> dict[str, torch.Tensor]:
    R29 = _module("exp029_run", ROOT / "exp-029-ood-word-vectors" / "run.py")
    out = {}
    files = sorted((exp029 / "vectors").glob("*.npz")) if exp029 else []
    files = [f for f in files if not f.stem.startswith("cap-")] + [same]
    for f in files:
        z = np.load(f)
        vocab, vecs = [str(w) for w in z["vocab"]], z["vecs"].astype(np.float32)
        fam = "same" if f == same else "static"
        for k in DIMS:
            if k <= vecs.shape[1]:
                x = R29.caption_vectors(texts, vocab, vecs[:, :k])
                out[f"{fam}__{f.stem}__k{k}"] = F.normalize(x, dim=-1)
    if glove is not None:
        gv, ge = glove
        out["static__glove__k300"] = F.normalize(R29.caption_vectors(texts, gv[1:], ge[1:]), dim=-1)
    return out


# ---------------------------------------------------------------- scoring


def text_text(a: torch.Tensor, b: torch.Tensor, lex) -> dict:
    """Mutual 10-NN and CKA (calibrated) between two representations of the same images."""
    R33 = _module("exp033_run", ROOT / "exp-033-meaning-reorder" / "run.py")
    a, b = a.cuda().float(), b.cuda().float()
    r = torch.arange(len(a), device="cuda")
    return {"k10": R33.mutual_knn(a, b, r, 10), "cka": R33.cka(a, b, r, lex)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True, help="prepare.py output (d2.parquet, features/)")
    p.add_argument("--exp029", type=Path, default=None, help="exp-029 output (vectors/*.npz)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llms", type=lambda s: [x for x in s.split(",") if x], default=LLMS)
    p.add_argument("--no-glove", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tokens", type=int, default=3000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    from geoprh import knn_sweep as ksw
    from geoprh import lexical as lex

    R26 = _module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
    P2 = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    RB = _module("exp032_run_b", ROOT / "exp-032-ngram-graded-order" / "run_b.py")
    P1, X20 = P2.P1, P2.X20
    df = pd.read_parquet(a.data / "d2.parquet")
    n = a.limit or len(df)
    df = df.iloc[:n]
    texts = {c: df[c].tolist() for c in CAPTIONS}
    sp = halves(n)
    ks = [k for k in KS if k < n // 4]
    vit = {}
    for short, key in (("dino", P1.DINO), ("clip", P1.CLIP)):
        layers, names = P1.load_layers(a.data / "features" / f"{key}__d2l.pt")
        vit[short] = ([x[:n] for x in layers], names)
    scorers = {}
    for split, pos in sp.items():
        targets = [R26.Target(s, [x[torch.as_tensor(pos)] for x in L], nm, max(ks), "cuda", ksw, lex)
                   for s, (L, nm) in vit.items()]  # fmt: skip
        scorers[split] = R26.Scorer(targets, ks, "cuda", ksw, lex)
    rows_path, tt_path = a.out / "rows.jsonl", a.out / "texttext.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["caption"], r["rung"], r["config"]))

    def score(caption, rung, config, layers: list[torch.Tensor], extra=None):
        if (caption, rung, config) in done:
            return
        with rows_path.open("a") as fh:
            for split, pos in sp.items():
                pos_t = torch.as_tensor(pos)
                res = scorers[split].score(x[pos_t] for x in layers)
                base = {"caption": caption, "rung": rung, "config": config, "split": split, **(extra or {})}
                for r in R26.rows_from(res, scorers[split], base):
                    fh.write(json.dumps(r) + "\n")

    def tt(rung, config, xa: list[torch.Tensor], xb: list[torch.Tensor]):
        with tt_path.open("a") as fh:
            for li, (u, v) in enumerate(zip(xa, xb, strict=True)):
                fh.write(json.dumps({"rung": rung, "config": config, "layer": li, **text_text(u, v, lex)}) + "\n")

    # lexical and static rungs
    R29 = _module("exp029_run", ROOT / "exp-029-ood-word-vectors" / "run.py")
    glove = None if a.no_glove else R29.load_glove()
    same = fit_same_source(a.data / "train_captions.txt", a.out)
    feats = {}
    for c in CAPTIONS:
        feats[c] = {**lexical(texts[c]), **static(texts[c], a.exp029, same, glove)}
        for config, x in feats[c].items():
            score(c, config.split("__")[0], config, [x])
        log(f"lexical and static rungs scored: {c} ({len(feats[c])} configurations)")
    if not tt_path.exists():
        for config in feats[CAPTIONS[0]]:
            tt(config.split("__")[0], config, [feats[CAPTIONS[0]][config]], [feats[CAPTIONS[1]][config]])
    del feats
    gc.collect()

    # LLMs
    for repo in a.llms:
        if all((c, repo, repo) in done for c in CAPTIONS):
            continue
        model, dec, _, tok = X20.load(repo, None, "causal", "cuda", RB.cache_dir_for(repo))
        per = {}
        for c in CAPTIONS:
            ids = P2.tokenise(tok, texts[c], True)
            f = X20.mean_pooled_ids(dec, tok, ids, a.tokens)
            v = R26.clamp_value(f, "cuda")
            per[c] = [F.normalize(f[:, i].clamp(-v, v), dim=-1) for i in range(f.shape[1])]
            del f
            score(c, repo, repo, per[c], {"n_layers": len(per[c])})
            log(f"{repo} {c}: scored {len(per[c])} layers")
        tt(repo, repo, per[CAPTIONS[0]], per[CAPTIONS[1]])
        del model, dec, per
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
