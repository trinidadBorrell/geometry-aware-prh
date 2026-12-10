"""exp-036 (E1): the representation ladder in four caption regimes, scored against five vision
models, as `experiments/protocol-acl2027.md` fixes it (§1-§5, §7).

Stages:
- `lexical`: tfidf (primary), bow, tfidf_raw, tfidf_stop, ngram12 (sensitivity); glove (primary
  static), wiki300, domain300 (PPMI-SVD d = 300 fitted on held-out captions of the regime).
- `llm`:     per LLM, per caption set: `intact` (every hidden state, mean over all tokens with BOS,
  PRH clamp + l2) and `shuf` (whole-word shuffles, seeds 0-4 for short sets, 0-2 for long; the
  seed mean). `emb` is `intact`'s layer 0 (no separate pass).
Each representation x vision model gives grids [text layer, vision layer] of mutual kNN (k = 10,
100) and CKA with exact nulls, nulls of the max (scorer.py), and per-item overlaps at the cells the
protocol reads: each rung's max cell; for LLMs also the contrast cell c* (argmax of the mean of
intact and shuf calibrated grids, per measure) and the k = 10 depth profiles at c*'s vision layer.
CKA gets a 20-block jackknife at the same cells.

With `--role dev` (robustness protocol §5.2) only DINOv2-g is scored and no nulls are drawn.

Outputs (`--out`, on the volume): rows.jsonl (one line per representation x vision model),
items/<dataset>_<role>/<set>/<rung>.npz, checks.json.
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
CORE_LLMS = [
    "bigscience/bloomz-1b7", "bigscience/bloomz-7b1",
    "openlm-research/open_llama_3b", "openlm-research/open_llama_7b",
    "unsloth/Llama-3.2-3B", "NousResearch/Meta-Llama-3.1-8B",
    "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B",
    "unsloth/gemma-2-2b", "unsloth/gemma-2-9b",
]  # fmt: skip
LONG = {"gfull", "dfull"}
FIT = {  # set -> held-out fit corpus for domain300
    "orig": ("wit_fit.parquet", "caption"),
    "gfull": ("wit_fit.parquet", "gemini_caption"),
    "c1": ("coco_fit.txt", None),
    "dfull": ("docci_dev", None),
}


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SC = _module("exp036_scorer", HERE / "scorer.py")
PREP = _module("exp036_prepare", HERE / "prepare.py")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def seeds_for(cset: str) -> list[int]:
    return [0, 1, 2] if cset in LONG else [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- targets and captions


def load_targets(a, ds: str, role: str) -> list:
    M16 = _module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
    index = json.loads((a.data / "vision_index.json").read_text())
    keys = ["dinov2g"] if role == "dev" else list(PREP.VISION)
    out = []
    for key in keys:
        layers, names = M16.prepared_layers(Path(index[f"{key}/{ds}_{role}"]))
        layers, names = layers[:7], names[:7]  # 'final' (if stored) is not a block output
        out.append(SC.Target.build(key, layers, names, "cuda"))
        out[-1].layers = layers  # CPU copy, for the float64 check
        log(f"target {key} {ds}/{role}: n = {out[-1].n}, layers {names}")
    return out


def captions(a, ds: str, role: str):
    import pandas as pd

    return pd.read_parquet(a.data / f"captions_{ds}_{role}.parquet")


# ---------------------------------------------------------------- outputs


class Store:
    """rows-<shard>.jsonl per pod (no two pods append to one file); all shards count as done."""

    def __init__(self, out: Path, shard: str):
        self.out = out
        self.rows = out / f"rows-{shard}.jsonl"
        self.done = set()
        for f in out.glob("rows-*.jsonl"):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                self.done.add((r["dataset"], r["role"], r["set"], r["rung"]))

    def has(self, *key) -> bool:
        return tuple(key) in self.done

    def write(self, rows: list[dict], items: dict, key: tuple) -> None:
        f = self.out / "items" / f"{key[0]}_{key[1]}" / key[2] / f"{key[3].replace('/', '__')}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **items)
        with self.rows.open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        self.done.add(key)


def _r(x) -> list:
    return np.round(np.asarray(x, dtype=np.float64), 6).tolist()


def _argmax2(g: torch.Tensor) -> tuple[int, int]:
    i = int(g.argmax())
    return divmod(i, g.shape[1])


def grid_row(base: dict, t, res: dict, p_knn: int) -> dict:
    row = {**base, "target": t.short, "names_vit": t.names, "n": t.n,
           "knn": {str(k): _r(res["knn"][j]) for j, k in enumerate(SC.KS)},
           "knn_mu0": {str(k): k / (t.n - 1) for k in SC.KS},
           "cka": _r(res["cka"]), "cka_mu0": _r(res["cka_mu0"])}  # fmt: skip
    if p_knn:
        for j, k in enumerate(SC.KS):
            row[f"knn{k}_nullmax"] = _r(res["knn_nullmax"][:, j])
            row[f"knn{k}_nullmax0"] = _r(res["knn_nullmax0"][:, j])
        row["cka_nullmax"] = _r(res["cka_nullmax"])
        row["cka_nullmax0"] = _r(res["cka_nullmax0"])
    return row


def cells_of(res: dict, n: int) -> dict:
    """Max cells (raw score) per measure: all text layers, and the first text layer only."""
    out = {}
    for j, k in enumerate(SC.KS):
        out[f"knn{k}"] = _argmax2(res["knn"][j])
        out[f"knn{k}_l0"] = (0, int(res["knn"][j][0].argmax()))
    out["cka"] = _argmax2(res["cka"])
    out["cka_l0"] = (0, int(res["cka"][0].argmax()))
    return out


def check_first(t, rep_layers: list[torch.Tensor], res: dict, checks: dict, tag: str, tol=1e-4) -> None:
    """CPU float64 metrics at the CKA and 10-NN max cells vs the GPU scorer."""
    from geoprh import metrics as M

    i, v = _argmax2(res["cka"])
    want = M.cka_linear(rep_layers[i].cpu().double(), t.layers[v].double())
    got = float(res["cka"][i, v])
    i2, v2 = _argmax2(res["knn"][0])
    want_k = M.mutual_knn(rep_layers[i2].cpu().float(), t.layers[v2].float(), 10, tie_seed=0)
    got_k = float(res["knn"][0][i2, v2])
    checks[tag] = {"cka": got, "cka_cpu64": want, "knn10": got_k, "knn10_cpu": want_k}
    log(f"check {tag}: {checks[tag]}")
    assert abs(got - want) < tol, f"GPU CKA differs from float64: {got} vs {want}"
    assert abs(got_k - want_k) < 0.002, f"GPU mutual kNN differs: {got_k} vs {want_k}"


# ---------------------------------------------------------------- lexical and static rungs


def lexical_feats(texts: list[str]) -> dict[str, np.ndarray]:
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    tf = lambda **kw: TfidfVectorizer(lowercase=True, dtype=np.float32, **kw).fit_transform(texts)  # noqa: E731
    return {
        "tfidf": tf(sublinear_tf=True),
        "bow": CountVectorizer(lowercase=True, binary=True, dtype=np.float32).fit_transform(texts),
        "tfidf_raw": tf(),
        "tfidf_stop": tf(sublinear_tf=True, stop_words="english"),
        "ngram12": tf(sublinear_tf=True, ngram_range=(1, 2), min_df=2),
    }


def idf_mean(texts: list[str], vocab: list[str], vecs: np.ndarray) -> np.ndarray:
    """IDF-weighted mean of in-vocabulary word vectors (idf from the evaluation captions)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    keep = {}
    for i, w in enumerate(vocab):
        keep.setdefault(str(w), i)
    words = list(keep)
    x = TfidfVectorizer(lowercase=True, vocabulary=words, norm=None, dtype=np.float32).fit_transform(texts)
    return np.ascontiguousarray(x @ vecs[np.array([keep[w] for w in words])], dtype=np.float32)


def domain_vectors(a, cset: str) -> tuple[list[str], np.ndarray]:
    """exp-029's PPMI-SVD recipe (vocab 50k, min count 5, +-5 window), d = 300, cached per corpus."""
    import pandas as pd

    WD = _module("exp029_words", ROOT / "exp-029-ood-word-vectors" / "words.py")
    src, col = FIT[cset]
    name = f"{src.split('.')[0]}_{col or 'text'}"
    path = a.out / "vectors" / f"domain300_{name}.npz"
    if not path.exists():
        if src.endswith(".parquet"):
            lines = pd.read_parquet(a.data / src, columns=[col])[col].tolist()
        elif src == "docci_dev":
            lines = captions(a, "docci", "dev")["dfull"].tolist()
        else:
            lines = (a.data / src).read_text(encoding="utf-8").splitlines()
        an = WD.analyzer()
        docs = lambda: (an(t) for t in lines)  # noqa: E731
        vocab = WD.build_vocab(docs(), 50000, 5)
        index = {w: i for i, w in enumerate(vocab)}
        p = WD.ppmi_sparse(WD.cooc_window(WD.to_ids(docs(), index), len(vocab), 5))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, vocab=np.array(vocab), vecs=WD.vectors(p, 300).astype(np.float32))
        log(f"domain300 {name}: {len(vocab)} words from {len(lines)} texts")
    z = np.load(path)
    return [str(w) for w in z["vocab"]], z["vecs"].astype(np.float32)


def static_feats(a, cset: str, texts: list[str], glove) -> dict[str, np.ndarray]:
    out = {"glove": idf_mean(texts, glove[0][1:], glove[1][1:])}
    wiki = sorted(a.exp029.glob("vectors/*wiki*10x*.npz")) if a.exp029 else []
    if wiki:
        z = np.load(wiki[0])
        out["wiki300"] = idf_mean(texts, [str(w) for w in z["vocab"]], z["vecs"][:, :300].astype(np.float32))
    out["domain300"] = idf_mean(texts, *domain_vectors(a, cset))
    return out


def _dense_unit(x) -> torch.Tensor:
    x = torch.as_tensor(x.toarray() if hasattr(x, "toarray") else x, dtype=torch.float32)
    return F.normalize(x, dim=-1)


def score_single(a, store, targets, ds, role, cset, rung, x: torch.Tensor, extra: dict) -> None:
    rep = SC.TextRep([[x.cuda()]], "cuda")
    p_knn, p_cka = (0, 0) if role == "dev" else (a.p_knn, a.p_cka)
    rows, items = [], {}
    for t in targets:
        res = SC.score(t, rep, p_knn, p_cka)
        cells = cells_of(res, t.n)
        rows.append(grid_row({"dataset": ds, "role": role, "set": cset, "rung": rung, **extra,
                              "cells": cells}, t, res, p_knn))  # fmt: skip
        items[f"{t.short}__knn"] = res["items"][:, 0].half().cpu().numpy()  # [ks, Lv, n]
        if role != "dev":
            jk = SC.cka_jackknife(t, rep, [cells["cka"]])
            rows[-1]["cka_jackknife"] = {"cell": list(cells["cka"]), "values": _r(jk[cells["cka"]])}
        del res
    store.write(rows, items, (ds, role, cset, rung))
    del rep
    torch.cuda.empty_cache()


def stage_lexical(a, store) -> None:
    R29 = _module("exp029_run", ROOT / "exp-029-ood-word-vectors" / "run.py")
    glove = R29.load_glove()
    for ds in a.datasets:
        targets = load_targets(a, ds, a.role)
        caps = captions(a, ds, a.role)
        for cset in caps.columns:
            texts = caps[cset].tolist()
            feats = {**lexical_feats(texts), **static_feats(a, cset, texts, glove)}
            for rung, x in feats.items():
                if store.has(ds, a.role, cset, rung):
                    continue
                t0 = time.time()
                score_single(a, store, targets, ds, a.role, cset, rung, _dense_unit(x),
                             {"dim": int(x.shape[1])})  # fmt: skip
                log(f"{ds}/{a.role} {cset} {rung}: d = {x.shape[1]}, {time.time() - t0:.0f}s")
        del targets
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- LLMs


def load_llm(repo: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    RB = _module("exp032_run_b", ROOT / "exp-032-ngram-graded-order" / "run_b.py")
    cache = RB.cache_dir_for(repo)
    kw = {"cache_dir": cache, "torch_dtype": torch.bfloat16}
    if "gemma" in repo:
        kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(repo, **kw).cuda().eval()
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def llm_layers(model, tok, texts: list[str], budget: int) -> list[torch.Tensor]:
    """PRH-prepared layers (clamp at q = 0.95 over all layers, l2), each [n, d] on the GPU."""
    P2 = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    R26 = _module("exp026_run", ROOT / "exp-026-word-masking" / "run.py")
    ids = P2.tokenise(tok, texts, True)
    with torch.no_grad():
        f = P2.X20.mean_pooled_ids(model.base_model, tok, ids, budget)  # [n, L, d] float32, CPU
    v = R26.clamp_value(f, "cuda")
    out = [F.normalize(f[:, i].cuda().clamp(-float(v), float(v)), dim=-1) for i in range(f.shape[1])]
    del f
    return out


def stage_llm(a, store) -> None:
    from geoprh.word_shuffle import shuffle_texts

    checks_f = a.out / f"checks-{a.shard}.json"
    checks = json.loads(checks_f.read_text()) if checks_f.exists() else {}
    for ds in a.datasets:
        caps = captions(a, ds, a.role)
        todo = [(r, c) for r in a.llms for c in caps.columns if not store.has(ds, a.role, c, f"{r}/intact")]
        if not todo:
            continue
        targets = load_targets(a, ds, a.role)
        p_knn, p_cka = (0, 0) if a.role == "dev" else (a.p_knn, a.p_cka)
        for repo in a.llms:
            sets = [c for r, c in todo if r == repo]
            if not sets:
                continue
            model, tok = load_llm(repo)
            for cset in sets:
                t0 = time.time()
                texts = caps[cset].tolist()
                intact = llm_layers(model, tok, texts, a.tokens)
                shuf = [llm_layers(model, tok, shuffle_texts(texts, s), a.tokens) for s in seeds_for(cset)]
                t1 = time.time()
                rep_i, rep_s = SC.TextRep([intact], "cuda"), SC.TextRep(shuf, "cuda")
                L = len(intact)
                rows, items = [], {}
                base = {"dataset": ds, "role": a.role, "set": cset, "llm": repo, "n_layers": L}
                for t in targets:
                    ri, rs = SC.score(t, rep_i, p_knn, p_cka), SC.score(t, rep_s, p_knn, p_cka, seed=1)
                    key = f"{repo}/{ds}/{a.role}/{cset}/{t.short}"
                    if a.check and not checks and t.short == "dinov2g" and a.role == "eval":
                        check_first(t, intact, ri, checks, key)
                        checks_f.write_text(json.dumps(checks, indent=1))
                    ci, cs = cells_of(ri, t.n), cells_of(rs, t.n)
                    cstar = {}
                    for j, k in enumerate(SC.KS):
                        mean = (ri["knn"][j] + rs["knn"][j]) / 2  # the null k/(n-1) is a constant
                        cstar[f"knn{k}"] = _argmax2(mean)
                    cstar["cka"] = _argmax2((ri["cka"] - ri["cka_mu0"] + rs["cka"] - rs["cka_mu0"]) / 2)
                    rows.append(grid_row({**base, "rung": f"{repo}/intact", "cells": ci, "cstar": cstar}, t, ri, p_knn))
                    rows.append(grid_row({**base, "rung": f"{repo}/shuf", "seeds": seeds_for(cset), "cells": cs,
                                          "cstar": cstar}, t, rs, p_knn))  # fmt: skip
                    for j, k in enumerate(SC.KS):
                        m = f"knn{k}"
                        pick = {"I_max": (ri, ci[m]), "S_max": (rs, cs[m]), "E_max": (ri, ci[f"{m}_l0"]),
                                "I_c": (ri, cstar[m]), "S_c": (rs, cstar[m])}  # fmt: skip
                        for name, (res, (li, vi)) in pick.items():
                            items[f"{t.short}__{m}__{name}"] = res["items"][j, li, vi].half().cpu().numpy()
                    v10 = cstar["knn10"][1]
                    items[f"{t.short}__knn10__I_depth"] = ri["items"][0, :, v10].half().cpu().numpy()
                    items[f"{t.short}__knn10__S_depth"] = rs["items"][0, :, v10].half().cpu().numpy()
                    if a.role != "dev":
                        jki = SC.cka_jackknife(t, rep_i, sorted({ci["cka"], ci["cka_l0"], cstar["cka"]}))
                        jks = SC.cka_jackknife(t, rep_s, sorted({cs["cka"], cstar["cka"]}))
                        rows[-2]["cka_jackknife"] = {f"{i},{v}": _r(x) for (i, v), x in jki.items()}
                        rows[-1]["cka_jackknife"] = {f"{i},{v}": _r(x) for (i, v), x in jks.items()}
                    del ri, rs
                store.write([r for r in rows if r["rung"].endswith("/shuf")], {}, (ds, a.role, cset, f"{repo}/shuf"))
                store.write([r for r in rows if r["rung"].endswith("/intact")], items, (ds, a.role, cset, f"{repo}/intact"))
                del intact, shuf, rep_i, rep_s
                gc.collect()
                torch.cuda.empty_cache()
                log(f"{repo} {ds}/{a.role} {cset}: forward {t1 - t0:.0f}s, score {time.time() - t1:.0f}s")
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
            if a.drop_weights:
                import shutil

                for c in (Path("/root/hf-scratch/hub"), Path("/root/hf-scratch")):
                    shutil.rmtree(c / f"models--{repo.replace('/', '--')}", ignore_errors=True)
        del targets
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages", help="comma-separated: lexical,llm")
    p.add_argument("--data", type=Path, required=True, help="prepare.py output")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exp029", type=Path, default=None, help="exp-029 output (vectors/)")
    p.add_argument("--datasets", type=lambda s: s.split(","), default=["coco", "wit", "docci"])
    p.add_argument("--role", default="eval", choices=["eval", "dev"])
    p.add_argument("--llms", type=lambda s: [x for x in s.split(",") if x], default=CORE_LLMS)
    p.add_argument("--p-knn", type=int, default=200)
    p.add_argument("--p-cka", type=int, default=200)
    p.add_argument("--shard", default="0", help="this pod's name for its rows file")
    p.add_argument("--check", action="store_true", help="float64 check of the first LLM cell (once)")
    p.add_argument("--tokens", type=int, default=16000, help="tokens per forward batch")
    p.add_argument("--drop-weights", action="store_true", help="delete downloaded weights after use")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    store = Store(a.out, a.shard)
    for s in a.stages.split(","):
        log(f"stage {s}")
        {"lexical": stage_lexical, "llm": stage_llm}[s](a, store)


if __name__ == "__main__":
    main()
