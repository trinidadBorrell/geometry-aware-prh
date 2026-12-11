"""exp-040 (exploratory, designed after the E1 scores): two controls on what LLMs add to words.

`weighted`: is what an LLM does with unordered words more than weighting them? E1 gives GloVe
WikiText-IDF weights while the LLM's input embeddings (`emb`) are a plain token mean. Here each
core LLM's input embeddings are averaged over the caption's words with the weights GloVe gets:
every token takes the WikiText IDF of the word it belongs to (sklearn's words; start tokens,
punctuation and one-character words get 0). Rungs per LLM: `emb_all` (plain token mean; must
reproduce E1's stored `emb`), `emb_words` (words only, unweighted), `emb_idf`. Scored like E1's
single-layer rungs (`run_fixed.score_rungs`) against DINOv2-g.

`disjoint` (COCO caption 1): alignment between captions that share no content word. For image i
the candidates C_i are the images whose captions share no content word with caption i (Porter
stems of sklearn's words, sklearn's English stop words removed). The vision model's and the text
model's k nearest neighbours of i are both taken within C_i, and the score is their mean overlap.
Max over the layer grid minus the mean of its null of the max (100 permutations of the images;
the candidate sets stay with the captions). LLM features: exp-039's stored intact captions.
The same scores without the restriction check the pipeline against E1.

`order` (designed after `disjoint`): the same on COCO caption 1 and WIT original captions for the
ten core LLMs, intact and word-shuffled (E1's shuffles, seeds 0-2; overlaps averaged over seeds),
so that the order effect can be read where captions share no word.

`five` (COCO, five human captions per image; exp-039's stored features): the amount of caption,
with images, writers and style fixed. For m = 1..5 a text representation of an image is the mean
of its unit features for captions 1..m (word-based rungs: the m captions joined). Also each single
caption j alone (five replications of E1's COCO comparison), and how well a representation of
caption 1 aligns with the same representation of caption 2 (what two describers share).

`weights`: how much the word-vector baselines depend on the word weights. Every E1 regime, each
set of word vectors, weights: none; WikiText IDF (E1's); -log p and SIF, 1e-3 / (1e-3 + p)
(Arora et al. 2017, without their component removal, which is fitted on the set), with p from the
`wordfreq` package; and IDF from the evaluation captions (E1's frozen rungs, for disclosure).

    uv run --no-sync python experiments/exp-040-beyond-words/beyond_words.py weighted --e1 <E1 folder> --out <dir>
    uv run --no-sync --with nltk python experiments/exp-040-beyond-words/beyond_words.py disjoint --e1 .. --exp029 .. --out ..
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp-036-regime-ladder"))
import run as R36  # noqa: E402
import run_fixed as RF  # noqa: E402
import scorer as SC  # noqa: E402

WORD = re.compile(r"(?u)\b\w\w+\b")  # sklearn's default token pattern
KS = (10, 100)


# ---------------------------------------------------------------- weighted input embeddings


def embedding_table(repo: str) -> tuple[torch.Tensor, object]:
    """The LLM's input-embedding table [V, d] float32 as its layer 0 sees it, and its tokenizer.
    Only the checkpoint file that holds the table is downloaded."""
    from huggingface_hub import hf_hub_download, list_repo_files
    from transformers import AutoTokenizer

    cache = R36._module("exp032_run_b", R36.ROOT / "exp-032-ngram-graded-order" / "run_b.py").cache_dir_for(repo)
    files = list_repo_files(repo)
    get = lambda f: hf_hub_download(repo, f, cache_dir=cache)  # noqa: E731
    is_emb = lambda k: k.endswith(("embed_tokens.weight", "word_embeddings.weight"))  # noqa: E731
    is_ln = lambda k: "word_embeddings_layernorm" in k  # noqa: E731
    for index, single in (("model.safetensors.index.json", "model.safetensors"),
                          ("pytorch_model.bin.index.json", "pytorch_model.bin")):  # fmt: skip
        if index in files:
            wm = json.loads(Path(get(index)).read_text())["weight_map"]
            want = sorted({f for k, f in wm.items() if is_emb(k) or is_ln(k)})
            break
        if single in files:
            want = [single]
            break
    found = {}
    for f in want:
        path = get(f)
        if f.endswith(".safetensors"):
            from safetensors import safe_open

            with safe_open(path, "pt") as h:
                found.update({k: h.get_tensor(k) for k in h.keys() if is_emb(k) or is_ln(k)})
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            found.update({k: v.clone() for k, v in sd.items() if is_emb(k) or is_ln(k)})
    emb = next(v for k, v in found.items() if is_emb(k)).float()
    ln = {k.rsplit(".", 1)[1]: v.float() for k, v in found.items() if is_ln(k)}
    if ln:  # BLOOM normalises its input embeddings
        emb = F.layer_norm(emb, (emb.shape[1],), ln["weight"], ln["bias"])
    return emb, AutoTokenizer.from_pretrained(repo, cache_dir=cache)


def token_weights(tok, texts: list[str], idf: dict[str, float]):
    """Per caption: token ids (as E1 tokenises), word mask and IDF weight per token."""
    P2 = R36._module("exp022_phase2", R36.ROOT / "exp-022-lexical-validation" / "phase2.py")
    enc = tok(texts, truncation=True, max_length=P2.X20.MAX_TOKENS, add_special_tokens=True, return_offsets_mapping=True)
    assert enc["input_ids"] == P2.tokenise(tok, texts, True)
    out = []
    for t, ids, offs in zip(texts, enc["input_ids"], enc["offset_mapping"], strict=True):
        w_at = np.zeros(len(t) + 1, dtype=np.float32)
        for m in WORD.finditer(t):
            w_at[m.start() : m.end()] = idf.get(m.group().lower(), 0.0)
        wt = np.array([w_at[s:e].max() if e > s else 0.0 for s, e in offs], dtype=np.float32)
        out.append((np.asarray(ids), wt))
    return out


def pooled(emb: torch.Tensor, toks: list, kind: str) -> torch.Tensor:
    """[n, d] unit rows: weighted mean of the token embeddings."""
    rows, cols, vals = [], [], []
    for i, (ids, wt) in enumerate(toks):
        w = {"emb_all": np.ones_like(wt), "emb_words": (wt > 0).astype(np.float32), "emb_idf": wt}[kind]
        rows.append(np.full(len(ids), i))
        cols.append(ids)
        vals.append(w)
    ix = torch.from_numpy(np.stack([np.concatenate(rows), np.concatenate(cols)]))
    x = torch.sparse_coo_tensor(ix, torch.from_numpy(np.concatenate(vals)), (len(toks), emb.shape[0])).coalesce()
    return F.normalize(torch.sparse.mm(x.cuda(), emb.cuda()), dim=-1).cpu()


def stage_weighted(a) -> None:
    import pandas as pd

    data = a.e1 / "data"
    stored = {}
    for f in a.e1.glob("rows-*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("role") == "eval" and r["rung"].endswith("/intact") and r["target"] == "dinov2g":
                stored[r["dataset"], r["set"], r["llm"]] = r
    sets = {ds: pd.read_parquet(data / f"captions_{ds}_eval.parquet") for ds in ("coco", "wit", "docci")}
    vocab = RF.vocabulary(*[df[c].tolist() for df in sets.values() for c in df.columns])
    idf = RF.wikitext_idf(vocab, data / "wikitext103_df.json")
    out_f = a.out / "weighted.jsonl"
    done = {(r["dataset"], r["set"], r["llm"]) for r in map(json.loads, out_f.read_text().splitlines())} if out_f.exists() else set()
    for llms in [R36.CORE_LLMS[i : i + a.batch] for i in range(0, len(R36.CORE_LLMS), a.batch)]:
        todo = [(ds, c) for ds in sets for c in sets[ds].columns if any((ds, c, l) not in done for l in llms)]
        if not todo:
            continue
        feats = {}
        for repo in llms:
            t0 = time.time()
            emb, tok = embedding_table(repo)
            for ds, c in todo:
                toks = token_weights(tok, sets[ds][c].tolist(), idf)
                for kind in ("emb_all", "emb_words", "emb_idf"):
                    feats[ds, c, repo, kind] = pooled(emb, toks, kind)
            R36.log(f"{repo}: table {tuple(emb.shape)}, {time.time() - t0:.0f}s")
            del emb
        for ds, c in todo:
            t, _ = RF.load_target(data, ds, "dinov2g")
            for repo in llms:  # the plain mean must reproduce the stored layer-0 grid
                rep = SC.TextRep([[feats[ds, c, repo, "emb_all"]]], "cuda")
                s = stored[ds, c, repo]
                dk = np.abs(SC.knn_items(t, rep).mean(-1)[0, 0].cpu().numpy() - np.array(s["knn"]["10"][0])).max()
                dc = np.abs(SC.cka_grid(t, rep)[0].cpu().numpy() - np.array(s["cka"][0])).max()
                R36.log(f"  check emb {ds} {c} {repo}: kNN differs by {dk:.5f}, CKA by {dc:.5f}")
                del rep
            keys = [(repo, kind) for repo in llms for kind in ("emb_words", "emb_idf")]
            rep = SC.TextRep([[feats[ds, c, *k] for k in keys]], "cuda")
            res = RF.score_rungs(t, rep, a.perms)
            items = {}
            with out_f.open("a") as fh:
                for (repo, kind), r in zip(keys, res, strict=True):
                    cells = R36.cells_of(r, t.n)
                    fh.write(json.dumps(R36.grid_row({"dataset": ds, "set": c, "llm": repo, "rung": kind, "cells": cells}, t, r, a.perms)) + "\n")
                    items[f"{repo.replace('/', '__')}__{kind}"] = r["items"][0, 0, cells["knn10"][1]].half().cpu().numpy()
            np.savez_compressed(a.out / f"weighted_items_{ds}_{c}_{R36.CORE_LLMS.index(llms[0])}.npz", **items)
            R36.log(f"{ds} {c}: scored {len(keys)} rungs")
            del t, rep, res
            gc.collect()
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- captions with no word in common


def disjoint_mask(texts: list[str]) -> tuple[np.ndarray, list[set]]:
    """[n, n] bool: captions i and j share no content word (False on the diagonal)."""
    from nltk.stem import PorterStemmer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    st = PorterStemmer()
    stems = [{st.stem(w) for w in WORD.findall(t.lower()) if w not in ENGLISH_STOP_WORDS} for t in texts]
    b = CountVectorizer(analyzer=lambda s: s, binary=True).fit_transform(stems)
    m = (b @ b.T).toarray() == 0
    np.fill_diagonal(m, False)
    return m, stems


def topk_within(x: torch.Tensor, allowed: torch.Tensor, k: int) -> torch.Tensor:
    sim = x @ x.T
    sim[~allowed] = float("-inf")
    return sim.topk(k, dim=1).indices


def vision_member(idx: torch.Tensor, k: int, n: int) -> torch.Tensor:
    m = torch.zeros(n, n, dtype=torch.bool, device=idx.device)
    return m.scatter_(1, idx[:, :k], True)


@torch.no_grad()
def restricted_scores(text: dict, vis: list[torch.Tensor], allowed: torch.Tensor, perms: int) -> dict:
    """text: name -> [L, n, 100] neighbour lists within `allowed`, or [S, L, n, 100] for S seeds whose
    overlaps are averaged. vis: unit vision layers [n, d]."""
    text = {name: (v if v.dim() == 4 else v[None]) for name, v in text.items()}
    n = allowed.shape[0]
    sims = [v @ v.T for v in vis]

    def members(p=None):
        out = []
        for s in sims:
            q = s if p is None else s[p][:, p]
            idx = q.masked_fill(~allowed, float("-inf")).topk(max(KS), dim=1).indices
            out.append([vision_member(idx, k, n) for k in KS])
        return out

    def grid(mem, keep=False):
        res = {}
        for name, idx in text.items():
            g = torch.stack([torch.stack([torch.stack([
                sum(mem[v][j].gather(1, x[i, :, :k]).float().mean(1) for x in idx) / len(idx)
                for v in range(len(vis))]) for i in range(idx.shape[1])]) for j, k in enumerate(KS)])  # fmt: skip
            res[name] = g if keep else g.mean(-1)  # [ks, L, Lv(, n)]
        return res

    obs = grid(members(), keep=True)
    gen = torch.Generator().manual_seed(0)
    null = {name: [] for name in text}
    for _ in range(perms):
        p = torch.randperm(n, generator=gen).to(allowed.device)
        for name, g in grid(members(p)).items():
            null[name].append(g.flatten(1).max(1).values.cpu())
    out = {}
    for name, g in obs.items():
        m, nl = g.mean(-1), torch.stack(null[name])
        out[name] = {}
        for j, k in enumerate(KS):
            c = divmod(int(m[j].argmax()), m.shape[2])
            out[name][k] = {"raw": float(m[j].max()), "null": float(nl[:, j].mean()), "cell": c,
                            "items": g[j, c[0], c[1]].half().cpu().numpy()}  # fmt: skip
    return out


def stage_disjoint(a) -> None:
    import pandas as pd

    data = a.e1 / "data"
    texts = pd.read_parquet(data / "captions_coco_eval.parquet")["c1"].tolist()
    n = len(texts)
    allowed_np, stems = disjoint_mask(texts)
    cnt = allowed_np.sum(1)
    R36.log(f"COCO c1: candidates with no shared content word: median {np.median(cnt):.0f} of {n - 1}, min {cnt.min()}; "
            f"captions without content words: {sum(not s for s in stems)}")  # fmt: skip
    assert cnt.min() > max(KS)
    allowed = {"disjoint": torch.from_numpy(allowed_np).cuda(), "all": ~torch.eye(n, dtype=torch.bool).cuda()}
    idf = RF.wikitext_idf(RF.vocabulary(texts), a.out / "df_coco.json")
    f = RF.rung_features(texts, idf, RF.load_vectors(a.exp029))
    reps = {r: R36._dense_unit(f[r])[None] for r in ("glove_wt", "wiki300_wt", "web300_wt", "glove_mean", "tfidf_wt")}
    lists = {c: {r: torch.stack([topk_within(x.cuda(), allowed[c], max(KS)) for x in v]) for r, v in reps.items()} for c in allowed}
    for d in sorted(a.activations.glob("*/coco_eval_5captions")):
        x = torch.load(d / "features_c0.pt", map_location="cpu", mmap=True)  # [n, L, d] float16, prepared
        x = x["features"] if isinstance(x, dict) else x
        assert x.shape[0] == n
        for c in allowed:
            lists[c][d.parent.name] = torch.stack([topk_within(F.normalize(x[:, i].float().cuda(), dim=-1), allowed[c], max(KS))
                                                   for i in range(x.shape[1])])  # fmt: skip
        R36.log(f"{d.parent.name}: {tuple(x.shape)}")
    rows, items = [], {}
    for key in R36.PREP.VISION:
        t, layers = RF.load_target(data, "coco", key)
        vis = [F.normalize(v.float().cuda(), dim=-1) for v in layers]
        del t
        for c in allowed:
            t0 = time.time()
            res = restricted_scores(lists[c], vis, allowed[c], a.perms if c == "disjoint" else 20)
            for name, e in res.items():
                for k, v in e.items():
                    items[f"{c}__{key}__{k}__{name}"] = v.pop("items")
                    rows.append({"condition": c, "target": key, "rep": name, "k": k, **v})
            R36.log(f"{key} {c}: {time.time() - t0:.0f}s")
        del vis
        torch.cuda.empty_cache()
    (a.out / "disjoint.json").write_text(json.dumps({"rows": rows, "n": n, "candidates": cnt.tolist()}))
    np.savez_compressed(a.out / "disjoint_items.npz", **items)


def stage_order(a) -> None:
    import shutil

    import pandas as pd

    from geoprh.word_shuffle import shuffle_texts

    data, scratch = a.e1 / "data", Path("/root/exp040-lists")
    scratch.mkdir(parents=True, exist_ok=True)
    sets = {"coco": ("coco", "c1"), "wit": ("wit", "orig")}
    texts = {k: pd.read_parquet(data / f"captions_{ds}_eval.parquet")[c].tolist() for k, (ds, c) in sets.items()}
    allowed = {}
    for k, tx in texts.items():
        m, stems = disjoint_mask(tx)
        cnt = m.sum(1)
        R36.log(f"{k}: candidates with no shared content word: median {np.median(cnt):.0f} of {len(tx) - 1}, "
                f"min {cnt.min()}; captions without content words: {sum(not s for s in stems)}")  # fmt: skip
        assert cnt.min() > max(KS)
        allowed[k] = {"disjoint": torch.from_numpy(m), "all": ~torch.eye(len(tx), dtype=torch.bool)}
    for repo in R36.CORE_LLMS:  # neighbour lists, one LLM at a time
        f = scratch / f"{repo.replace('/', '__')}.pt"
        if f.exists():
            continue
        t0 = time.time()
        model, tok = R36.load_llm(repo)
        out = {}
        for k, tx in texts.items():
            for cond in ("intact", 0, 1, 2):
                layers = R36.llm_layers(model, tok, tx if cond == "intact" else shuffle_texts(tx, cond), 3000)
                for c, m in allowed[k].items():
                    out[k, c, cond] = torch.stack([topk_within(x.cuda(), m.cuda(), max(KS)).short().cpu() for x in layers])
        torch.save(out, f)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        for h in (Path("/root/hf-scratch/hub"), Path("/root/hf-scratch")):
            shutil.rmtree(h / f"models--{repo.replace('/', '--')}", ignore_errors=True)
        R36.log(f"{repo}: lists, {time.time() - t0:.0f}s")
    rows, items = [], {}
    for k, tx in texts.items():
        idf = RF.wikitext_idf(RF.vocabulary(tx), a.out / f"df_order_{k}.json")
        f = RF.rung_features(tx, idf, RF.load_vectors(a.exp029))
        static = {r: R36._dense_unit(f[r]).cuda() for r in ("glove_wt", "wiki300_wt", "web300_wt", "glove_mean", "tfidf_wt")}
        for c, m in allowed[k].items():
            lists = {r: torch.stack([topk_within(x, m.cuda(), max(KS)) for x in v[None]]) for r, v in static.items()}
            for repo in R36.CORE_LLMS:
                o = torch.load(scratch / f"{repo.replace('/', '__')}.pt")
                lists[f"{repo}/intact"] = o[k, c, "intact"].long().cuda()
                lists[f"{repo}/shuf"] = torch.stack([o[k, c, s] for s in (0, 1, 2)]).long().cuda()
            for key in R36.PREP.VISION:
                t0 = time.time()
                t, layers = RF.load_target(data, k, key)
                vis = [F.normalize(v.float().cuda(), dim=-1) for v in layers]
                del t
                res = restricted_scores(lists, vis, m.cuda(), a.perms if c == "disjoint" else 20)
                for name, e in res.items():
                    for kk, v in e.items():
                        items[f"{k}__{c}__{key}__{kk}__{name}"] = v.pop("items")
                        rows.append({"dataset": k, "condition": c, "target": key, "rep": name, "k": kk, **v})
                R36.log(f"order {k} {key} {c}: {time.time() - t0:.0f}s")
                del vis
                torch.cuda.empty_cache()
                (a.out / "order.json").write_text(json.dumps(rows))
            del lists
            torch.cuda.empty_cache()
    np.savez_compressed(a.out / "order_items.npz", **items)


def _cal(r: dict) -> dict:
    out = {f"knn{k}": float(r["knn"][j].max() - r["knn_nullmax"][:, j].mean()) for j, k in enumerate(SC.KS)}
    out["cka"] = float(r["cka"].max() - r["cka_nullmax"].mean())
    return out


def stage_five(a) -> None:
    E39 = R36._module("exp039", R36.ROOT / "exp-039-coco-five-captions" / "extract.py")
    data = a.e1 / "data"
    _, caps = E39.captions(a.ann, a.e1.parent / "exp-034-coco-replication" / "d2.parquet")
    n = len(caps)
    vec = RF.load_vectors(a.exp029)
    idf = RF.wikitext_idf(RF.vocabulary([c for cs in caps for c in cs]), a.out / "df_five.json")
    STATIC = ("counts", "tfidf_wt", "glove_wt", "wiki300_wt", "web300_wt")
    conds = {f"m{m}": list(range(m)) for m in range(1, 6)} | {f"j{j}": [j] for j in range(1, 5)}
    static = {}
    for name, js in conds.items():
        f = RF.rung_features([" ".join(cs[j] for j in js) for cs in caps], idf, vec)
        static[name] = {r: R36._dense_unit(f[r]) for r in STATIC}
    out_f = a.out / "five.jsonl"
    done = {(r["cond"], r["target"], r["rep"]) for r in map(json.loads, out_f.read_text().splitlines())} if out_f.exists() else set()
    targets = {}
    for key in R36.PREP.VISION:
        targets[key], _ = RF.load_target(data, "coco", key)

    def run(rep_name, cond, layers):
        rep = None
        for key, t in targets.items():
            if (cond, t.short, rep_name) in done or (key != "dinov2g" and cond not in ("m1", "m5")):
                continue
            rep = SC.TextRep([layers], "cuda") if rep is None else rep
            row = {"cond": cond, "target": t.short, "rep": rep_name, **_cal(SC.score(t, rep, 20, 20))}
            with out_f.open("a") as fh:
                fh.write(json.dumps(row) + "\n")

    def describers(rep_name, x1, x2):
        g = []
        for u, v in zip(x1, x2, strict=True):
            i1, i2 = (SC.knn_indices(z.float().cuda(), 100, SC.TIE_SEED) for z in (u, v))
            g.append([vision_member(i1, k, n).gather(1, i2[:, :k]).float().mean().item() for k in KS])
        with (a.out / "five_describers.jsonl").open("a") as fh:
            fh.write(json.dumps({"rep": rep_name, "knn10": [x[0] for x in g], "knn100": [x[1] for x in g]}) + "\n")

    for cond, fs in static.items():
        for r, x in fs.items():
            run(r, cond, [x])
    for r in STATIC:
        describers(r, [static["m1"][r]], [static["j1"][r]])
    R36.log("five: static done")
    for repo in R36.CORE_LLMS:
        t0 = time.time()
        d = a.activations / repo.replace("/", "__") / "coco_eval_5captions"
        x = [F.normalize(torch.load(d / f"features_c{j}.pt", map_location="cpu").float(), dim=-1) for j in range(5)]
        L = x[0].shape[1]
        describers(repo, x[0].unbind(1), x[1].unbind(1))
        for cond, js in conds.items():
            run(repo, cond, [F.normalize(sum(x[j][:, i] for j in js), dim=-1) for i in range(L)])
        R36.log(f"five: {repo}, {time.time() - t0:.0f}s")
        del x
        gc.collect()


def stage_weights(a) -> None:
    import pandas as pd
    import wordfreq
    from sklearn.feature_extraction.text import CountVectorizer

    data = a.e1 / "data"
    vec = RF.load_vectors(a.exp029)
    out_f = a.out / "weights.jsonl"
    out_f.unlink(missing_ok=True)
    for ds, c in (("coco", "c1"), ("wit", "orig"), ("docci", "dfull"), ("wit", "gfull")):
        texts = pd.read_parquet(data / f"captions_{ds}_eval.parquet")[c].tolist()
        cv = CountVectorizer(lowercase=True, dtype=np.float32)
        x = cv.fit_transform(texts)
        words = cv.get_feature_names_out()
        idf = RF.wikitext_idf(list(words), a.out / f"df_weights_{ds}_{c}.json")
        p = np.array([max(wordfreq.word_frequency(w, "en"), 1e-9) for w in words])
        df = np.asarray((x > 0).sum(0)).ravel()
        weights = {"none": np.ones(len(words)), "wikitext": np.array([idf[w] for w in words]), "neglogp": -np.log(p),
                   "sif": 1e-3 / (1e-3 + p), "evalidf": np.log((1 + len(texts)) / (1 + df)) + 1}  # fmt: skip
        rungs = {}
        for wn, w in weights.items():
            xw = x.multiply(w[None].astype(np.float32)).tocsr()
            if ds == "coco":
                rungs["bag", wn] = R36._dense_unit(xw)
            for vn, (row, vecs) in vec.items():
                m = np.zeros((len(words), vecs.shape[1]), dtype=np.float32)
                hit = np.array([row.get(t, -1) for t in words])
                m[hit >= 0] = vecs[hit[hit >= 0]]
                rungs[vn, wn] = R36._dense_unit(np.ascontiguousarray(xw @ m, dtype=np.float32))
        for key in R36.PREP.VISION:
            t, _ = RF.load_target(data, ds, key)
            for r, res in zip(rungs, RF.score_rungs(t, SC.TextRep([list(rungs.values())], "cuda"), 20), strict=True):
                with out_f.open("a") as fh:
                    fh.write(json.dumps({"dataset": ds, "set": c, "target": key, "vectors": r[0], "weights": r[1], **_cal(res)}) + "\n")
            del t
            torch.cuda.empty_cache()
        R36.log(f"weights: {ds} {c}, {len(rungs)} rungs")


def stage_triangle(a) -> None:
    """Where agreement is lost on COCO (n = 5000): two LLMs on one caption, two vision models on one
    image, one LLM on two people's captions of one image, two LLMs on two captions. Mutual kNN, the
    max over layer pairs (one LLM, two captions: the same layer), minus k / (n - 1)."""
    import itertools

    E39 = R36._module("exp039", R36.ROOT / "exp-039-coco-five-captions" / "extract.py")
    data = a.e1 / "data"
    _, caps = E39.captions(a.ann, a.e1.parent / "exp-034-coco-replication" / "d2.parquet")
    n = len(caps)

    def lists(layers):
        return torch.stack([SC.knn_indices(x.float().cuda(), 100, SC.TIE_SEED).short().cpu() for x in layers])

    def overlap(u, v, same_layer=False):
        """u [L1, n, 100], v [L2, n, 100] -> per k, the grid [L1, L2] (or its diagonal) minus chance."""
        u, v = u.long().cuda(), v.long().cuda()
        out = []
        for k in KS:
            g = []
            for i in range(len(u)):
                m = vision_member(u[i], k, n)
                js = [i] if same_layer else range(len(v))
                g.append([m.gather(1, v[j][:, :k]).float().mean().item() - k / (n - 1) for j in js])
            out.append(g)
        return out

    f_out = a.out / "triangle.jsonl"
    f_out.unlink(missing_ok=True)

    def put(kind, x, y, g, **kw):
        with f_out.open("a") as fh:
            fh.write(json.dumps({"kind": kind, "a": x, "b": y, "knn10": max(map(max, g[0])), "knn100": max(map(max, g[1])), **kw}) + "\n")

    vis = {key: lists(RF.load_target(data, "coco", key)[1]) for key in R36.PREP.VISION}
    for x, y in itertools.combinations(vis, 2):
        put("image-image", x, y, overlap(vis[x], vis[y]))
    vec = RF.load_vectors(a.exp029)
    idf = RF.wikitext_idf(RF.vocabulary([c for cs in caps for c in cs]), a.out / "df_five.json")
    f = [RF.rung_features([cs[j] for cs in caps], idf, vec) for j in range(5)]
    for r in ("counts", "tfidf_wt", "glove_wt", "wiki300_wt", "web300_wt"):
        ls = [lists([R36._dense_unit(q[r])]) for q in f]
        for i, j in itertools.combinations(range(5), 2):
            put("two captions, one reader", r, r, overlap(ls[i], ls[j], True), captions=[i, j])
    first, second = {}, {}
    for repo in R36.CORE_LLMS:
        t0 = time.time()
        d = a.activations / repo.replace("/", "__") / "coco_eval_5captions"
        ls = [lists(torch.load(d / f"features_c{j}.pt", map_location="cpu").unbind(1)) for j in range(5)]
        first[repo], second[repo] = ls[0], ls[1]
        for i, j in itertools.combinations(range(5), 2):
            put("two captions, one reader", repo, repo, overlap(ls[i], ls[j], True), captions=[i, j])
        for key, v in vis.items():
            put("image-caption", repo, key, overlap(ls[0], v))
        R36.log(f"triangle: {repo}, {time.time() - t0:.0f}s")
    for x, y in itertools.combinations(R36.CORE_LLMS, 2):
        put("one caption, two LLMs", x, y, overlap(first[x], first[y]))
        put("two captions, two LLMs", x, y, overlap(first[x], second[y]))
    R36.log("triangle: done")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["weighted", "disjoint", "order", "five", "weights", "triangle"])
    p.add_argument("--e1", type=Path, required=True, help="the E1 (exp-036) run folder")
    p.add_argument("--exp029", type=Path)
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ann", type=Path, help="COCO captions_val2017.json (five)")
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--batch", type=int, default=5, help="LLMs scored together")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    {"weighted": stage_weighted, "disjoint": stage_disjoint, "order": stage_order, "five": stage_five, "weights": stage_weights, "triangle": stage_triangle}[a.stage](a)


if __name__ == "__main__":
    main()
