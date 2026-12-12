"""exp-042: COCO's five captions per image as five caption sets, the human counterpart of exp-033's
P1 / P2 (paraphrase) comparison. Saved features only (exp-039 LLM features, E1 vision features):
no forward passes.

A. COCO-5k (E1's image order), captions c1..c5 = the first five by annotation id. The order is
   arbitrary, so the five sets are exchangeable: five independent describers of the same images.
   - Each caption set against DINOv2-g and CLIP-H on its own: A(c_j), calibrated mutual 10-NN and
     linear CKA. Cell per representation: (text layer, ViT layer) with the best mean over the five
     sets (exp-033's rule: symmetric in the sets). Paired bootstrap over images, 1000 resamples,
     all ten contrasts c_i - c_j.
   - Text-text, no ViT: c_i in representation a against c_j in representation b, every pair
     (same caption across LLMs = what models share; another caption = what describers share).
     LLM layer: its mutual 10-NN cell against DINOv2.
B. The SugarCrepe++ images of exp-033 (all in COCO-5k). Their P1 is one of the image's five COCO
   captions, sometimes de-gendered or lightly edited by SugarCrepe; C = that COCO caption, O1..O4 =
   the other four. On the same images and exp-033's cells: A(P1), A(P2) (Mistral paraphrase),
   A(C), A(O_j); contrasts P1 - P2, C - O (O = mean over the four), P2 - O, P1 - C. Text-text in one
   representation: P1~P2 against C~O_j and O_i~O_j. So the paraphrase is set against an
   independent human description at the same n.

Representations: word counts, GloVe 6B (count x WikiText-103 IDF; and count-weighted mean), the ten
core LLMs (B: exp-033's five). Lexical features are computed locally by the `lex` stage (nothing
fitted on the captions) and read by `run`. Measures and bootstrap: exp-033 `clarify.py`'s.

    uv run python experiments/exp-042-five-describers/five.py lex --d2 results/exp-034-coco-replication/d2.parquet \\
        --exp033 results/exp-033-meaning-reorder --out results/exp-042-five-describers
    python experiments/exp-042-five-describers/five.py run --act /workspace/activations \\
        --vision-index <E1>/data/vision_index.json --d2 .. --exp033 .. --out ..
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORE = {
    "bigscience/bloomz-1b7": "BLOOMZ-1b7",
    "bigscience/bloomz-7b1": "BLOOMZ-7b1",
    "openlm-research/open_llama_3b": "OpenLLaMA-3B",
    "openlm-research/open_llama_7b": "OpenLLaMA-7B",
    "unsloth/Llama-3.2-3B": "Llama-3.2-3B",
    "NousResearch/Meta-Llama-3.1-8B": "Llama-3.1-8B",
    "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B",
    "Qwen/Qwen2.5-7B": "Qwen2.5-7B",
    "unsloth/gemma-2-2b": "Gemma-2-2B",
    "unsloth/gemma-2-9b": "Gemma-2-9B",
}
EXP033 = ("openlm-research/open_llama_7b", "bigscience/bloomz-7b1", "NousResearch/Meta-Llama-3.1-8B",
          "Qwen/Qwen2.5-7B", "unsloth/gemma-2-9b")  # fmt: skip
LEX = {
    "counts": "word counts",
    "glove_wt": "GloVe (count x WikiText IDF)",
    "glove_mean": "GloVe (count-weighted mean)",
}
NAMES = {**LEX, **CORE}
VIS = {"dino": "dinov2g", "clip": "cliph"}  # exp-033 key -> E1 vision key
SETS = ("swap_exact", "swap", "replace_rel", "replace_att", "replace_obj")
MEASURES = ("k10", "cka")
N_CAP = 5


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CL = _module(
    "exp033_clarify", ROOT / "exp-033-meaning-reorder" / "clarify.py"
)  # measures, bootstrap


def log(t0: float, msg: str) -> None:
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def coco_captions(d2: Path) -> tuple[list[str], list[list[str]]]:
    import pandas as pd

    d = pd.read_parquet(d2)
    cols = ["caption"] + [f"caption_{j}" for j in range(2, N_CAP + 1)]
    return list(d["file"]), [[" ".join(str(r[c]).split()) for c in cols] for _, r in d.iterrows()]


def source_caption(p1: str, caps: list[str]) -> tuple[int, float]:
    """Which of the image's five COCO captions SugarCrepe's P1 was made from, and the match ratio."""
    p = " ".join(p1.split())
    if p in caps:
        return caps.index(p), 1.0
    r = [difflib.SequenceMatcher(None, p.lower(), c.lower()).ratio() for c in caps]
    return int(np.argmax(r)), float(max(r))


# ---------------------------------------------------------------- lex (local)


def stage_lex(a) -> None:
    from sklearn.feature_extraction.text import CountVectorizer

    RF = _module("exp036_run_fixed", ROOT / "exp-036-regime-ladder" / "run_fixed.py")
    R29 = _module("exp029_run", ROOT / "exp-029-ood-word-vectors" / "run.py")
    files, caps = coco_captions(a.d2)
    sets = json.loads((a.exp033 / "items.json").read_text(encoding="utf-8"))
    sc_texts = [x[c] for its in sets.values() for x in its for c in ("P1", "P2")]
    vocab = RF.vocabulary([c for cs in caps for c in cs], sc_texts)
    a.out.mkdir(parents=True, exist_ok=True)
    idf = RF.wikitext_idf(vocab, a.out / "wikitext103_df.json")
    gv, ge = R29.load_glove()
    row = {}
    for i, w in enumerate(gv[1:]):
        row.setdefault(str(w), i)
    vecs = np.asarray(ge[1:], dtype=np.float32)
    gm = np.zeros((len(vocab), vecs.shape[1]), dtype=np.float32)
    hit = np.array([row.get(t, -1) for t in vocab])
    gm[hit >= 0] = vecs[hit[hit >= 0]]
    w = np.array([idf[t] for t in vocab], dtype=np.float32)
    cv = CountVectorizer(
        lowercase=True, vocabulary=vocab, dtype=np.float32
    )  # one column order for all

    def feats(texts: list[str]) -> dict:
        x = cv.transform(texts)
        dense = {"glove_wt": (x.multiply(w[None]) @ gm), "glove_mean": x @ gm}
        out = {
            r: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for r, v in dense.items()
        }
        out["counts"] = torch.sparse_coo_tensor(
            np.vstack(x.nonzero()), torch.from_numpy(x.data.astype(np.float32)), x.shape
        )
        return out

    coco = [feats([cs[j] for cs in caps]) for j in range(N_CAP)]
    pos = {f.split("/")[-1]: i for i, f in enumerate(files)}
    sc, src = {}, {}
    for s in SETS:
        sc[s] = {c: feats([x[c] for x in sets[s]]) for c in ("P1", "P2")}
        src[s] = [
            (pos[x["filename"]], *source_caption(x["P1"], caps[pos[x["filename"]]]))
            for x in sets[s]
        ]
        q = np.array([m for _, _, m in src[s]])
        print(f"{s}: n = {len(q)}, P1 = a COCO caption exactly {int((q == 1).sum())}, edited {int((q < 1).sum())}, "
              f"lowest match ratio {q.min():.2f}")  # fmt: skip
        assert q.min() > 0.5, s  # SugarCrepe truncates or de-genders some; lowest 0.53
    torch.save({"vocab": vocab, "files": files, "coco": coco, "sc": sc, "src": src,
                "glove_coverage": float((hit >= 0).mean())}, a.out / "lex.pt")  # fmt: skip
    print(f"lex.pt: {len(vocab)} words, GloVe coverage {float((hit >= 0).mean()):.3f}")


# ---------------------------------------------------------------- run (pod)


def unit(x: torch.Tensor, dev: str) -> torch.Tensor:
    x = x.to(dev)
    x = x.to_dense() if x.is_sparse else x
    return torch.nn.functional.normalize(x.float(), dim=-1)


def gram(x: torch.Tensor, dev: str) -> torch.Tensor:
    x = unit(x, dev)
    return x @ x.T


def boot_values(m: str, vg: torch.Tensor, tgs: dict, resamples: list) -> dict:
    """Each condition's score against one ViT layer on every resample (resample 0 = all images)."""
    vals = {c: np.zeros(len(resamples)) for c in tgs}
    for b, r in enumerate(resamples):
        if m == "k10":
            v = CL.knn_r(vg, r)
            for c, g in tgs.items():
                vals[c][b] = CL.mknn(CL.knn_r(g, r), v)
        else:
            v = CL.cgram(vg, r)
            for c, g in tgs.items():
                vals[c][b] = CL.cka(CL.cgram(g, r), v)
    return vals


def stage_run(a) -> None:
    dev = "cuda"
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    P2m = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    M16 = P2m.P1.M16
    lex = torch.load(a.out / "lex.pt", weights_only=False)
    files, _ = coco_captions(a.d2)
    assert lex["files"] == files
    n = len(files) if not a.limit else a.limit
    llms = [r for r in CORE if r in a.llms.split(",")] if a.llms else list(CORE)
    out_f = a.out / "five.json"
    res = (
        json.loads(out_f.read_text())
        if out_f.exists()
        else {
            "A_vision": [],
            "A_grid": {},
            "A_text": [],
            "B_vision": [],
            "B_text": [],
            "checks": {},
        }
    )
    done_a = {r["rung"] for r in res["A_vision"]}
    done_b = {r["rung"] for r in res["B_vision"]}
    bv_f = a.out / "A_boot_values.pt"
    bootv = (
        torch.load(bv_f, weights_only=False) if bv_f.exists() else {}
    )  # (rung, ViT, measure) -> caption -> draws

    def save() -> None:
        out_f.write_text(json.dumps(res, indent=1))
        torch.save(bootv, bv_f)

    # ---- A: vision, COCO-5k
    index = json.loads(a.vision_index.read_text())
    vis = {}
    for t, key in VIS.items():
        path = Path(index[f"{key}/coco_eval"])
        obj = torch.load(path, weights_only=False, map_location="cpu")
        if "files" in obj:
            vf = [str(f).split("/")[-1] for f in obj["files"]]
            assert vf == files, f"{key}: vision order differs from d2"
            res["checks"][f"{key}_order"] = "files equal d2"
        layers, names = M16.prepared_layers(path)
        layers, names = layers[:7], names[:7]
        grams = [gram(x[:n], dev) for x in layers]
        full = torch.arange(n, device=dev)
        vis[t] = {"names": names, "gram": grams, "knn": [CL.knn_r(g, full) for g in grams],
                  "cg": [CL.cgram(g, full).float() for g in grams]}  # fmt: skip
        log(t0, f"vision {key}: {len(names)} layers {names}, n = {n}")
    full = torch.arange(n, device=dev)
    gen = torch.Generator().manual_seed(0)
    resamples = [full] + [torch.randint(0, n, (n,), generator=gen).to(dev) for _ in range(a.boot)]

    text_knn, text_cg = (
        {},
        {},
    )  # (rung, caption j) -> full-sample neighbours / centred Gram (fp32) at the text-text layer

    def grid_and_boot(rung: str, getter, n_layers: int) -> None:
        """getter(j, l) -> [n, d] features of caption j at layer l."""
        g = np.zeros((N_CAP, n_layers, 2, 7, 2))  # caption, layer, ViT, ViT layer, measure
        for li in range(n_layers):
            for j in range(N_CAP):
                tg = gram(getter(j, li), dev)
                kn, cg = CL.knn_r(tg, full), CL.cgram(tg, full)
                for ti, t in enumerate(VIS):
                    for vi in range(7):
                        g[j, li, ti, vi, 0] = CL.mknn(kn, vis[t]["knn"][vi])
                        g[j, li, ti, vi, 1] = float((cg * vis[t]["cg"][vi].double()).sum()) - float(
                            cg.trace()
                        ) * float(vis[t]["cg"][vi].trace()) / (n - 1)
                del tg, cg
        res["A_grid"][rung] = g.tolist()
        mean = g.mean(0)
        tt_layer = None
        for ti, t in enumerate(VIS):
            for mi, m in enumerate(MEASURES):
                li, vi = np.unravel_index(np.argmax(mean[:, ti, :, mi]), mean[:, ti, :, mi].shape)
                li, vi = int(li), int(vi)
                if t == "dino" and m == "k10":
                    tt_layer = li
                tgs = {f"c{j + 1}": gram(getter(j, li), dev) for j in range(N_CAP)}
                vals = boot_values(m, vis[t]["gram"][vi], tgs, resamples)
                del tgs
                rec = {"rung": rung, "target": t, "measure": m, "n": n, "text_layer": li, "vit_layer": vis[t]["names"][vi],
                       "value": {c: float(v[0]) for c, v in vals.items()},
                       "mean": float(np.mean([v[0] for v in vals.values()]))}  # fmt: skip
                bootv[rung, t, m] = vals
                for x, y in itertools.combinations(vals, 2):
                    rec[f"{x}-{y}"] = CL.contrast(vals[x], vals[y])
                res["A_vision"].append(rec)
        for j in range(N_CAP):
            tg = gram(getter(j, tt_layer), dev)
            text_knn[rung, j] = CL.knn_r(tg, full)
            text_cg[rung, j] = CL.cgram(tg, full).float()
            del tg
        res["checks"][f"text_text_layer/{rung}"] = tt_layer

    def text_text(new: str) -> None:
        """Every pair involving `new` (and its own caption pairs) against all representations so far."""
        reps = sorted({r for r, _ in text_knn}, key=list(NAMES).index)
        for rb in reps:
            for i in range(N_CAP):
                for j in range(N_CAP):
                    if rb == new and j <= i:
                        continue
                    ka, kb = text_knn[new, i], text_knn[rb, j]
                    ca, cb = text_cg[new, i], text_cg[rb, j]
                    ck = float((ca.double() * cb.double()).sum()) - float(ca.trace()) * float(
                        cb.trace()
                    ) / (n - 1)
                    res["A_text"].append(
                        {"a": new, "i": i, "b": rb, "j": j, "k10": CL.mknn(ka, kb), "cka": ck}
                    )

    # lexical rungs
    for r in LEX:
        if r in done_a:
            continue
        grid_and_boot(
            r,
            lambda j, li, r=r: (
                lex["coco"][j][r].to_dense()[:n]
                if lex["coco"][j][r].is_sparse
                else lex["coco"][j][r][:n]
            ),
            1,
        )
        text_text(r)
        save()
        log(t0, f"A: {r}")
    # B: SugarCrepe++ images (needs exp-033 cells and features)
    sets = json.loads((a.exp033 / "items.json").read_text(encoding="utf-8"))
    cells = {(r["set"], r["rung"], r["target"], r["measure"]): r
             for r in json.loads((a.exp033 / "clarify.json").read_text())["vision"] if r["tag"] == "full"}  # fmt: skip
    vit033 = {}
    for t in VIS:
        obj = torch.load(a.exp033 / "vit" / f"{t}.pt", weights_only=False)
        layers, names = M16.prepared_layers(a.exp033 / "vit" / f"{t}.pt")
        vit033[t] = (layers, names, {f: i for i, f in enumerate(obj["files"])})

    def part_b(rung: str, p_feats, coco_get) -> None:
        """p_feats(s, cond, layer) -> [n_s, d] for P1 / P2; coco_get(j, layer) -> [5000, d] for COCO caption j."""
        for s in SETS:
            items = sets[s]
            ns = len(items)
            src = lex["src"][s]
            rows = torch.as_tensor([p for p, _, _ in src])
            g = torch.Generator().manual_seed(0)
            rs = [torch.arange(ns)] + [
                torch.randint(0, ns, (ns,), generator=g) for _ in range(a.boot)
            ]
            rs = [r.to(dev) for r in rs]
            others = [[j for j in range(N_CAP) if j != jc] for _, jc, _ in src]
            tt = {}
            for t in VIS:
                layers, vnames, vpos = vit033[t]
                vidx = torch.as_tensor([vpos[x["filename"]] for x in items])
                for m in MEASURES:
                    c = cells[(s, rung, t, m)]
                    li, vi = c["text_layer"], vnames.index(c["vit_layer"])
                    coco = [coco_get(j, li)[rows] for j in range(N_CAP)]
                    conds = {"P1": p_feats(s, "P1", li), "P2": p_feats(s, "P2", li),
                             "C": torch.stack([coco[jc][k] for k, (_, jc, _) in enumerate(src)])}  # fmt: skip
                    for o in range(4):
                        conds[f"O{o + 1}"] = torch.stack([coco[others[k][o]][k] for k in range(ns)])
                    tgs = {k: gram(v, dev) for k, v in conds.items()}
                    vals = boot_values(m, gram(layers[vi][vidx], dev), tgs, rs)
                    vals["O"] = np.mean([vals[f"O{o + 1}"] for o in range(4)], axis=0)
                    rec = {"set": s, "n": ns, "rung": rung, "target": t, "measure": m, "text_layer": li,
                           "vit_layer": vnames[vi], "value": {k: float(v[0]) for k, v in vals.items()},
                           "check_vs_clarify": max(abs(float(vals[k][0]) - c["value"][k]) for k in ("P1", "P2"))}  # fmt: skip
                    for x, y in (("P1", "P2"), ("C", "O"), ("P2", "O"), ("P1", "C"), ("P1", "O")):
                        rec[f"{x}-{y}"] = CL.contrast(vals[x], vals[y])
                    res["B_vision"].append(rec)
                    if t == "dino" and m == "k10":
                        tt = tgs
                    del tgs
            # text-text inside this representation, at its DINOv2 k10 cell
            fullb = torch.arange(ns, device=dev)
            kn = {k: CL.knn_r(v, fullb) for k, v in tt.items()}
            cg = {k: CL.cgram(v, fullb) for k, v in tt.items()}
            os_ = [f"O{o + 1}" for o in range(4)]
            pairs = {"P1~P2": [("P1", "P2")], "P1~C": [("P1", "C")], "C~O": [("C", o) for o in os_],
                     "P1~O": [("P1", o) for o in os_], "P2~O": [("P2", o) for o in os_], "P2~C": [("P2", "C")],
                     "O~O": list(itertools.combinations(os_, 2))}  # fmt: skip
            rec = {"set": s, "rung": rung, "n": ns}
            for name, ps in pairs.items():
                rec[name] = {"k10": float(np.mean([CL.mknn(kn[x], kn[y]) for x, y in ps])),
                             "cka": float(np.mean([CL.cka(cg[x], cg[y]) for x, y in ps]))}  # fmt: skip
            res["B_text"].append(rec)
            del tt, kn, cg

    if "B:lex" not in res["checks"]:
        for r in LEX:
            dense = [
                lex["coco"][j][r].to_dense() if lex["coco"][j][r].is_sparse else lex["coco"][j][r]
                for j in range(N_CAP)
            ]
            sc = {
                s: {
                    c: (
                        lex["sc"][s][c][r].to_dense()
                        if lex["sc"][s][c][r].is_sparse
                        else lex["sc"][s][c][r]
                    )
                    for c in ("P1", "P2")
                }
                for s in SETS
            }
            part_b(r, lambda s, c, li, sc=sc: sc[s][c], lambda j, li, dense=dense: dense[j])
        res["checks"]["B:lex"] = True
        save()
        log(t0, "B: lexical")

    # LLMs
    for repo in llms:
        if repo in done_a and (repo not in EXP033 or repo in done_b):
            continue
        d = a.act / repo.replace("/", "__") / "coco_eval_5captions"
        meta = json.loads((d / "meta.json").read_text())
        assert meta["image_ids"] == [int(Path(f).stem) for f in files], (
            f"{repo}: image order differs from d2"
        )
        x = [
            torch.load(d / f"features_c{j}.pt", map_location="cpu") for j in range(N_CAP)
        ]  # [5000, L, d] fp16
        L = x[0].shape[1]
        log(t0, f"{repo}: loaded, L = {L}, d = {x[0].shape[2]}")
        if repo not in done_a:
            grid_and_boot(repo, lambda j, li, x=x: x[j][:n, li], L)
            text_text(repo)
            save()
            log(t0, f"A: {repo}")
        if repo in EXP033 and repo not in done_b:
            f33 = {
                s: torch.load(
                    a.exp033 / "feats" / f"{repo.replace('/', '__')}__{s}.pt", weights_only=False
                )
                for s in SETS
            }
            for s in SETS:
                assert f33[s]["ids"] == [y["id"] for y in sets[s]] and f33[s]["files"] == [
                    y["filename"] for y in sets[s]
                ]
            part_b(repo, lambda s, c, li, f33=f33: f33[s][c][li], lambda j, li, x=x: x[j][:, li])
            # the same caption from the two extractions (exp-033 P1 vs exp-039 C, where identical text)
            sim = []
            for s in SETS:
                li = cells[(s, repo, "dino", "k10")]["text_layer"]
                ex = [k for k, (_, _, q) in enumerate(lex["src"][s]) if q == 1.0]
                p = unit(f33[s]["P1"][li][ex], "cpu")
                c = unit(
                    torch.stack(
                        [
                            x[jc][pos, li]
                            for k, (pos, jc, _) in enumerate(lex["src"][s])
                            if k in set(ex)
                        ]
                    ),
                    "cpu",
                )
                sim.append(float((p * c).sum(-1).min()))
            res["checks"][f"B:min_cos_P1_exp033_vs_exp039/{repo}"] = min(sim)
            del f33
            save()
            log(t0, f"B: {repo}")
        del x
    save()
    log(t0, "done")


# ---------------------------------------------------------------- report (local)


def _f(c: dict) -> str:
    return CL.fmt_ci(c)


def stage_report(a) -> None:
    res = json.loads((a.out / "five.json").read_text())
    nm = {**NAMES, **{r: NAMES[r] for r in NAMES}}
    caps = [f"c{j + 1}" for j in range(N_CAP)]
    L = ["# exp-042: five COCO describers vs exp-033's paraphrase", "",
         "Saved features only. Calibrated scores (mutual 10-NN minus k/(n-1); linear CKA minus its exact null). "
         "Contrasts: estimate [estimate +/- 1.96 paired-bootstrap SE, 1000 resamples over images]; * = interval excludes 0.", ""]  # fmt: skip
    L += ["## Checks", "", "```", json.dumps(res["checks"], indent=1), "```", ""]
    # ---- A vision
    for t in VIS:
        for m in MEASURES:
            rows = [r for r in res["A_vision"] if r["target"] == t and r["measure"] == m]
            if not rows:
                continue
            L += [f"## A. COCO-5k, each caption set vs {VIS[t]}, {'mutual 10-NN' if m == 'k10' else 'linear CKA'} (n = {rows[0]['n']})", "",
                  "| representation | cell (text, ViT) | " + " | ".join(f"A({c})" for c in caps) + " | mean | max - min | pairs with CI excl. 0 | largest pair |",
                  "|---|---|" + "---|" * (N_CAP + 4)]  # fmt: skip
            for r in rows:
                v = r["value"]
                pairs = {k: r[k] for k in r if k.count("-") == 1 and k.startswith("c")}
                sig = sum(1 for c in pairs.values() if c["ci"][0] > 0 or c["ci"][1] < 0)
                big = max(pairs, key=lambda k: abs(pairs[k]["est"]))
                L.append(f"| {nm[r['rung']]} | {r['text_layer']}, {r['vit_layer']} | " + " | ".join(f"{v[c]:.3f}" for c in caps)
                         + f" | {r['mean']:.3f} | {max(v.values()) - min(v.values()):.3f} | {sig}/10 | {big} {_f(pairs[big])} |")  # fmt: skip
            L.append("")
    # ---- A text-text
    T = res["A_text"]
    reps = [r for r in NAMES if any(x["a"] == r for x in T)]
    for m in MEASURES:
        L += [f"## A. Text-text on COCO-5k, {'mutual 10-NN' if m == 'k10' else 'linear CKA'} (no ViT)", "",
              "Same caption, two representations: mean over the five captions of c_i(a)~c_i(b). Two describers: mean over "
              "the 20 ordered pairs i != j of c_i(a)~c_j(b) (diagonal: one representation, the 10 pairs). "
              "Upper triangle: same caption; lower triangle and diagonal (bold): two describers.", "",
              "| a \\ b | " + " | ".join(nm[r] for r in reps) + " |", "|---" * (len(reps) + 1) + "|"]  # fmt: skip

        def cell(ra, rb, same, m=m):
            v = [
                x[m]
                for x in T
                if {x["a"], x["b"]} == {ra, rb}
                and (x["a"] != x["b"] or ra == rb)
                and ((x["i"] == x["j"]) == same)
            ]
            return float(np.mean(v)) if v else float("nan")

        for i, ra in enumerate(reps):
            cells = []
            for j, rb in enumerate(reps):
                cells.append(
                    f"{cell(ra, rb, j > i):.3f}" if j != i else f"**{cell(ra, rb, False):.3f}**"
                )
            L.append(f"| {nm[ra]} | " + " | ".join(cells) + " |")
        L.append("")
        llm = [r for r in reps if r in CORE]
        same = [cell(x, y, True) for x, y in itertools.combinations(llm, 2)]
        cross = [cell(x, y, False) for x, y in itertools.combinations(llm, 2)]
        own = [cell(x, x, False) for x in llm]
        L += [] if len(llm) < 2 else [f"LLMs ({len(llm)}): same caption across LLMs {np.mean(same):.3f} [{min(same):.3f}, {max(same):.3f}]; "
              f"two describers, one LLM {np.mean(own):.3f} [{min(own):.3f}, {max(own):.3f}]; "
              f"two describers, two LLMs {np.mean(cross):.3f} [{min(cross):.3f}, {max(cross):.3f}].", ""]  # fmt: skip
    # ---- B
    for s in SETS:
        for m in MEASURES:
            rows = [r for r in res["B_vision"] if r["set"] == s and r["measure"] == m]
            if not rows:
                continue
            L += [f"## B. {s} (n = {rows[0]['n']}), {'mutual 10-NN' if m == 'k10' else 'linear CKA'}: P2 against other human captions", "",
                  "C = the COCO caption SugarCrepe's P1 was made from; O = mean of the image's other four COCO captions.", "",
                  "| representation | ViT | A(P1) | A(P2) | A(C) | A(O) | O1..O4 | P1 - P2 | C - O | P2 - O | P1 - C |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for r in rows:
                v = r["value"]
                L.append(f"| {nm[r['rung']]} | {r['target']} | {v['P1']:.3f} | {v['P2']:.3f} | {v['C']:.3f} | {v['O']:.3f} | "
                         + " ".join(f"{v[f'O{o}']:.3f}" for o in range(1, 5))
                         + f" | {_f(r['P1-P2'])} | {_f(r['C-O'])} | {_f(r['P2-O'])} | {_f(r['P1-C'])} |")  # fmt: skip
            L.append("")
        tt = [r for r in res["B_text"] if r["set"] == s]
        if tt:
            for m in MEASURES:
                L += [f"### B. {s}, text-text inside one representation, {'mutual 10-NN' if m == 'k10' else 'linear CKA'}", "",
                      "| representation | P1~C | P1~P2 | P2~C | C~O | P1~O | P2~O | O~O |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
                for r in tt:
                    L.append(
                        f"| {nm[r['rung']]} | "
                        + " | ".join(
                            f"{r[k][m]:.3f}"
                            for k in ("P1~C", "P1~P2", "P2~C", "C~O", "P1~O", "P2~O", "O~O")
                        )
                        + " |"
                    )
                L.append("")
    chk = [r["check_vs_clarify"] for r in res["B_vision"]]
    L += [
        f"B check: A(P1), A(P2) vs clarify.json, largest |difference| {max(chk):.5f} over {len(chk)} cells.",
        "",
    ]
    (a.out / "five.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {a.out / 'five.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["lex", "run", "report"])
    p.add_argument("--d2", type=Path)
    p.add_argument("--exp033", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--act", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--vision-index", type=Path)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument(
        "--limit", type=int, default=0, help="Part A on the first n images only (smoke test)"
    )
    p.add_argument("--llms", default="")
    a = p.parse_args()
    {"lex": stage_lex, "run": stage_run, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
