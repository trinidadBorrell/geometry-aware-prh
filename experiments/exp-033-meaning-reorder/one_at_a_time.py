"""exp-033 check: does the paraphrase cost come from the captions, or from rewriting all of them at once?

The published contrasts replace every caption of the set, so a paraphrase P2 searches its neighbours
among other paraphrases by the same LLM. Here only caption i is replaced and its neighbours are
searched among the other images' original captions P1. Same features, layer pairs and images.
Also: how often P2's neighbours are P2 when P1 and P2 captions are pooled (0.5 = no clustering),
and how often an image's similarity profile matches the true caption better than the false one.

Interval for the mean of five LLMs: t(4 df), sqrt((1.5 x mean image SE)^2 + SE over LLMs^2).
Exploratory: designed after all results of this experiment were known.

    uv run python experiments/exp-033-meaning-reorder/one_at_a_time.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "results/exp-033-meaning-reorder"
LLMS = ["openlm-research/open_llama_7b", "bigscience/bloomz-7b1", "NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-7B", "unsloth/gemma-2-9b"]
SETS = ("swap_exact", "swap", "replace_att", "replace_rel", "replace_obj")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def unit(x):
    return torch.nn.functional.normalize(x.float(), dim=-1)


def knn(s, k=10):
    s = s.clone()
    s.fill_diagonal_(-9)
    return s.topk(k, 1).indices


def overlap(a, b):
    return (a[:, :, None] == b[:, None, :]).any(-1).float().mean(1).numpy()


def profile(s):
    """Rows of a similarity matrix without the diagonal, centred and normalised."""
    s = s.clone()
    s.fill_diagonal_(float("nan"))
    s = torch.nan_to_num(s - torch.nanmean(s, 1, keepdim=True))
    return s / s.norm(dim=1, keepdim=True)


def clustering(a, b):
    """Share of b's 10 nearest captions that are b, among a and b pooled without the image's other caption."""
    n, z = len(a), torch.cat([a, b])
    s, i = z @ z.T, torch.arange(len(a))
    s[i, i + n] = s[i + n, i] = -9
    return float((knn(s)[n:] >= n).float().mean())


def interval(d):
    """d: [LLMs, images]."""
    e = d.mean(1)
    se = np.hypot(1.5 * (d.std(1, ddof=1) / np.sqrt(d.shape[1])).mean(), e.std(ddof=1) / np.sqrt(len(e)))
    return {"mean": float(e.mean()), "lo": float(e.mean() - 2.776 * se), "hi": float(e.mean() + 2.776 * se), "per_llm": e.round(4).tolist()}


def main():
    torch.set_num_threads(4)
    m16 = module("exp022_phase2", ROOT / "exp-022-lexical-validation/phase2.py").P1.M16
    r29 = module("exp029_run", ROOT / "exp-029-ood-word-vectors/run.py")
    sets = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    boot = {(r["set"], r["rung"], r["target"]): r for r in map(json.loads, (OUT / "bootstrap.jsonl").read_text().splitlines()) if r["measure"] == "k10"}
    clar = {(r["set"], r["rung"], r["target"]): r for r in json.loads((OUT / "clarify.json").read_text())["vision"] if r["tag"] == "full" and r["measure"] == "k10"}
    gv, ge = r29.load_glove()
    row = {}
    for i, w in enumerate(gv[1:]):
        row.setdefault(str(w), i)
    cv = CountVectorizer().fit([x[c] for s in sets.values() for x in s for c in ("P1", "P2", "N")])
    words = cv.get_feature_names_out()
    W = np.stack([ge[1 + row[w]] if w in row else np.zeros(ge.shape[1]) for w in words]).astype(np.float32)
    res = {}
    for s in SETS:
        items = sets[s]
        for t in ("dino", "clip"):
            layers, names = m16.prepared_layers(OUT / "vit" / f"{t}.pt")
            files = {f: i for i, f in enumerate(torch.load(OUT / "vit" / f"{t}.pt", weights_only=False)["files"])}
            ix = torch.as_tensor([files[x["filename"]] for x in items])
            G = {"all": {}, "one": {}}
            prof, clus = [], []
            for rep in ["glove_mean", *LLMS]:
                b = (clar if rep == "glove_mean" else boot)[s, rep, t]
                y = unit(layers[names.index(b["vit_layer"])][ix])
                ky = knn(y @ y.T)
                if rep == "glove_mean":
                    X = {c: unit(torch.from_numpy(np.asarray(cv.transform([x[c] for x in items]) @ W))) for c in ("P1", "P2", "N")}
                else:
                    f = torch.load(OUT / "feats" / f"{rep.replace('/', '__')}__{s}.pt", weights_only=False)
                    assert f["ids"] == [x["id"] for x in items]
                    X = {c: unit(f[c][b["text_layer"]]) for c in ("P1", "P2", "N")}
                    p = {c: (profile(X[c] @ X["P1"].T) * profile(y @ y.T)).sum(1) for c in X}
                    prof.append([float((p["P1"] > p["N"]).float().mean()), float((p["P2"] > p["N"]).float().mean())])
                    clus.append([clustering(X["P1"], X["P2"]), clustering(X["P1"], X["N"])])
                m = {"all": {c: overlap(knn(X[c] @ X[c].T), ky) for c in X}, "one": {c: overlap(knn(X[c] @ X["P1"].T), ky) for c in X}}
                assert abs((m["all"]["P1"] - m["all"]["P2"]).mean() - b["P1-P2"]["est"]) < 1e-3, (s, rep, t)
                for d in G:
                    G[d][rep] = {"P1-P2": m[d]["P1"] - m[d]["P2"], "P1-N": m[d]["P1"] - m[d]["N"], "P2-N": m[d]["P2"] - m[d]["N"]}
            out = {"n": len(items), "prefers_true_over_false": np.mean([q[0] for q in prof]), "prefers_paraphrase_over_false": np.mean([q[1] for q in prof]),
                   "P2_among_P2": np.mean([q[0] for q in clus]), "N_among_N": np.mean([q[1] for q in clus])}  # fmt: skip
            for c in ("P1-P2", "P1-N", "P2-N"):
                a, o = (np.stack([G[d][r][c] for r in LLMS]) for d in ("all", "one"))
                out[c] = {"all": interval(a), "one": interval(o), "change": interval(o - a), "glove": [float(G[d]["glove_mean"][c].mean()) for d in ("all", "one")]}
            res[f"{s}|{t}"] = out
            print(f"{s} {t} " + " | ".join(f"{c} all {v['all']['mean']:+.3f} one {v['one']['mean']:+.3f} [{v['one']['lo']:+.3f}, {v['one']['hi']:+.3f}] change [{v['change']['lo']:+.3f}, {v['change']['hi']:+.3f}] GloVe {v['glove'][0]:+.3f} {v['glove'][1]:+.3f}" for c, v in out.items() if "-" in c)
                  + " | " + " ".join(f"{k} {v:.3f}" for k, v in out.items() if isinstance(v, float)))  # fmt: skip
    (OUT / "one_at_a_time.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
