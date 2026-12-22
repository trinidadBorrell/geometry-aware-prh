"""exp-047: contrasts, intervals and tables from run.py's scores. Rules: README.

    uv run python experiments/exp-047-objects-binding/analyze.py --dir results/exp-047-objects-binding
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location("exp045", ROOT / "exp-045-intervals/intervals.py")
I45 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(I45)

LLMS = ["bigscience/bloomz-1b7", "bigscience/bloomz-7b1", "openlm-research/open_llama_3b", "openlm-research/open_llama_7b", "unsloth/Llama-3.2-3B",
        "NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "unsloth/gemma-2-2b", "unsloth/gemma-2-9b"]  # fmt: skip
VEC = ["glove", "glove24", "fasttext", "wiki300", "web300"]
BASE = {"word counts": ["counts"], "TF-IDF": ["tfidf_wt"], "word vectors": [f"{v}_mean" for v in VEC], "word vectors, weighted": [f"{v}_wt" for v in VEC]}
VIS = ["dinov2g", "maeh", "ijepah", "augregl", "cliph"]
CATS = {"replace_obj": "object replaced", "replace_att": "attribute replaced", "replace_rel": "relation replaced", "swap_att": "attributes swapped", "swap_obj": "roles swapped"}
MASKS = ["nouns", "nouns_att", "nouns_rel", "no_nouns", "no_att", "no_rel"]


class Scores:
    def __init__(self, d: Path):
        self.z = {r: np.load(d / f"{r.replace('/', '__')}.npz") for r in [*LLMS, *[r for rs in BASE.values() for r in rs]]}
        self.m = {r: json.loads((d / f"{r.replace('/', '__')}.json").read_text()) for r in self.z}

    def a(self, r, vis, m, c):
        return self.z[r][f"A/{vis}/{m}/{c}"].astype(np.float64)

    def loss(self, r, vis, m, c):
        """Per item: score of the original caption minus that of the changed one."""
        x = np.mean([self.a(r, vis, m, f"O{j}") for j in range(4)], 0) if c == "O" else self.a(r, vis, m, c)
        return self.a(r, vis, m, "P1") - x


def per_image(x: np.ndarray, image: np.ndarray, use: np.ndarray, n: int) -> np.ndarray:
    """x: [..., items] -> [..., n images], items of an image averaged; NaN where the image has none."""
    use = use & np.isfinite(x.reshape(-1, x.shape[-1])).all(0)
    count = np.bincount(image[use], minlength=n)
    s = np.stack([np.bincount(image[use], weights=r[use], minlength=n) for r in x.reshape(-1, x.shape[-1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s / count).reshape(*x.shape[:-1], n)


def influence(v: np.ndarray) -> np.ndarray:
    """Per image, its part in the error of the mean over the images that have a value."""
    ok = np.isfinite(v)
    return np.where(ok, (np.nan_to_num(v) - np.nanmean(v)) / ok.sum(), 0.0)


def contrast(x: np.ndarray, y: np.ndarray | None = None) -> dict:
    """x, y: [LLMs, images] with NaN; mean over LLMs of mean(x) - mean(y), interval over images and families."""
    e = np.nanmean(x, 1) - (0 if y is None else np.nanmean(y, 1))
    f = influence(x.mean(0)) - (0 if y is None else influence(y.mean(0)))
    out = I45.interval(e, [I45.family(r) for r in LLMS], float(np.sqrt((f**2).sum())))
    return {**out, "images": int(np.isfinite(x[0]).sum()), "per_llm": e.round(4).tolist()}


def single(x: np.ndarray) -> dict:
    """One representation, [sets of vectors, images]: median over sets, image error (x 1.5) of the median set."""
    e = np.nanmean(x, 1)
    i = int(np.argsort(e)[len(e) // 2])
    se = 1.5 * np.sqrt((influence(x[i]) ** 2).sum())
    return {"mean": float(e[i]), "lo": float(e[i] - 1.96 * se), "hi": float(e[i] + 1.96 * se), "range": [float(e.min()), float(e.max())]}


def study_a(S: Scores, items: list[dict]) -> dict:
    image, cat = np.array([x["image"] for x in items]), np.array([x["cat"] for x in items])
    n, ok = image.max() + 1, ~np.array([x["identical"] for x in items])
    one, clean, same = (np.array(v) for v in ([x["n_changed"] == 1 for x in items], [x["clean"] for x in items], [x["same_words"] for x in items]))
    rep3 = np.isin(image, list(set.intersection(*[set(image[cat == c]) for c in ("replace_obj", "replace_att", "replace_rel")])))
    sub = {"all items": ok, "exactly the same words": ok & same, "one-word edits": ok & one, "only the expected word class": ok & clean,
           "one-word edits of the expected class": ok & clean & one, "images in all three replace sets": ok & rep3}  # fmt: skip
    get = lambda reps, v, m, c, use: per_image(np.stack([S.loss(r, v, m, c) for r in reps]), image, use, n)  # noqa: E731
    out = {"levels": {}, "loss": {}, "gap": {}, "minus_baseline": {}, "older": {}}
    for v in VIS:
        ref = {r: S.m[r]["A"][f"{v}/k10"] for r in S.m}
        out["levels"][v] = {"LLMs": float(np.mean([ref[r]["raw"] - ref[r]["chance"] for r in LLMS])), **{b: float(np.median([ref[r]["raw"] - ref[r]["chance"] for r in rs])) for b, rs in BASE.items()}}
        for m in ("k10", "k100", "pair"):
            for s, use in sub.items():
                if s != "all items" and (v != "dinov2g" or m == "k100"):
                    continue
                for ch in ("N", "D", "O"):
                    L = {c: get(LLMS, v, m, ch, use & (cat == c)) for c in CATS if np.isfinite(S.loss(LLMS[0], v, m, ch)[use & (cat == c)]).sum() > 30}
                    for c, x in L.items():
                        key = f"{v}|{m}|{s}|{ch}|{c}"
                        out["loss"][key] = {"LLMs": contrast(x)}
                        for b, rs in BASE.items():
                            y = get(rs, v, m, ch, use & (cat == c))
                            out["loss"][key][b] = single(y)
                            if s == "all items" and ch == "N":
                                w = y[np.argsort(np.nanmean(y, 1))[len(rs) // 2]]
                                out["minus_baseline"][f"{key}|{b}"] = contrast(x - w)
                    if ch != "O" and "replace_obj" in L:
                        for c in ("replace_att", "replace_rel"):
                            if c in L:
                                out["gap"][f"{v}|{m}|{s}|{ch}|replace_obj-{c}"] = contrast(L["replace_obj"], L[c])
        for c in CATS:
            d = np.stack([S.z[r][f"set/{v}/{c}/P1"].astype(float) - S.z[r][f"set/{v}/{c}/N"] for r in LLMS])
            out["older"][f"{v}|{c}"] = contrast(d)
    out["another_person"] = {g: contrast(get(rs, "dinov2g", "k10", "O", ok)) if g == "LLMs" else single(get(rs, "dinov2g", "k10", "O", ok)) for g, rs in {"LLMs": LLMS, **BASE}.items()}
    main = {"object - attribute": out["gap"]["dinov2g|k10|all items|N|replace_obj-replace_att"], "object - relation": out["gap"]["dinov2g|k10|all items|N|replace_obj-replace_rel"],
            "attribute swap": out["loss"]["dinov2g|k10|all items|N|swap_att"]["LLMs"], "role swap": out["loss"]["dinov2g|k10|all items|N|swap_obj"]["LLMs"]}  # fmt: skip
    h = I45.holm({k: x["p"] for k, x in main.items()})
    out["primary"] = {k: {**x, "p_holm": h[k]} for k, x in main.items()}
    return out


def agreed_words(five: list[list[str]]) -> tuple[np.ndarray, list[str]]:
    """[5, images, features]: per caption, how many different words of a class another describer also uses, how many only
    this one uses, and the number of words."""
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    P = {"objects": {"NOUN"}, "attributes": {"ADJ", "NUM"}, "verbs": {"VERB"}, "prepositions": {"ADP"}}
    docs = [list(nlp.pipe(c, batch_size=512)) for c in five]
    L = [[{k: {t.lemma_.lower() for t in d if t.pos_ in v} for k, v in P.items()} for d in c] for c in docs]
    X = np.zeros((5, len(five[0]), 2 * len(P) + 1))
    for j in range(5):
        for i in range(len(five[0])):
            for q, k in enumerate(P):
                rest = set().union(*[L[o][i][k] for o in range(5) if o != j])
                X[j, i, q], X[j, i, q + len(P)] = len(L[j][i][k] & rest), len(L[j][i][k] - rest)
            X[j, i, -1] = sum(t.is_alpha for t in docs[j][i])
    return X, [*[f"{k}, agreed" for k in P], *[f"{k}, own" for k in P], "words"]


def within(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y [5, n], X [5, n, p]: least squares within images. Coefficients and per-image influence [n, p]."""
    y, X = y - y.mean(0), X - X.mean(0)
    A = np.linalg.inv(np.einsum("jip,jiq->pq", X, X))
    b = A @ np.einsum("jip,ji->p", X, y)
    return b, np.einsum("jip,ji->ip", X, y - X @ b) @ A


def study_b(S: Scores, five: list[list[str]]) -> dict:
    X, names = agreed_words(five)
    out = {"mean_count": dict(zip(names, X.mean((0, 1)).round(3).tolist(), strict=True)), "coef": {}, "spread": {}}
    for v in VIS:
        Y = {r: S.z[r][f"B/{v}"].astype(float) / 10 for r in S.z}
        fits = {r: within(y, X) for r, y in Y.items()}
        b, f = (np.stack([fits[r][i] for r in LLMS]) for i in (0, 1))
        row = {}
        for q, k in enumerate(names):
            row[k] = {"LLMs": I45.interval(b[:, q], [I45.family(r) for r in LLMS], float(np.sqrt((f[:, :, q].mean(0) ** 2).sum())))}
            for base, rs in BASE.items():
                e = [fits[r][0][q] for r in rs]
                r = rs[int(np.argsort(e)[len(e) // 2])]
                se = 1.5 * np.sqrt((fits[r][1][:, q] ** 2).sum())
                row[k][base] = {"mean": float(np.median(e)), "lo": float(np.median(e) - 1.96 * se), "hi": float(np.median(e) + 1.96 * se)}
        out["coef"][v] = row
        d = {r: (y - y.mean(0)).ravel() for r, y in Y.items()}
        corr = lambda p, q, d=d: float(np.corrcoef(d[p], d[q])[0, 1])  # noqa: E731
        out["spread"][v] = {g: {"sd_within_image": float(np.median([Y[r].std(0, ddof=1).mean() for r in rs])), "sd_between_images": float(np.median([Y[r].mean(0).std(ddof=1) for r in rs])),
                                "set_means": [round(float(np.median([S.m[r]["B"][f"c{j}"][v]["raw"] - S.m[r]["B"][f"c{j}"][v]["null"] for r in rs])), 4) for j in range(1, 6)],
                                "agrees_with_LLMs": float(np.median([corr(r, q) for r in rs for q in LLMS if r != q]))} for g, rs in {"LLMs": LLMS, **BASE}.items()}  # fmt: skip
    return out


def study_c(S: Scores) -> dict:
    cal = lambda r, v, c: (lambda x: x["raw"] - x["null"])(S.m[r]["B"]["c1"][v] if c == "intact" else S.m[r]["C"][c][v])  # noqa: E731
    it = lambda r, v, c: S.z[r][f"C/{v}/{c}"].astype(float) / 10  # noqa: E731
    fams, out = [I45.family(r) for r in LLMS], {"level": {}, "contrast": {}, "lead": {}}

    def con(v, a, b, w=None):
        """condition a minus the mean of conditions b, per LLM."""
        e = np.array([cal(r, v, a) - np.mean([cal(r, v, c) for c in b]) for r in LLMS])
        x = np.mean([it(r, v, a) - np.mean([it(r, v, c) for c in b], 0) for r in LLMS], 0)
        return I45.interval(e, fams, I45.image_se(x))

    for v in VIS:
        conds = ["intact", *MASKS]
        for c in conds:
            rnd = [f"rand{s}_{c}" for s in (0, 1)]
            out["level"][f"{v}|{c}"] = {g: {"mean": float((np.mean if g == "LLMs" else np.median)([cal(r, v, c) for r in rs])), "lo": float(min(cal(r, v, c) for r in rs)), "hi": float(max(cal(r, v, c) for r in rs)),
                                            "random": None if c == "intact" else float((np.mean if g == "LLMs" else np.median)([np.mean([cal(r, v, q) for q in rnd]) for r in rs]))} for g, rs in {"LLMs": LLMS, **BASE}.items()}  # fmt: skip
            if c != "intact":
                out["contrast"][f"{v}|{c} - intact"] = con(v, c, ["intact"])
                out["contrast"][f"{v}|{c} - random"] = con(v, c, rnd)
            for b, rs in BASE.items():  # LLMs minus the median set, families only
                out["lead"][f"{v}|{c}|{b}"] = I45.interval(np.array([cal(r, v, c) for r in LLMS]) - np.median([cal(r, v, c) for r in rs]), fams)
        out["contrast"][f"{v}|nouns_att - nouns"], out["contrast"][f"{v}|nouns_rel - nouns"] = con(v, "nouns_att", ["nouns"]), con(v, "nouns_rel", ["nouns"])
    return out


def ci(x: dict, d: int = 3) -> str:
    return f"{x['mean']:+.{d}f} [{x['lo']:+.{d}f}, {x['hi']:+.{d}f}]"


def tables(r: dict) -> str:
    A, B, C = r["A"], r["B"], r["C"]
    t = ["# exp-047 tables", "", "DINOv2, mutual 10-NN, unless stated. LLMs: mean of ten, 95% interval over images and families. Baselines: median set, interval over images.", "", "## Primary tests", "", "| test | estimate | p (Holm) | LLMs > 0 |", "|---|---|---|---|"]
    t += [f"| {k} | {ci(x)} | {x['p_holm']:.2g} | {x['n_pos']}/10 |" for k, x in A["primary"].items()]
    for title, key in (("Loss: false caption", "dinov2g|k10|all items|N"), ("Loss: edited words removed", "dinov2g|k10|all items|D"), ("Loss: another person's caption", "dinov2g|k10|all items|O"),
                       ("Same words exactly", "dinov2g|k10|exactly the same words|N"), ("One-word edits of the expected class", "dinov2g|k10|one-word edits of the expected class|N"),
                       ("One-word edits", "dinov2g|k10|one-word edits|N"), ("Images in all three replace sets", "dinov2g|k10|images in all three replace sets|N"),
                       ("Pair score", "dinov2g|pair|all items|N"), ("k = 100", "dinov2g|k100|all items|N"), *[(f"False caption, {v}", f"{v}|k10|all items|N") for v in VIS[1:]]):  # fmt: skip
        d = 4 if "pair" in key else 3
        t += ["", f"## {title}", "", "| edit | images | LLMs | " + " | ".join(BASE) + " |", "|---|---:|---|" + "---|" * len(BASE)]
        t += [f"| {n} | {A['loss'][f'{key}|{c}']['LLMs']['images']} | " + " | ".join(ci(A["loss"][f"{key}|{c}"][g], d) for g in ["LLMs", *BASE]) + " |" for c, n in CATS.items() if f"{key}|{c}" in A["loss"]]
    t += ["", "Another person's caption, all 1,542 images: " + "; ".join(f"{g} {ci(x)}" for g, x in A["another_person"].items())]
    t += ["", "## Object minus attribute / relation, every cut (LLMs)", "", *[f"- {k}: {ci(x)}, {x['n_pos']}/10" for k, x in A["gap"].items()]]
    t += ["", "## LLMs minus baseline, false caption", "", "| edit | " + " | ".join(BASE) + " |", "|---|" + "---|" * len(BASE)]
    t += [f"| {n} | " + " | ".join(ci(A["minus_baseline"][f"dinov2g|k10|all items|N|{c}|{b}"]) for b in BASE) + " |" for c, n in CATS.items()]
    t += ["", "## Older scoring (all captions of a category replaced at once)", "", *[f"- {n}: {ci(A['older'][f'dinov2g|{c}'])}" for c, n in CATS.items()]]
    t += ["", "## B. Within an image: change in score per extra word", "", "| word | mean number | LLMs | " + " | ".join(BASE) + " |", "|---|---:|---|" + "---|" * len(BASE)]
    t += [f"| {k} | {B['mean_count'][k]:.2f} | " + " | ".join(ci(x[g], 4) for g in ["LLMs", *BASE]) + " |" for k, x in B["coef"]["dinov2g"].items()]
    t += ["", "| | SD within image | SD between images | five set scores | agrees with LLMs (r) |", "|---|---|---|---|---|"]
    t += [f"| {g} | {x['sd_within_image']:.3f} | {x['sd_between_images']:.3f} | {x['set_means']} | {x['agrees_with_LLMs']:.2f} |" for g, x in B["spread"]["dinov2g"].items()]
    t += ["", "## C. Word classes, COCO (random control in brackets)", "", "| words | " + " | ".join(["LLMs", *BASE]) + " |", "|---|" + "---|" * (len(BASE) + 1)]
    t += [f"| {c} | " + " | ".join(f"{x['mean']:.3f}" + ("" if x["random"] is None else f" ({x['random']:.3f})") for x in C["level"][f"dinov2g|{c}"].values()) + " |" for c in ["intact", *MASKS]]
    t += ["", *[f"- LLMs, {k.split('|')[1]}: {ci(x)}, {x['n_pos']}/10" for k, x in C["contrast"].items() if k.startswith("dinov2g")]]
    return "\n".join(t) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", type=Path, required=True)
    a = p.parse_args()
    with gzip.open(a.dir / "texts.json.gz", "rt", encoding="utf-8") as fh:
        z = json.load(fh)
    S = Scores(a.dir / "scores")
    r = {"A": study_a(S, z["items"]), "B": study_b(S, z["five"]), "C": study_c(S)}
    (a.dir / "results.json").write_text(json.dumps(r, indent=1))
    (a.dir / "tables.md").write_text(tables(r), encoding="utf-8")
    print(tables(r))


if __name__ == "__main__":
    main()
