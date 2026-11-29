"""exp-033 per-item test: is there a meaning penalty beyond how far a caption moves?

Mutual kNN alignment is a mean over images of m_i = |kNN_text(i) & kNN_image(i)| / k. For each
condition C, per image i:
- loss       D_i(C) = m_i(P1) - m_i(C)  (its mean is the alignment contrast P1 - C);
- displacement d_i(C) = 1 - |kNN_C(i) & kNN_P1(i)| / k, in the representation's own caption space
  (how much of its caption neighbourhood the change replaced; what the alignment score sees).

Meaning penalty of N: N items vs P2 items at the same displacement. With k = 10, d takes the
values 0, 0.1, ..., 1, so matching is exact: penalty = sum over bins of w_b x (mean D_N in b - mean
D_P2 in b), w_b = share of N items in bins that also hold P2 items. Positive = a false description
loses more alignment than a meaning-preserving rewrite that moves the caption as far. CI: 95%
percentile bootstrap over images (1000 resamples; items resampled, neighbourhoods kept).
Also: OLS slope of D on d per condition, and the share of N items inside the P2 bins (overlap).

Uses the cells chosen in `run.py score` (bootstrap.jsonl), the LLM features of `run.py feats`, the
ViT features of `run.py vit`.

    uv run python experiments/exp-033-meaning-reorder/peritem.py --out results/exp-033-meaning-reorder \\
        --feats results/exp-033-meaning-reorder/feats
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LLMS = {"openlm-research/open_llama_7b": "OpenLLaMA-7B", "bigscience/bloomz-7b1": "BLOOMZ-7b1"}
# Placebo: the 1-2-gram rung also changes under a swap (local word pairs) but has no context or
# meaning; a "meaning penalty" there would be an artefact of the method.
LEXICAL = {"ngram": "TF-IDF 1-2-grams (placebo)"}
SETS = ("swap_exact", "swap", "replace_rel", "replace_att", "replace_obj")


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    s = x @ x.T
    s.fill_diagonal_(float("-inf"))
    return s.topk(k, dim=1).indices


def overlap(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    return ((a[:, :, None] == b[:, None, :]).any(-1).float().sum(1) / a.shape[1]).cpu().numpy()


def penalty(dN, lN, dP, lP) -> tuple[float, float]:
    """(matched penalty, share of N items in bins that hold P2 items). dN, dP: bin keys, either
    displacement or (displacement, P1 score) pairs encoded as one number."""
    tot, num = 0.0, 0.0
    for b in np.unique(dN):
        inN, inP = dN == b, dP == b
        if inP.any():
            num += inN.sum() * (lN[inN].mean() - lP[inP].mean())
            tot += inN.sum()
    return (num / tot if tot else float("nan")), tot / len(dN)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--feats", type=Path, required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    P2m = _module("exp022_phase2", ROOT / "exp-022-lexical-validation" / "phase2.py")
    M16 = P2m.P1.M16
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sets = json.loads((a.out / "items.json").read_text(encoding="utf-8"))
    boot = {(r["set"], r["rung"], r["target"], r["measure"]): r
            for r in map(json.loads, (a.out / "bootstrap.jsonl").read_text().splitlines())}  # fmt: skip
    vit = {}
    for t in ("dino", "clip"):
        obj = torch.load(a.out / "vit" / f"{t}.pt", weights_only=False)
        layers, names = M16.prepared_layers(a.out / "vit" / f"{t}.pt")
        vit[t] = (layers, names, {f: i for i, f in enumerate(obj["files"])})
    rng = np.random.default_rng(0)
    res, lines = [], [
        "# exp-033 per-item test: meaning penalty beyond displacement",
        "",
        f"k = {a.k}. Loss D_i = m_i(P1) - m_i(C); displacement d_i = share of the caption's {a.k}-NN replaced vs P1 "
        "(own space). Penalty: N vs P2 at equal displacement (exact bins), 95% bootstrap CI over images; "
        "* = CI excludes 0. `slope`: OLS of D on d. `overlap`: share of N items in bins with P2 items.",
        "",
        "| set | LLM | ViT | mean d P2 / N / S | mean D P2 / N / S | slope P2 / N / S | penalty N vs P2 (matched on d) | overlap | penalty (matched on d and P1 score) | overlap |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in SETS:
        items = sets[s]
        for repo, rname in {**LLMS, **LEXICAL}.items():
            if repo in LEXICAL:
                R = _module("exp033_run", HERE / "run.py")
                lexf = R.lexical_by_condition({c: [x[c] for x in items] for c in ("P1", "P2", "N", "S")}, repo)
                f = {c: {0: lexf[c]} for c in lexf}
            else:
                f = torch.load(a.feats / f"{repo.replace('/', '__')}__{s}.pt", weights_only=False)
                assert f["ids"] == [x["id"] for x in items]
            for t in ("dino", "clip"):
                r = dict(boot[(s, repo, t, "k10")])
                if repo in LEXICAL:
                    r["text_layer"] = 0
                layers, names, pos = vit[t]
                y = layers[names.index(r["vit_layer"])][torch.as_tensor([pos[x["filename"]] for x in items])]
                ky = knn(y.to(dev).float(), a.k)
                kx = {c: knn(f[c][r["text_layer"]].to(dev).float(), a.k) for c in ("P1", "P2", "N", "S")}
                m = {c: overlap(kx[c], ky) for c in kx}
                d = {c: 1 - overlap(kx[c], kx["P1"]) for c in ("P2", "N", "S")}
                loss = {c: m["P1"] - m[c] for c in d}
                # bin keys: displacement; and displacement x the image's P1 score (more to lose)
                key1 = {c: np.round(d[c] * a.k).astype(int) for c in ("P2", "N")}
                key2 = {c: key1[c] * 1000 + np.round(m["P1"] * a.k).astype(int) for c in ("P2", "N")}
                pen, cover = penalty(key1["N"], loss["N"], key1["P2"], loss["P2"])
                pen2, cover2 = penalty(key2["N"], loss["N"], key2["P2"], loss["P2"])
                bs, bs2 = [], []
                n = len(items)
                for _ in range(a.boot):
                    i = rng.integers(0, n, n)
                    bs.append(penalty(key1["N"][i], loss["N"][i], key1["P2"][i], loss["P2"][i])[0])
                    bs2.append(penalty(key2["N"][i], loss["N"][i], key2["P2"][i], loss["P2"][i])[0])
                ci = np.nanpercentile(bs, [2.5, 97.5])
                ci2 = np.nanpercentile(bs2, [2.5, 97.5])
                slope = {c: float(np.polyfit(d[c], loss[c], 1)[0]) for c in d}
                rec = {"set": s, "llm": repo, "target": t, "k": a.k, "n": n,
                       "text_layer": r["text_layer"], "vit_layer": r["vit_layer"],
                       "mean_d": {c: float(d[c].mean()) for c in d}, "mean_loss": {c: float(loss[c].mean()) for c in d},
                       "slope": slope, "penalty": float(pen), "ci": ci.tolist(), "overlap": float(cover),
                       "penalty_d_and_p1": float(pen2), "ci_d_and_p1": ci2.tolist(), "overlap_d_and_p1": float(cover2),
                       "check_mean_loss_vs_boot": {c: float(loss[c].mean() - r[f"P1-{c}"]["est"]) for c in d}}  # fmt: skip
                res.append(rec)
                star = "*" if ci[0] > 0 or ci[1] < 0 else ""
                star2 = "*" if ci2[0] > 0 or ci2[1] < 0 else ""
                lines.append(
                    f"| {s} | {rname} | {t} | {d['P2'].mean():.2f} / {d['N'].mean():.2f} / {d['S'].mean():.2f} | "
                    f"{loss['P2'].mean():+.3f} / {loss['N'].mean():+.3f} / {loss['S'].mean():+.3f} | "
                    f"{slope['P2']:.3f} / {slope['N']:.3f} / {slope['S']:.3f} | "
                    f"{pen:+.3f}{star} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {cover:.2f} | "
                    f"{pen2:+.3f}{star2} [{ci2[0]:+.3f}, {ci2[1]:+.3f}] | {cover2:.2f} |"
                )
    (a.out / "peritem.json").write_text(json.dumps(res, indent=1))
    (a.out / "peritem.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
