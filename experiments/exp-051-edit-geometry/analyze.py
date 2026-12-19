"""exp-051 (pilot A0), local part: relative distances of SugarCrepe++ edits (R1) and the spectral ratio (R2).
Rules: `../protocol-acl2027.md`, changelog of 2026-12-19 (exp-051). Reads run.py's G matrices.

R1, per item (log2 of distance ratios): NP = N / P2, NO = N / O, PO = P2 / O, DN = D / N; O is the root mean square of
the four other people's captions. A ratio needs both distances above 0 (word-level: N of a swap is 0).
R2, per item and pair of representations: generalized eigenvalues of G_A v = lambda G_B v over the edits of the group
(replace sets: all seven; swap sets: P2 and O1-O4), d = 1 - sqrt(lambda_min / lambda_max).

    uv run python experiments/exp-051-edit-geometry/analyze.py --scores results/exp-051-edit-geometry/scores \\
        --texts results/exp-047-objects-binding/texts.json.gz --out results/exp-051-edit-geometry/analysis
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location(
    "exp047_analyze", ROOT / "exp-047-objects-binding" / "analyze.py"
)
A47 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A47)
I45 = A47.I45

LLMS, VEC, CATS = A47.LLMS, A47.VEC, A47.CATS
REPLACE, SWAP = ["replace_obj", "replace_att", "replace_rel"], ["swap_att", "swap_obj"]
LEX = ["counts", "tfidf_wt", *[f"{v}_{w}" for w in ("mean", "wt") for v in VEC]]
GROUPS = {
    "word counts": ["counts"],
    "TF-IDF": ["tfidf_wt"],
    "word vectors": [f"{v}_mean" for v in VEC],
    "word vectors, weighted": [f"{v}_wt" for v in VEC],
}
RATIOS = ["NP", "NO", "PO", "DN"]
R2_EDITS = {
    "replace": [0, 1, 2, 3, 4, 5, 6],
    "swap": [1, 3, 4, 5, 6],
}  # indices into N, P2, D, O1..O4
NAMES = ["N", "P2", "D", "O1", "O2", "O3", "O4"]
FAMS = [I45.family(r) for r in LLMS]
EPS = 1e-6


# ---------------------------------------------------------------- readouts


def ratios(G: np.ndarray) -> dict:
    """G [..., items, 7, 7] -> per item log2 distance ratios; NaN where a distance is 0 or missing."""
    d2 = np.diagonal(G, axis1=-2, axis2=-1).astype(np.float64)
    dist = {"N": d2[..., 0], "P2": d2[..., 1], "D": d2[..., 2], "O": d2[..., 3:].mean(-1)}
    dist = {k: np.where(v > EPS**2, np.sqrt(np.maximum(v, 0)), np.nan) for k, v in dist.items()}
    return {"NP": np.log2(dist["N"] / dist["P2"]), "NO": np.log2(dist["N"] / dist["O"]), "PO": np.log2(dist["P2"] / dist["O"]),
            "DN": np.log2(dist["D"] / dist["N"]), **{f"dist_{k}": v for k, v in dist.items()}}  # fmt: skip


def spectral(
    GA: np.ndarray, GB: np.ndarray, idx: list[int], tol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per item: d = 1 - sqrt(lambda_min / lambda_max) of G_A v = lambda G_B v over the edits idx, and the squared
    loadings of the unit generalized eigenvectors of lambda_max and lambda_min [items, len(idx)]. NaN where either G
    has its smallest eigenvalue below tol times its largest."""
    A = GA[:, idx][:, :, idx].astype(np.float64)
    B = GB[:, idx][:, :, idx].astype(np.float64)
    eye = np.eye(len(idx))
    ok = np.ones(len(A), bool)
    for M in (A, B):
        w = np.linalg.eigvalsh(M)
        ok &= (w[:, -1] > 0) & (w[:, 0] > tol * w[:, -1])
    A, B = np.where(ok[:, None, None], A, eye), np.where(ok[:, None, None], B, eye)
    w, U = np.linalg.eigh(B)
    W = U @ (w[:, :, None] ** -0.5 * U.transpose(0, 2, 1))  # B^(-1/2)
    lam, V = np.linalg.eigh(W @ A @ W)
    d = 1 - np.sqrt(lam[:, 0] / lam[:, -1])
    vec = W @ V  # generalized eigenvectors in edit coordinates
    load = lambda v: v**2 / (v**2).sum(-1, keepdims=True)  # noqa: E731
    vmax, vmin = load(vec[:, :, -1]), load(vec[:, :, 0])
    nan = ~ok
    d[nan], vmax[nan], vmin[nan] = np.nan, np.nan, np.nan
    return d, vmax, vmin


# ---------------------------------------------------------------- data


class Run:
    def __init__(self, scores: Path, texts: Path):
        with gzip.open(texts, "rt", encoding="utf-8") as fh:
            items = json.load(fh)["items"]
        self.cat = np.array([x["cat"] for x in items])
        self.image = np.array([x["image"] for x in items])
        self.one = np.array([x["n_changed"] == 1 for x in items])
        self.clean = np.array([bool(x["clean"]) for x in items])
        self.n = int(self.image.max()) + 1
        self.z = {r: np.load(scores / f"{r.replace('/', '__')}.npz") for r in [*LLMS, *LEX]}
        self.meta = {
            r: json.loads((scores / f"{r.replace('/', '__')}.json").read_text()) for r in self.z
        }

    def G(self, rep: str, which: str = "Gb") -> np.ndarray:
        return self.z[rep]["G0" if rep in LEX else which].astype(np.float64)


def images(x: np.ndarray, image: np.ndarray, use: np.ndarray, n: int) -> np.ndarray:
    return A47.per_image(x, image, use, n)


def r1_tables(R: Run, which: str = "Gb", use: np.ndarray | None = None) -> dict:
    """Per category and ratio: the LLMs' value, each word-level group, and the primary contrasts."""
    use = np.ones(len(R.cat), bool) if use is None else use
    llm = {r: ratios(R.G(r, which)) for r in LLMS}
    lex = {r: ratios(R.G(r)) for r in LEX}
    out = {}
    for cat in [*REPLACE, *SWAP]:
        for q in RATIOS:
            if cat in SWAP and q == "DN":
                continue
            x = np.stack([llm[r][q] for r in LLMS])
            m = use & (R.cat == cat)
            cell = {"LLMs": A47.contrast(images(x, R.image, m, R.n))}
            for g, reps in GROUPS.items():
                if cat in SWAP and q in ("NP", "NO"):
                    continue  # word-level distance of N is 0
                per = []
                for r in reps:
                    both = images(np.vstack([x, lex[r][q][None]]), R.image, m, R.n)
                    per.append((both[:-1], both[-1:]))
                vals = np.stack([np.nanmean(b[0]) for _, b in per])
                diffs = np.stack(
                    [np.nanmean(a, 1) - np.nanmean(b, 1) for a, b in per]
                )  # [sets, LLMs]
                if len(reps) == 1:
                    a, b = per[0]
                    cell[g] = {"value": float(vals[0]), "LLMs minus": A47.contrast(a, b)}
                else:
                    i = int(np.argsort(vals)[len(vals) // 2])
                    cell[g] = {"value": float(vals[i]), "range": [float(vals.min()), float(vals.max())],
                               "LLMs minus": {**I45.interval(np.median(diffs, 0), FAMS), "p": None}}  # fmt: skip
            out[f"{cat}/{q}"] = cell
    return out


def primary(t: dict) -> dict:
    p = {
        f"{c}/{g}": t[f"{c}/NP"][g]["LLMs minus"]["p"]
        for c in REPLACE
        for g in ("word counts", "TF-IDF")
    }
    return I45.holm(p)


def profile(R: Run, which: str = "Gb") -> dict:
    """Mean absolute distances and log2 profile (distance minus its mean over the item's edits), per group."""
    out = {}
    for grp, cats in (("replace", REPLACE), ("swap", SWAP)):
        m = np.isin(R.cat, cats)
        for r in [*LLMS, *LEX]:
            q = ratios(R.G(r, which))
            keys = (
                ["N", "P2", "D", "O"]
                if grp == "replace"
                else ["P2", "O"] + ([] if r in LEX else ["N"])
            )
            L = np.stack([np.log2(q[f"dist_{k}"]) for k in keys])
            ok = m & np.isfinite(L).all(0)
            prof = L - L.mean(0)
            out[f"{grp}/{r}"] = {
                k: {
                    "dist": float(np.nanmean(q[f"dist_{k}"][ok])),
                    "profile": float(prof[j][ok].mean()),
                }
                for j, k in enumerate(keys)
            }
            out[f"{grp}/{r}"]["items"] = int(ok.sum())
    return out


def depth(R: Run, grid: int = 21) -> dict:
    """NP and NO of each LLM at every layer, on a relative-depth grid; per category."""
    out = {}
    for cat in [*REPLACE, *SWAP]:
        m = R.cat == cat
        for q in ("NP", "NO", "PO"):
            curves = []
            for r in LLMS:
                v = ratios(R.z[r]["G"].astype(np.float64))[q]  # [layers, items]
                y = np.nanmean(images(v, R.image, m & np.isfinite(v).all(0), R.n), 1)
                curves.append(np.interp(np.linspace(0, 1, grid), np.linspace(0, 1, len(y)), y))
            out[f"{cat}/{q}"] = np.array(curves).round(4).tolist()
    return out


def r2(R: Run) -> dict:
    """Mean d per pair of representations (LLM best layers, embedding layers, word-level), per group; loadings."""
    reps = [*[(r, "Gb") for r in LLMS], *[(r, "G0") for r in LLMS], *[(r, "G0") for r in LEX]]
    names = [*LLMS, *[f"{r}@emb" for r in LLMS], *LEX]
    Gs = [R.G(r, w) for r, w in reps]
    out = {"names": names}
    for grp, cats in (("replace", REPLACE), ("swap", SWAP)):
        m = np.isin(R.cat, cats)
        M = np.zeros((len(reps), len(reps)))
        per, kept, loads = {}, {}, {}
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                d, vmax, vmin = spectral(Gs[i], Gs[j], R2_EDITS[grp])
                v = images(d, R.image, m & np.isfinite(d), R.n)
                M[i, j] = M[j, i] = np.nanmean(v)
                kept[f"{names[i]}|{names[j]}"] = int((m & np.isfinite(d)).sum())
                if i < len(LLMS) and j >= 2 * len(LLMS):
                    per[(i, names[j])] = v
                    ok = m & np.isfinite(d)
                    loads[(i, names[j])] = (vmax[ok].mean(0), vmin[ok].mean(0))
        summ = {}
        for b in LEX:
            x = np.stack([per[(i, b)] for i in range(len(LLMS))])
            summ[b] = A47.contrast(x)
            mx = np.mean([loads[(i, b)][0] for i in range(len(LLMS))], 0)
            mn = np.mean([loads[(i, b)][1] for i in range(len(LLMS))], 0)
            summ[b]["loading_max"] = dict(
                zip([NAMES[k] for k in R2_EDITS[grp]], mx.round(3).tolist(), strict=True)
            )
            summ[b]["loading_min"] = dict(
                zip([NAMES[k] for k in R2_EDITS[grp]], mn.round(3).tolist(), strict=True)
            )
        L = len(LLMS)
        fam = np.array(FAMS)
        same = [M[i, j] for i in range(L) for j in range(i + 1, L) if fam[i] == fam[j]]
        diff = [M[i, j] for i in range(L) for j in range(i + 1, L) if fam[i] != fam[j]]
        vec = {
            w: [
                M[names.index(f"{a}_{w}"), names.index(f"{b}_{w}")]
                for k, a in enumerate(VEC)
                for b in VEC[k + 1 :]
            ]
            for w in ("mean", "wt")
        }
        out[grp] = {
            "matrix": M.round(4).tolist(),
            "LLM vs word-level": summ,
            "references": {
                "same-family LLMs": [
                    float(np.mean(same)),
                    float(np.min(same)),
                    float(np.max(same)),
                ],
                "different-family LLMs": [
                    float(np.mean(diff)),
                    float(np.min(diff)),
                    float(np.max(diff)),
                ],
                "LLM vs own embedding layer": [
                    float(np.mean(v)),
                    float(np.min(v)),
                    float(np.max(v)),
                ]
                if (v := [M[i, L + i] for i in range(L)])
                else None,
                "word-vector sets, unweighted": [
                    float(np.mean(vec["mean"])),
                    float(np.min(vec["mean"])),
                    float(np.max(vec["mean"])),
                ],
                "word-vector sets, weighted": [
                    float(np.mean(vec["wt"])),
                    float(np.min(vec["wt"])),
                    float(np.max(vec["wt"])),
                ],
                "counts vs TF-IDF": float(M[names.index("counts"), names.index("tfidf_wt")]),
            },
            "items kept, min over pairs": int(min(kept.values())),
            "items in group": int(m.sum()),
        }
    return out


# ---------------------------------------------------------------- report


def top(dd: dict) -> str:
    return ", ".join(f"{k} {v:.2f}" for k, v in sorted(dd.items(), key=lambda kv: -kv[1])[:3])


def fmt(c: dict, d: int = 2) -> str:
    return f"{c['mean']:+.{d}f} [{c['lo']:+.{d}f}, {c['hi']:+.{d}f}]"


def report(res: dict) -> str:
    t, h = res["R1"], res["holm"]
    L = ["# exp-051 (pilot A0): local geometry of SugarCrepe++ edits", "",
         "Ten LLMs at exp-047's best layer (DINOv2, k = 10). Ratios are log2 of distance ratios: +1 means twice as far.",
         "Intervals: exp-045's (t(4) over families, image error x 1.5); word-vector medians over families only.", "",
         "## Primary: NP (false caption against paraphrase), LLMs minus word-level", "",
         "| category | LLMs | word counts | LLMs - counts | p (Holm) | TF-IDF | LLMs - TF-IDF | p (Holm) |", "|---|---|---:|---|---:|---:|---|---:|"]  # fmt: skip
    for c in REPLACE:
        x = t[f"{c}/NP"]
        L.append(f"| {CATS[c]} | {fmt(x['LLMs'])} | {x['word counts']['value']:+.2f} | {fmt(x['word counts']['LLMs minus'])} | {h[f'{c}/word counts']:.3f} "
                 f"| {x['TF-IDF']['value']:+.2f} | {fmt(x['TF-IDF']['LLMs minus'])} | {h[f'{c}/TF-IDF']:.3f} |")  # fmt: skip
    L += ["", "## All ratios (value of each; LLMs minus word-level in brackets)", ""]
    for q in RATIOS:
        L += [
            f"**{q}**",
            "",
            "| category | LLMs | word counts | TF-IDF | word vectors | weighted |",
            "|---|---|---|---|---|---|",
        ]
        for c in [*REPLACE, *SWAP]:
            if f"{c}/{q}" not in t:
                continue
            x = t[f"{c}/{q}"]
            cells = [fmt(x["LLMs"])]
            for g in GROUPS:
                cells.append(f"{x[g]['value']:+.2f} ({fmt(x[g]['LLMs minus'])})" if g in x else "-")
            L.append(f"| {CATS[c]} | " + " | ".join(cells) + " |")
        L.append("")
    L += [
        "## Checks: NP, LLMs minus word-level",
        "",
        "| check | category | LLMs | - counts | - TF-IDF |",
        "|---|---|---|---|---|",
    ]
    for k, tt in res["checks"].items():
        for c in REPLACE:
            x = tt[f"{c}/NP"]
            L.append(
                f"| {k} | {CATS[c]} | {fmt(x['LLMs'])} | {fmt(x['word counts']['LLMs minus'])} | {fmt(x['TF-IDF']['LLMs minus'])} |"
            )
    L += [
        "",
        "## Profiles (log2 distance minus the item's mean; absolute distance in brackets)",
        "",
    ]
    for grp in ("replace", "swap"):
        keys = list(res["profile"][f"{grp}/counts"].keys() - {"items"})
        keys = [k for k in ["N", "P2", "D", "O"] if k in keys or k == "N"]
        L += [
            f"**{grp}**",
            "",
            "| representation | " + " | ".join(keys) + " | items |",
            "|---|" + "---|" * (len(keys) + 1),
        ]
        for r in [*LLMS, *LEX]:
            p = res["profile"][f"{grp}/{r}"]
            L.append(
                f"| {r} | "
                + " | ".join(
                    f"{p[k]['profile']:+.2f} ({p[k]['dist']:.3f})" if k in p else "-" for k in keys
                )
                + f" | {p['items']} |"
            )
        L.append("")
    L += [
        "## R2: spectral ratio d (0 = same local geometry up to scale and rotation, 1 = maximal)",
        "",
    ]
    for grp in ("replace", "swap"):
        g = res["R2"][grp]
        L += [f"**{grp}** ({g['items in group']} items; fewest kept for a pair {g['items kept, min over pairs']})", "",
              "| LLMs against | d | most stretched by the LLM (loading) | most shrunk by the LLM (loading) |", "|---|---|---|---|"]  # fmt: skip
        for b, x in g["LLM vs word-level"].items():
            L.append(f"| {b} | {fmt(x, 3)} | {top(x['loading_max'])} | {top(x['loading_min'])} |")
        L += ["", "| reference | mean | min | max |", "|---|---|---|---|"]
        for k, v in g["references"].items():
            L.append(
                f"| {k} | "
                + (" | ".join(f"{u:.3f}" for u in v) if isinstance(v, list) else f"{v:.3f} | | ")
                + " |"
            )
        L.append("")
    return "\n".join(L)


def figures(res: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.manifold import MDS

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, c in enumerate(REPLACE):
        for q, col in (("NP", "C0"), ("NO", "C1")):
            y = np.array(res["depth"][f"{c}/{q}"])
            xs = np.linspace(0, 1, y.shape[1])
            ax[k].plot(xs, np.median(y, 0), color=col, label=f"LLMs, {q}")
            ax[k].fill_between(xs, y.min(0), y.max(0), color=col, alpha=0.2)
            for g, ls in (("word counts", ":"), ("TF-IDF", "--"), ("word vectors, weighted", "-.")):
                x = res["R1"][f"{c}/{q}"][g]
                ax[k].axhline(
                    x["value"], color=col, ls=ls, lw=1, label=f"{g}, {q}" if k == 0 else None
                )
                if "range" in x:
                    ax[k].axhspan(*x["range"], color=col, alpha=0.08)
        ax[k].set(
            title=CATS[c], xlabel="relative depth", ylabel="log2 distance ratio" if k == 0 else None
        )
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "depth.png", dpi=150)
    plt.close(fig)
    M = np.array(res["R2"]["replace"]["matrix"])
    xy = MDS(
        n_components=2, dissimilarity="precomputed", random_state=0, normalized_stress="auto"
    ).fit_transform(M)
    names = res["R2"]["names"]
    fig, ax = plt.subplots(figsize=(7, 6))
    L = len(LLMS)
    ax.scatter(*xy[:L].T, c="C0", label="LLM, best layer")
    ax.scatter(*xy[L : 2 * L].T, c="C2", label="LLM, embedding layer")
    ax.scatter(*xy[2 * L :].T, c="C3", label="word-level")
    for (a, b), n in zip(xy, names, strict=True):
        ax.annotate(n.split("/")[-1], (a, b), fontsize=6)
    ax.legend(fontsize=8)
    ax.set_title("MDS of the mean spectral ratio, replace sets")
    fig.tight_layout()
    fig.savefig(out / "mds.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for x in ("scores", "texts", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R = Run(a.scores, a.texts)
    res = {"R1": r1_tables(R)}
    res["holm"] = primary(res["R1"])
    res["checks"] = {
        "one-word edits": r1_tables(R, use=R.one),
        "clean word class": r1_tables(R, use=R.clean),
        "standardised dimensions": r1_tables(R, "Gz"),
        "embedding layer": r1_tables(R, "G0"),
    }
    res["profile"] = profile(R)
    res["depth"] = depth(R)
    res["R2"] = r2(R)
    res["reproduce"] = {r: R.meta[r].get("reproduce") for r in R.meta}
    (a.out / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    (a.out / "analysis.md").write_text(report(res), encoding="utf-8")
    figures(res, a.out)
    print(report(res))


if __name__ == "__main__":
    main()
