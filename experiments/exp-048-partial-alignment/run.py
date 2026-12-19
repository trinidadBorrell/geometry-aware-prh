"""exp-048 pilot (COCO caption 1): the grids that partial alignment needs, for ten LLMs and twelve word-level
representations against five vision models. Scores are computed from the saved grids by `analyze.py`.

For a caption-side representation X (LLM: every layer; word-level: one layer), the twelve word-level controls Z and
the 5 x 7 vision layers V, saved per measure (mutual 10-NN, linear CKA):
- xv [L, 35]: X against every vision layer, and xv_null [P, L, 35] under P re-pairings of captions with images;
- xz [L, 12]: X against each control (both read the captions, so re-pairing leaves it unchanged);
- zv [12, 35] and zv_null [P, 12, 35]: controls against vision layers, under the same re-pairings (zv.npz).
Mutual kNN comes from neighbour lists (cosine, self excluded, ties broken with E1's seed), CKA from unit-norm centred
Grams (float32 GPU products summed in float64), both in `geoprh.partial`.

Checks (the job stops if one fails; skipped with --limit):
- every mutual 10-NN grid maximum equals exp-046's stored raw score for the same pair (same features), to 5e-4;
- LLM-vision and word-vision CKA grids equal the stored grids of E1 and exp-043 (all but wiki300_mean and web300_mean):
  word-level to 1e-4; LLMs to 0.01 (exp-039's features share one clamp value over all five COCO caption sets, E1's
  over caption 1 only);
- one cell of each measure re-scored from features (float64 CKA, `geoprh.metrics`), also under a re-pairing, to 1e-5.

    uv run python experiments/exp-048-partial-alignment/run.py --e1 <exp-036 out> --exp029 <dir> --vectors <dir> \\
        --activations /workspace/activations --df <wikitext103_df.json> --pairs <exp-046 pairs.jsonl> \\
        --cka-rows <exp-036 rows-*.jsonl> <exp-043 ladder.jsonl> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-036-regime-ladder"))
import run as R36  # noqa: E402
import run_fixed as RF  # noqa: E402
import scorer as SC  # noqa: E402

from geoprh import metrics as M  # noqa: E402
from geoprh import partial as P  # noqa: E402

K = 10
VECTORS = ["glove", "glove24", "fasttext", "wiki300", "web300"]
LEX = [
    "counts",
    "tfidf_wt",
    *[f"{v}_{w}" for w in ("mean", "wt") for v in VECTORS],
]  # exp-046's twelve
log = R36.log


# ---------------------------------------------------------------- inputs


def lexical(a, texts: list[str]) -> dict:
    """The twelve word-level representations of exp-046 (`Data.lexical`): [n, d] float32, l2 rows."""
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import CountVectorizer

    R43 = R36._module("exp043_run", ROOT / "exp-043-lexical-ladder" / "run.py")
    idf = RF.wikitext_idf(
        RF.vocabulary(texts), a.df
    )  # IDF of a word does not depend on the other words
    tables = dict(RF.load_vectors(a.exp029))  # glove, wiki300, web300: (word -> row, matrix)
    for k, f in R43.VECTORS.items():
        tables[k] = R43.read_vectors(a.vectors / f, set(idf))
    base = RF.rung_features(texts, idf, {})
    out = {"counts": base["counts"], "tfidf_wt": base["tfidf_wt"]}
    cv = CountVectorizer(lowercase=True, dtype=np.float32)
    x = cv.fit_transform(texts)
    words = cv.get_feature_names_out()
    w = sp.diags(np.array([idf[t] for t in words], dtype=np.float32))
    for v in VECTORS:
        t = tables[v]
        if isinstance(t, tuple):
            row, mat = t
            m = np.zeros((len(words), mat.shape[1]), dtype=np.float32)
            hit = np.array([row.get(str(q), -1) for q in words])
            m[hit >= 0] = mat[hit[hit >= 0]]
            t = m
        out[f"{v}_mean"], out[f"{v}_wt"] = R43.pooled(x, w, words, t)
    return {r: R36._dense_unit(out[r]) for r in LEX}  # l2 rows, float32, as E1


def vision_layers(a) -> dict:
    M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
    index = json.loads((a.e1 / "data/vision_index.json").read_text())
    return {
        key: [x[: a.limit] for x in M16.prepared_layers(Path(index[f"{key}/coco_eval"]))[0][:7]]
        for key in R36.PREP.VISION
    }


def llm_layers(a, repo: str) -> list[torch.Tensor]:
    """exp-039's caption-1 features (clamp + l2 per layer, float16), every hidden state."""
    f = torch.load(
        a.activations / repo.replace("/", "__") / "coco_eval_5captions" / "features_c0.pt",
        map_location="cpu",
        mmap=True,
    )
    return [R36._dense_unit(f[: a.limit, i].float()) for i in range(f.shape[1])]


class Side:
    """Neighbour lists [L, n, K], adjacency [L, n, n] (optional) and unit centred Grams [L, n, n] on the GPU.

    ties: word-level representations have exact ties (identical bags of words); their lists are built on the CPU as
    exp-046 built the stored ones, so a tie cannot be broken differently by GPU rounding."""

    def __init__(self, layers: list[torch.Tensor], adjacency: bool = False, ties: bool = False):
        if ties:
            self.lists = torch.stack(
                [SC.knn_indices(x, K, SC.TIE_SEED, chunk=1024) for x in layers]
            ).cuda()
        else:
            self.lists = torch.stack([SC.knn_indices(x.cuda(), K, SC.TIE_SEED) for x in layers])
        self.member = P.member(self.lists, K) if adjacency else None
        self.grams = torch.stack([P.unit_gram(x.cuda()) for x in layers])

    def against(
        self, other: Side, p: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(mutual 10-NN, CKA) grids [L_self, L_other]; with p, caption i of self is paired with image p[i] of other."""
        g = other.grams if p is None else P.permuted_grams(other.grams, p)
        return P.knn_overlap(self.lists, other.member, K, p), P.gram_dots(self.grams, g)


# ---------------------------------------------------------------- checks


def stored_pairs(path: Path) -> dict:
    out = {}
    for r in map(json.loads, path.read_text().splitlines()):
        if r["dataset"] == "coco" and r["set"] == "c1":
            out[frozenset((r["a"], r["b"]))] = r["raw"]
    return out


def stored_cka(files: list[Path]) -> dict:
    """(rung, vision model) -> CKA grid [L, 7] of COCO caption 1 (E1 rows, exp-043's ladder)."""
    out = {}
    for f in files:
        for r in map(json.loads, f.read_text().splitlines()):
            if (
                r["dataset"] == "coco"
                and r["set"] == "c1"
                and r.get("role", "eval") == "eval"
                and "cka" in r
            ):
                out[r["rung"], r["target"]] = np.array(r["cka"])
    return out


def check_grids(
    name: str, kind: str, knn: np.ndarray, cka: np.ndarray, pairs: dict, e1: dict, vis: list[str]
) -> list[str]:
    """kind: 'llm' or 'lexical'. knn, cka: [L, 35] observed grids. Returns the failures."""
    bad = []
    for i, key in enumerate(vis):
        s = pairs.get(frozenset((f"{kind}/{name}", f"vision/{key}")))
        got = float(knn[:, 7 * i : 7 * i + 7].max())
        if s is None or abs(got - s) > 5e-4:
            bad.append(f"knn {name} {key}: {got:.5f} vs stored {s}")
        ref = e1.get((f"{name}/intact" if kind == "llm" else name, key))
        if ref is not None:
            gap = float(np.abs(cka[:, 7 * i : 7 * i + 7] - ref).max())
            if gap > (0.01 if kind == "llm" else 1e-4):
                bad.append(f"cka {name} {key}: grid differs from E1 by {gap:.5f}")
            log(f"check {name} {key}: knn {got:.5f} vs {s}, cka grid gap to E1 {gap:.6f}")
    return bad


def check_cell(
    x: torch.Tensor, v: torch.Tensor, knn: float, cka: float, p: torch.Tensor | None
) -> list[str]:
    """One cell re-scored from features: float64 CKA and mutual kNN (geoprh.metrics), the image side re-paired by p."""
    v = v if p is None else v[p.cpu()]
    want_c = M.cka_linear(x.double(), v.double())
    want_k = M.mutual_knn(x.float(), v.float(), K, tie_seed=SC.TIE_SEED)
    bad = []
    if abs(want_c - cka) > 1e-5:
        bad.append(f"cell cka {cka:.7f} vs float64 {want_c:.7f}")
    if (
        abs(want_k - knn) > 5e-4
    ):  # GPU vs CPU distances may order a near-tie differently (one swap = 2e-5)
        bad.append(f"cell knn {knn:.5f} vs direct {want_k:.5f}")
    return bad


# ---------------------------------------------------------------- run


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for x in ("e1", "exp029", "vectors", "activations", "df", "pairs", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument(
        "--cka-rows",
        type=Path,
        nargs="+",
        required=True,
        help="E1 rows-*.jsonl and exp-043 ladder.jsonl",
    )
    p.add_argument("--llms", type=lambda s: s.split(","), default=R36.CORE_LLMS)
    p.add_argument("--perms", type=int, default=200)
    p.add_argument("--limit", type=int, default=None, help="first images only (smoke test)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    texts = R36.captions(argparse.Namespace(data=a.e1 / "data"), "coco", "eval")["c1"].tolist()[
        : a.limit
    ]
    n = len(texts)
    gen = torch.Generator().manual_seed(0)
    perms = [torch.randperm(n, generator=gen).cuda() for _ in range(a.perms)]
    pairs, e1 = stored_pairs(a.pairs), stored_cka(a.cka_rows)
    vis_layers = vision_layers(a)
    vis = list(vis_layers)
    V = Side([x for key in vis for x in vis_layers[key]], adjacency=True)  # 35 layers, model-major
    lex = lexical(a, texts)
    Z = Side([lex[r] for r in LEX], adjacency=True, ties=True)
    log(f"n = {n}, {len(perms)} re-pairings; vision {vis}; inputs ready, {time.time() - t0:.0f}s")
    meta = {
        "n": n,
        "k": K,
        "perms": len(perms),
        "lex": LEX,
        "vision": vis,
        "vision_layers": 7,
        "llms": a.llms,
        "limit": a.limit,
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))

    zfile = a.out / "zv.npz"
    if not zfile.exists():
        obs = Z.against(V)
        null = [Z.against(V, q) for q in perms]
        np.savez(zfile, knn=obs[0].cpu().numpy(), cka=obs[1].cpu().numpy(),
                 knn_null=torch.stack([x[0] for x in null]).float().cpu().numpy(),
                 cka_null=torch.stack([x[1] for x in null]).float().cpu().numpy())  # fmt: skip
        log(f"controls against vision: {time.time() - t0:.0f}s")

    todo = [("llm", r) for r in a.llms] + [("lexical", r) for r in LEX]
    for kind, name in todo:
        f = a.out / f"grids__{kind}__{name.replace('/', '__')}.npz"
        if f.exists():
            continue
        t1 = time.time()
        layers = llm_layers(a, name) if kind == "llm" else [lex[name]]
        X = Side(layers, ties=kind == "lexical")
        xv, xz = X.against(V), X.against(Z)
        null = [X.against(V, q) for q in perms]
        if not a.limit:
            bad = check_grids(name, kind, xv[0].cpu().numpy(), xv[1].cpu().numpy(), pairs, e1, vis)
            if kind == "llm":  # LLM against each control, mutual 10-NN, as stored by exp-046
                for j, r in enumerate(LEX):
                    s, got = (
                        pairs.get(frozenset((f"llm/{name}", f"lexical/{r}"))),
                        float(xz[0][:, j].max()),
                    )
                    if s is None or abs(got - s) > 5e-4:
                        bad.append(f"knn {name} {r}: {got:.5f} vs stored {s}")
            col = (
                7 * vis.index("dinov2g") + 6
            )  # DINOv2-g's last stored layer, against X's best layer there
            i = int(xv[1][:, col].argmax())
            for q, g in ((None, xv), (perms[0], null[0])):
                bad += check_cell(
                    layers[i], vis_layers["dinov2g"][6], float(g[0][i, col]), float(g[1][i, col]), q
                )
            assert not bad, bad
        np.savez(f, knn=xv[0].cpu().numpy(), cka=xv[1].cpu().numpy(),
                 knn_z=xz[0].cpu().numpy(), cka_z=xz[1].cpu().numpy(),
                 knn_null=torch.stack([x[0] for x in null]).float().cpu().numpy(),
                 cka_null=torch.stack([x[1] for x in null]).float().cpu().numpy())  # fmt: skip
        log(
            f"{kind}/{name}: {len(layers)} layers, {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)"
        )
        del X, xv, xz, null
        torch.cuda.empty_cache()
    log(f"done, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
