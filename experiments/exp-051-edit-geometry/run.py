"""exp-051 (pilot A0, GPU pod): the local geometry of SugarCrepe++ edits in each representation.
Rules: `../protocol-acl2027.md`, changelog of 2026-12-19 (exp-051).

Each item's original caption P1 and seven edits of it: the false caption N, the expert paraphrase P2, P1 without the
edited words D (replace sets only) and the other four people's captions of the image O1..O4. For a representation phi
and a layer, the displacements d_k = phi(edit_k) - phi(P1) give G = D D^T [7 x 7]; rows of a missing edit are 0.
Features exactly as exp-047 (its encoders, its clamp values): LLMs every hidden state, mean over tokens, clamp, l2;
word counts, TF-IDF and five sets of word vectors, unweighted and weighted.

Writes <out>/<rep>.npz:
    G      [layers, items, 7, 7] float32, every layer (word-level: one);
    G0, Gb [items, 7, 7] float64, embedding layer and exp-047's best layer (DINOv2, k = 10);
    Gz     [items, 7, 7] float64, LLMs only: best layer, dimensions standardised over the pool's five captions before l2;
and <out>/<rep>.json: the best layer and the reproduction of exp-047's per-item overlaps (the job stops if a mean is off
by more than 0.001 for word-level and 0.005 for LLMs).

    uv run python experiments/exp-051-edit-geometry/run.py --reps lexical,Qwen/Qwen2.5-7B --texts <texts.json.gz> \\
        --exp047 <exp-047 out> --e1 <exp-036 out> --exp029 <dir> --vectors <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-036-regime-ladder"))
_s = importlib.util.spec_from_file_location(
    "exp047_run", ROOT / "exp-047-objects-binding" / "run.py"
)
R47 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R47)

EDITS = ["N", "P2", "D", "O1", "O2", "O3", "O4"]
STORED = {
    "N": "N",
    "P2": "P2",
    "D": "D",
    "O1": "O0",
    "O2": "O1",
    "O3": "O2",
    "O4": "O3",
}  # exp-047's names
TOL = {"llm": 0.005, "lexical": 0.001}
DEV, log = R47.DEV, R47.log


def rows(d) -> tuple[list[str], np.ndarray, np.ndarray]:
    """All captions; per item the row of P1 [items] and of its seven edits [items, 7] (-1: none)."""
    texts, row = list(d.uniq), dict(d.row)

    def at(t: str) -> int:
        if t not in row:
            row[t] = len(texts)
            texts.append(t)
        return row[t]

    base = np.array([row[x["P1"]] for x in d.items])
    dirs = np.full((len(d.items), len(EDITS)), -1)
    for i, x in enumerate(d.items):
        for k, c in enumerate(("N", "P2", "D")):
            if x.get(c):
                dirs[i, k] = at(x[c])
        for o, j in enumerate(x["O"]):
            dirs[i, 3 + o] = at(d.five[j][d.pool[x["image"]]])
    return texts, base, dirs


@torch.no_grad()
def gram(x: torch.Tensor, base: np.ndarray, dirs: np.ndarray, chunk: int = 512) -> torch.Tensor:
    """x [T, d] prepared rows -> G [items, 7, 7] float64; rows and columns of a missing edit are 0."""
    x = x.to(DEV, torch.float64)
    b, e = torch.as_tensor(base, device=DEV), torch.as_tensor(dirs, device=DEV)
    out = []
    for s in range(0, len(b), chunk):
        bb, ee = b[s : s + chunk], e[s : s + chunk]
        disp = x[ee.clamp(min=0)] - x[bb, None]
        disp[ee < 0] = 0
        out.append((disp @ disp.transpose(1, 2)).cpu())
    return torch.cat(out)


@torch.no_grad()
def reproduce(
    d, x: torch.Tensor, vis_layer: torch.Tensor, base, dirs, row: dict, stored: dict
) -> dict:
    """exp-047's per-item DINOv2 overlap (k = 10, pool of the original captions, own image left out) of P1 and each
    edit, from rows x of this run at the stored cell, against the stored values. stored: name -> [items] or None."""
    own, n = d.own.to(DEV), len(d.pool)
    ref = torch.tensor([row[t] for t in d.pool_text])
    P = x[ref].to(DEV)
    V = vis_layer[d.pool].to(DEV)
    kv = R47.pool_knn(V, V, torch.arange(n, device=DEV), R47.K)[own]
    out = {}
    for c, idx in {"P1": base, **{e: dirs[:, k] for k, e in enumerate(EDITS)}}.items():
        old = stored.get(STORED.get(c, c))
        if old is None:
            continue
        new = (
            R47.overlap(R47.pool_knn(x[np.maximum(idx, 0)].to(DEV), P, own, R47.K), kv)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        ok = (idx >= 0) & np.isfinite(old)
        out[c] = {
            "off": float(abs(new[ok].mean() - old[ok].mean())),
            "same": float(np.mean(np.isclose(new[ok], old[ok], atol=1e-6))),
        }
    return out


def stored_scores(exp047: Path, rep: str) -> tuple[dict, dict]:
    """exp-047's cell and per-item k = 10 DINOv2 overlaps: main run (P1, N, D, O) and paraphrase run (P2)."""
    f = rep.replace("/", "__")
    meta = json.loads((exp047 / f"{f}.json").read_text())
    z = np.load(exp047 / f"{f}.npz")
    out = {
        "main": (
            meta["A"]["dinov2g/k10"]["cell"],
            {
                c: z[f"A/dinov2g/k10/{c}"].astype(np.float64)
                for c in ("P1", "N", "D", "O0", "O1", "O2", "O3")
            },
        )
    }
    p2 = exp047 / "p2" / f"{f}.json"
    if p2.exists():
        m2, z2 = json.loads(p2.read_text()), np.load(exp047 / "p2" / f"{f}.npz")
        out["p2"] = (
            m2["A"]["dinov2g/k10"]["cell"],
            {"P2": z2["A/dinov2g/k10/P2"].astype(np.float64)},
        )
    return out, meta


def save(out: Path, rep: str, G: list[torch.Tensor], best: int, extra: dict, info: dict) -> None:
    f = rep.replace("/", "__")
    arr = {
        "G": torch.stack(G).float().numpy(),
        "G0": G[0].numpy(),
        "Gb": G[best].numpy(),
        **{k: v.numpy() for k, v in extra.items()},
    }
    np.savez_compressed(out / f"{f}.npz", **arr)
    (out / f"{f}.json").write_text(json.dumps(info, indent=1))


def check(info: dict, kind: str) -> None:
    worst = max(
        (v["off"] for r in info.get("reproduce", {}).values() for v in r.values()), default=0.0
    )
    log(f"{info['rep']}: largest change of a mean overlap against exp-047 {worst:.5f}")
    if worst > TOL[kind]:
        raise SystemExit(
            f"{info['rep']}: features do not reproduce exp-047 ({worst:.5f} > {TOL[kind]})"
        )


def run_lexical(a, d, texts, base, dirs, row, vis) -> None:
    enc = R47.Lexical(d.all_texts(), a.exp029, a.vectors, a.out)
    for rep, layers in enc(texts).items():
        x = layers[0]
        info = {"rep": rep, "best": 0, "items": len(base), "texts": len(texts)}
        if not a.limit:
            st, _ = stored_scores(a.exp047, rep)
            info["reproduce"] = {
                k: reproduce(d, x, vis[j], base, dirs, row, s) for k, ((_, j), s) in st.items()
            }
        save(a.out, rep, [gram(x, base, dirs)], 0, {}, info)
        check(info, "lexical")


def run_llm(a, d, texts, base, dirs, row, vis, rep: str) -> None:
    st, meta = stored_scores(a.exp047, rep)
    best = st["main"][0][0]
    enc = R47.LLM(rep, [], a.tokens, meta["clamp"])
    f = enc._raw(texts)  # [T, layers, d] float32, CPU
    c = enc.clamp
    G, info = (
        [],
        {
            "rep": rep,
            "best": best,
            "layers": f.shape[1],
            "clamp": c,
            "items": len(base),
            "texts": len(texts),
            "reproduce": {},
        },
    )
    for layer in range(f.shape[1]):
        x = F.normalize(f[:, layer].to(DEV).clamp(-c, c), dim=-1)
        G.append(gram(x, base, dirs))
        for k, ((i, j), s) in st.items() if not a.limit else ():
            if i == layer:
                info["reproduce"][k] = reproduce(d, x.cpu(), vis[j], base, dirs, row, s)
    y = f[:, best].clamp(-c, c).double()
    pool = np.unique(
        np.concatenate([base, dirs[:, 3:].ravel()])
    )  # the five captions of every pool image
    mu, sd = y[pool].mean(0), y[pool].std(0).clamp(min=1e-8)
    Gz = gram(F.normalize((y - mu) / sd, dim=-1), base, dirs)
    del f, y
    save(a.out, rep, G, best, {"Gz": Gz}, info)
    check(info, "llm")
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    h = (
        Path("/root/hf-scratch/hub") / f"models--{rep.replace('/', '--')}"
    )  # container disk only, never the volume
    for q in (h, h.parent.parent / h.name):  # the loader caches under HF_HOME itself
        if q.exists() and not q.is_symlink():
            shutil.rmtree(q, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reps", type=lambda s: s.split(","), required=True)
    for x in ("texts", "exp047", "e1", "exp029", "vectors", "out"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=5000)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    d = R47.Data(a.texts, a.limit)
    texts, base, dirs = rows(d)
    row = {t: i for i, t in enumerate(texts)}
    vis = R47.vision(a.e1, len(d.five[0]), d.files)["dinov2g"]
    log(f"{len(d.items)} items, {len(texts)} captions, {len(d.pool)} images")
    for rep in a.reps:
        names = R47.LEX if rep == "lexical" else [rep]
        if all((a.out / f"{r.replace('/', '__')}.json").exists() for r in names):
            log(f"{rep}: already there")
            continue
        run_lexical(a, d, texts, base, dirs, row, vis) if rep == "lexical" else run_llm(
            a, d, texts, base, dirs, row, vis, rep
        )


if __name__ == "__main__":
    main()
