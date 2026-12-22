"""exp-052: caption sets, word-disjoint candidates, neighbour lists and the shared-permutation scorer."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp-036-regime-ladder"))
import run as R36  # noqa: E402
import scorer as SC  # noqa: E402

KS = (10, 100)
SETS = ["wit/orig", "coco/c1", "docci/dfull", "wit/gfull", "docci/ds1", "wit/gs1"]
DISJOINT = ["wit/orig", "coco/c1", "docci/ds1", "wit/gs1"]  # almost every pair of long descriptions shares a word
FIRST = {"docci/ds1": "docci/dfull", "wit/gs1": "wit/gfull"}  # first sentence of the long description
EXTRA = ["bigscience/bloomz-560m", "bigscience/bloomz-1b1", "bigscience/bloomz-3b", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-3B",
         "unsloth/Llama-3.2-1B", "huggyllama/llama-7b", "openlm-research/open_llama_13b", "huggyllama/llama-13b"]  # fmt: skip
VISION = [*R36.PREP.VISION, "dinov3h"]
DINOV3 = "vit_huge_plus_patch16_dinov3.lvd1689m"
QWEN3 = "Qwen/Qwen3-Embedding-8B"
log = R36.log

# ---------------------------------------------------------------- captions

SPLIT = re.compile(r"""(?<=[.!?])["'”’)\]]*\s+""")
ABBREV = re.compile(r"(?:\b(?:St|Mr|Mrs|Ms|Dr|Jr|Sr|Mt|Ft|No|vs|Prof|Gen|Col|Lt|Capt|Rev|Sgt|Co|Inc|Ltd|approx|ca|c|v|i\.e|e\.g|a\.m|p\.m)|\b[A-Za-z])\.$")
MIN_WORDS = 5


def first_sentence(text: str) -> str:
    """Text up to the first sentence end that is not an abbreviation or an initial and leaves at least MIN_WORDS words."""
    text = " ".join(text.split())
    for m in SPLIT.finditer(text):
        head = text[: m.start()]
        if len(head.split()) >= MIN_WORDS and not ABBREV.search(head):
            return text[: m.end()].strip()
    return text


def texts_of(e1: Path, key: str, limit: int | None = None) -> list[str]:
    ds, c = FIRST.get(key, key).split("/")
    t = R36.captions(argparse.Namespace(data=e1 / "data"), ds, "eval")[c].tolist()[:limit]
    return [first_sentence(x) for x in t] if key in FIRST else t


def allowed_for(key: str, texts: list[str], cond: str) -> torch.Tensor:
    """[n, n] bool on the CPU: may j be a neighbour of i? `all`: every other item; `disjoint`: no shared content stem."""
    if cond == "all":
        return ~torch.eye(len(texts), dtype=torch.bool)
    R40 = R36._module("exp040", ROOT / "exp-040-beyond-words" / "beyond_words.py")
    return torch.from_numpy(R40.disjoint_mask(texts)[0])


# ---------------------------------------------------------------- neighbours


@torch.no_grad()
def knn_within(x: torch.Tensor, allowed: torch.Tensor, k: int = 100, tie_seed: int = 0, chunk: int = 2048) -> torch.Tensor:
    """[n, k] int64: nearest rows of x (cosine, unit rows) among the allowed columns. Ties are broken as in
    `geoprh.metrics.knn_indices`: a stable sort after one fixed random reordering of rows and columns."""
    n = x.shape[0]
    p = torch.randperm(n, generator=torch.Generator().manual_seed(tie_seed)).to(x.device)
    xp, out = x[p], torch.empty(n, k, dtype=torch.long, device=x.device)
    for s in range(0, n, chunk):
        sim = xp[s : s + chunk] @ xp.T
        sim.masked_fill_(~allowed[p[s : s + chunk]][:, p], float("-inf"))
        out[s : s + chunk] = sim.sort(dim=1, descending=True, stable=True).indices[:, :k]
    res = torch.empty_like(out)
    res[p] = p[out]
    return res


def lists_for(layers, masks: dict) -> dict:
    """condition -> [L, n, 100] int16 lists on the CPU. layers: iterable of [n, d], normalised here."""
    out = {c: [] for c in masks}
    for x in layers:
        u = R36._dense_unit(x.float() if torch.is_tensor(x) else x).cuda()
        for c, m in masks.items():
            out[c].append(knn_within(u, m).short().cpu())
        del u
    return {c: torch.stack(v) for c, v in out.items()}


# ---------------------------------------------------------------- scores


@torch.no_grad()
def grids(idx: torch.Tensor, ranks: torch.Tensor, chunk: int = 48) -> torch.Tensor:
    """Mean overlap [2, L] of lists idx [L, n, 100] with one vision layer's ranks [n, n] (100 beyond the 100 nearest)."""
    L, n, k = idx.shape
    out = []
    for s in range(0, L, chunk):
        part = idx[s : s + chunk]
        r = ranks.gather(1, part.permute(1, 0, 2).reshape(n, -1).long()).view(n, len(part), k)
        out.append(torch.stack([(r[:, :, :q] < q).sum((0, 2)) / (n * q) for q in KS]))
    return torch.cat(out, 1).double()


def ranks_of(sim: torch.Tensor, allowed: torch.Tensor, perm: torch.Tensor | None = None) -> torch.Tensor:
    """Text item i is paired with image perm[i]; `allowed` belongs to the captions and stays in place."""
    q = sim.clone() if perm is None else sim[perm][:, perm]
    top = q.masked_fill_(~allowed, float("-inf")).topk(100, dim=1).indices
    r = torch.full(sim.shape, 100, dtype=torch.int16, device=sim.device)
    return r.scatter_(1, top, torch.arange(100, dtype=torch.int16, device=sim.device).expand_as(top).contiguous())


@torch.no_grad()
def score_all(idx: torch.Tensor, vis: list, allowed: torch.Tensor, perms: int, seed: int = 0) -> dict:
    """Every text layer of every representation (idx [L, n, 100], concatenated) against one vision model.
    grid [2, L, Lv]; null [perms, 2, L]: per permutation and text layer, the maximum over vision layers. The null of a
    representation's maximum is the maximum of `null` over its layers."""
    n = allowed.shape[0]
    sims = [u @ u.T for u in vis]
    grid = torch.stack([grids(idx, ranks_of(s, allowed)) for s in sims], -1)
    gen, null = torch.Generator().manual_seed(seed), []
    for _ in range(perms):
        p = torch.randperm(n, generator=gen).to(allowed.device)
        null.append(torch.stack([grids(idx, ranks_of(s, allowed, p)) for s in sims], -1).max(-1).values.cpu())
    return {"grid": grid.cpu(), "null": torch.stack(null)}


@torch.no_grad()
def overlaps(idx: torch.Tensor, ranks: torch.Tensor, k: int) -> torch.Tensor:
    """Per-item overlap [n] of one list [n, 100]."""
    return (ranks.gather(1, idx[:, :k].long()) < k).float().mean(1)


# ---------------------------------------------------------------- vision features


def vision_index(e1: Path, activations: Path) -> dict:
    index = json.loads((e1 / "data/vision_index.json").read_text())
    for ds in ("wit", "coco", "docci"):
        index[f"dinov3h/{ds}_eval"] = str(activations / DINOV3 / f"{ds}_eval_7blocks" / "features.pt")
    return index


def vision_layers(e1: Path, activations: Path, key: str, ds: str, limit=None) -> tuple[list, list]:
    M16 = R36._module("exp016_measure", ROOT / "exp-016-positive-controls" / "measure.py")
    layers, names = M16.prepared_layers(Path(vision_index(e1, activations)[f"{key}/{ds}_eval"]))
    return [F.normalize(x[:limit].float(), dim=-1) for x in layers[:7]], names[:7]


def feature_dir(activations: Path, repo: str, key: str) -> Path:
    ds, c = key.split("/")
    return activations / repo.replace("/", "__") / f"{ds}_eval_{c}"


def append(path: Path, rows: list[dict]) -> None:
    with path.open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
