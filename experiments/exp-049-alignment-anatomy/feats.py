"""exp-049: readers and vision features for the local anatomy analyses (COCO caption 1, n = 5000).

Readers (rows l2-normalised, float32):
- counts: E1's raw word counts; tfidf_wt: 1 + log tf times WikiText-103 IDF ln((1 + N)/(1 + df)) + 1 (E1's rung);
- per LLM (one per family): its E1 best layer for mutual 10-NN against DINOv2 ('<short>'), and layer 0 ('<short>_emb'),
  from exp-039's caption-1 features (same reader as E1 up to the clamp value, see exp-048).
Vision: E1's prepared layers (exp-016 `prepared_layers`); each model at the layer most often chosen by E1's
10-NN cells of the LLMs above.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FEAT = RES / "exp-049-alignment-anatomy" / "features"
LLMS = {
    "bloomz": "bigscience/bloomz-7b1",
    "ollama": "openlm-research/open_llama_7b",
    "llama3": "NousResearch/Meta-Llama-3.1-8B",
    "qwen": "Qwen/Qwen2.5-7B",
    "gemma": "unsloth/gemma-2-9b",
}
VIS = ["dinov2g", "maeh", "ijepah", "augregl", "cliph"]
NOCAP = VIS[:4]


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def e1_rows() -> dict:
    out = {}
    for f in (RES / "exp-036-regime-ladder").glob("rows-*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("dataset") == "coco" and r.get("set") == "c1" and r.get("role", "eval") == "eval":
                out.setdefault((r["rung"], r["target"]), r)
    return out


def texts() -> list[str]:
    return pd.read_parquet(RES / "exp-036-regime-ladder" / "data" / "captions_coco_eval.parquet")["c1"].tolist()


def lexical(t: list[str]) -> dict[str, torch.Tensor]:
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(lowercase=True, dtype=np.float32)
    x = cv.fit_transform(t)
    words = cv.get_feature_names_out()
    z = json.loads((RES / "exp-043-lexical-ladder" / "wikitext103_df.json").read_text())
    idf = np.array([np.log((1 + z["N"]) / (1 + z["df"].get(w, 0.0))) + 1 for w in words], dtype=np.float32)
    sub = x.copy()
    sub.data = 1 + np.log(sub.data)
    out = {"counts": x.toarray(), "tfidf_wt": sub.multiply(idf[None]).toarray()}
    return {k: F.normalize(torch.tensor(v, dtype=torch.float32), dim=1) for k, v in out.items()}


def llms(rows: dict) -> dict[str, torch.Tensor]:
    out = {}
    for short, repo in LLMS.items():
        f = torch.load(FEAT / f"llm__{repo.replace('/', '__')}.pt", weights_only=False)
        idx = f["layer_idx"]
        best = rows[f"{repo}/intact", "dinov2g"]["cells"]["knn10"][0]
        out[short] = f["layers"][:, idx.index(best)].float()
        out[f"{short}_emb"] = f["layers"][:, idx.index(0)].float()
    return out


def vision(rows: dict) -> dict[str, torch.Tensor]:
    M16 = _module("exp016_measure", ROOT / "experiments" / "exp-016-positive-controls" / "measure.py")
    out = {}
    for key in VIS:
        layers, _ = M16.prepared_layers(FEAT / f"vision__{key}.pt")
        picks = [rows[f"{r}/intact", key]["cells"]["knn10"][1] for r in LLMS.values()]
        out[key] = layers[max(set(picks), key=picks.count)].float()
    return out


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    from geoprh.metrics import knn_indices

    return knn_indices(x.float(), k, tie_seed=0)


def mutual(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Per-item overlap of two neighbour lists [n, k]."""
    k = a.shape[1]
    return np.array([len(set(x) & set(y)) / k for x, y in zip(a.tolist(), b.tolist())])
