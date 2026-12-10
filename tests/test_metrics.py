"""E0 checks of geoprh.metrics: upstream definitions, exact null, ties, large-n CPU numerics,
and one stored exp-033 cell (skipped when its local features are absent)."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from geoprh import layer_calibration as lc
from geoprh import metrics as mt
from geoprh.prh_alignment import M as UP  # platonic-rep metrics (Huh et al. 2024)

ROOT = Path(__file__).resolve().parents[1]


def _pair(n, d1, d2, seed, shared=0.8):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 16, generator=g)
    x = shared * z @ torch.randn(16, d1, generator=g) + torch.randn(n, d1, generator=g) + 1.0
    y = z @ torch.randn(16, d2, generator=g) + torch.randn(n, d2, generator=g) + 0.5
    return F.normalize(x, dim=-1), F.normalize(y, dim=-1)


def test_cka_matches_platonic_rep_and_gram_form():
    x, y = _pair(300, 40, 70, 0)
    ref = UP.AlignmentMetrics.cka(x.double(), y.double())  # biased HSIC, +1e-6 in the denominator
    assert abs(mt.cka_linear(x, y) - ref) < 1e-5
    wide = torch.cat([x, torch.zeros(300, 400)], 1)  # d > n takes the Gram path, same value
    assert abs(mt.cka_linear(wide, y) - mt.cka_linear(x, y)) < 1e-12


def test_cka_null_is_the_permutation_mean():
    x, y = _pair(200, 30, 50, 1, shared=0.0)
    g = torch.Generator().manual_seed(0)
    vals = torch.tensor([mt.cka_linear(x, y[torch.randperm(200, generator=g)]) for _ in range(400)])
    se = float(vals.std() / 400**0.5)
    assert abs(float(vals.mean()) - mt.cka_null(x, y)) < 4 * se
    assert abs(mt.cka_calibrated(x, y) - (mt.cka_linear(x, y) - mt.cka_null(x, y))) < 1e-12


def test_mutual_knn_matches_platonic_rep():
    x, y = _pair(400, 32, 48, 2)
    ref = UP.AlignmentMetrics.mutual_knn(x, y, 10)
    assert abs(mt.mutual_knn(x, y, 10) - ref) < 1e-6  # upstream averages in float32
    assert abs(mt.mutual_knn(x, y, 10, tie_seed=3) - ref) < 1e-6  # no ties: seed is irrelevant


def test_ties_are_broken_by_seed_not_row_order():
    # 6 identical rows: every row's neighbours are exact ties; index order always picks the first rows
    x = F.normalize(torch.ones(6, 4), dim=-1)
    by_index = mt.knn_indices(x, 2)
    assert by_index[5].tolist() == [0, 1]
    picks = {tuple(sorted(mt.knn_indices(x, 2, tie_seed=s)[5].tolist())) for s in range(20)}
    assert len(picks) > 1
    assert all(5 not in p for p in picks)  # self is never a neighbour
    assert torch.equal(mt.knn_indices(x, 2, tie_seed=7), mt.knn_indices(x, 2, tie_seed=7))


def test_layer_calibration_cka_is_exact_on_cpu_at_large_n():
    # the case that failed before E0: n = 10240, one thread, float32 flattened product (-29%)
    x, y = _pair(10240, 64, 96, 4)
    a, b = lc.build_cache(x[:, None], k=10), lc.build_cache(y[:, None], k=10)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        got = float(lc.scores(a, b)["cka_lin"][0, 0])
    finally:
        torch.set_num_threads(threads)
    assert abs(got - mt.cka_linear(x, y)) < 1e-5


FEATS = ROOT / "results/exp-033-meaning-reorder"


@pytest.mark.skipif(not (FEATS / "feats").exists(), reason="exp-033 features are local only")
def test_reproduces_stored_exp033_cell():
    """open_llama_7b x DINOv2-g on swap_exact, P1, at the stored text layers, all 7 ViT layers."""
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("m16", ROOT / "experiments/exp-016-positive-controls/measure.py")
    m16 = module_from_spec(spec)
    spec.loader.exec_module(m16)
    feats = torch.load(FEATS / "feats/openlm-research__open_llama_7b__swap_exact.pt", weights_only=False)
    obj = torch.load(FEATS / "vit/dino.pt", weights_only=False)
    vit, _ = m16.prepared_layers(FEATS / "vit/dino.pt")
    pos = {f: i for i, f in enumerate(obj["files"])}
    idx = torch.as_tensor([pos[f] for f in feats["files"]])
    row = next(
        r
        for r in map(json.loads, (FEATS / "rows.jsonl").read_text().splitlines())
        if r["set"] == "swap_exact" and r["rung"] == "openlm-research/open_llama_7b"
        and r["condition"] == "P1" and r["target"] == "dino"
    )
    assert row["n"] == len(idx)
    worst = 0.0
    for li in feats["layers"]:
        t = feats["P1"][li].float()  # stored as float16 after the PRH clamp and l2 norm
        for vj, v in enumerate(vit):
            stored = row["cka"][li][vj] - row["cka_mu0"][li][vj]
            worst = max(worst, abs(mt.cka_calibrated(t, v[idx]) - stored))
            k10 = row["knn"]["10"][li][vj] - row["knn_mu0"]["10"]
            worst = max(worst, abs(mt.mutual_knn(t, v[idx], 10) - mt.mutual_knn_null(len(idx), 10) - k10))
    assert worst < 2e-3  # float16 storage of the text features; the README reports 3-decimal agreement
