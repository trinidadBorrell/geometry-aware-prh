import os
import argparse 
import glob

import torch
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm

import metrics
from tasks import get_models, READABLE_NAMES
from pprint import pprint

from utils import *

# Copied over from PRH directory.


def compute_score(x_feats, y_feats, metric="mutual_knn", topk=10, dist=None, normalize=True, null_calibration=True, num_permutations=200, quantile=0.95, later_layers=False, seed=0):
    """
    Scores every (x layer, y layer) cell, then null-calibrates ALL cells.
    Args:
        x_feats, y_feats: tensors of shape N x L x D, or lists of N x D tensors (one per layer)
    Returns:
        alignment_scores: (Lx, Ly) for scalar metrics, (Lx, Ly, *score_shape) for vector metrics
                          (e.g. (Lx, Ly, N-1) for mutual_knn_all_k). Skipped cells are NaN.
        null_max: per cell, the maximum null score over all permutations (per k for vector metrics).
                  Same shape as alignment_scores; skipped cells are NaN. None if null_calibration is False.
                  Only this max is kept; the full (P, cells, ...) null is never stored.
    """
    if isinstance(x_feats, torch.Tensor):
        x_feats = [x_feats[:, i, :] for i in range(x_feats.shape[1])]

    if isinstance(y_feats, torch.Tensor):
        y_feats = [y_feats[:, j, :] for j in range(y_feats.shape[1])]

    def prep(f):
        return F.normalize(f, p=2, dim=-1) if normalize else f

    def skip(i, j):
        # if using later layers only, restrict to relative depth > 0.5
        return later_layers and (i <= len(x_feats) // 2 or j <= len(y_feats) // 2)

    cells = [(i, j) for i in range(len(x_feats)) for j in range(len(y_feats)) if not skip(i, j)]
    assert len(cells) > 0, "no layer pairs to evaluate"

    kwargs = {}
    if 'knn' in metric and 'all_k' not in metric:
        kwargs['topk'] = topk
    if 'nd' in metric:
        assert dist is not None, 'dist must be defined'
        kwargs['cutoff'] = dist

    # ---- true scores for every cell ----
    alignment_scores = None
    for i, j in cells:
        score = metrics.AlignmentMetrics.measure(metric, prep(x_feats[i]), prep(y_feats[j]), **kwargs)
        score = score.detach().cpu().numpy() if isinstance(score, torch.Tensor) else np.asarray(score)
        if alignment_scores is None:
            alignment_scores = np.full((len(x_feats), len(y_feats)) + score.shape, np.nan)
        alignment_scores[i, j] = score

    # ---- null for ALL cells: per cell, keep only the max over permutations ----
    null_max = None
    if null_calibration:
        null_max = np.full(alignment_scores.shape, np.nan)
        n = x_feats[0].shape[0]
        g = torch.Generator().manual_seed(seed)
        perms = torch.stack([torch.randperm(n, generator=g) for _ in range(num_permutations)])
        for i, j in tqdm(cells, desc="null", leave=False):
            null_cell = metrics.null_calibrate(
                metric, prep(x_feats[i]), prep(y_feats[j]),
                topk=topk, dist=dist, num_permutations=num_permutations,
                quantile=quantile, perms=perms,
            )['null_scores']                     # (P,) or (P, N-1)
            null_max[i, j] = np.max(null_cell, axis=0)   # max over permutations -> () or (N-1,)

    return alignment_scores, null_max


# ---------------------------------------------------------------------------------------------
# Held-out layer selection and fixed-depth layer control for mutual_knn_all_k
#
# Neighbors are always found among all N items, so curves stay on the same N as the full-sample
# run. Only the
# QUERY items are split: each split assigns half of the items to group A and the rest to group B,
# and the mutual-kNN curve is averaged over the queries of each group separately.
# A layer pair is selected on one half (largest area under NC = mean_k (raw - k/(N-1)), the same
# rule as the in-sample selection) and its curve is read on the other half; both directions, for
# every split. As a selection-free control, layers at fixed relative depths are also scored.
# The null is the closed form k/(N-1) (exact for a uniform permutation), so no permutations run.
# ---------------------------------------------------------------------------------------------

def mutual_knn_all_k_grouped(feats_A, feats_B, groups, chunk=512):
    """
    Mutual-kNN overlap for every k = 1..N-1, averaged separately over several sets of query items.
    Args:
        feats_A, feats_B: (N, D_a), (N, D_b) L2-normalized features of the same N items
        groups: (G, N) 0/1 tensor; row g marks the query items averaged into group g
    Returns:
        (G, N-1) float64 tensor; entry [g, k-1] is the mean over queries i in group g of
        |kNN_A(i) ∩ kNN_B(i)| / k. With a single all-ones group this equals
        AlignmentMetrics.mutual_knn_all_k.
    """
    n = feats_A.shape[0]
    device = feats_A.device
    groups = groups.to(device=device, dtype=torch.float64)
    total = torch.zeros(groups.shape[0], n + 1, dtype=torch.float64, device=device)  # index = k
    ones = torch.ones(1, dtype=torch.int32, device=device)

    def ranks(feats, rows):
        # rank 1 = nearest neighbor; the item itself is forced to rank N
        sim = feats[rows] @ feats.T
        b = rows.shape[0]
        sim[torch.arange(b, device=device), rows] = float("-inf")
        order = sim.argsort(dim=1, descending=True, stable=True)
        r = torch.empty_like(order)
        r.scatter_(1, order, torch.arange(1, n + 1, device=device).expand(b, n).contiguous())
        return r

    for s in range(0, n, chunk):
        rows = torch.arange(s, min(s + chunk, n), device=device)
        m = torch.maximum(ranks(feats_A, rows), ranks(feats_B, rows))   # item is in both top-k iff m <= k
        counts = torch.zeros(rows.shape[0], n + 1, dtype=torch.int32, device=device)
        counts.scatter_add_(1, m, ones.expand_as(m).contiguous())
        overlap = counts.cumsum(dim=1).to(torch.float64)                 # (b, n+1): overlap at each k
        total += groups[:, rows] @ overlap

    k = torch.arange(1, n, device=device, dtype=torch.float64)
    return total[:, 1:n] / (groups.sum(dim=1, keepdim=True) * k)


def heldout_layer_selection(x_feats, y_feats, n_splits=10, seed=0, depths=(0.5, 0.75, 1.0),
                       later_layers=False, normalize=True):
    """
    Args:
        x_feats, y_feats: N x L x D tensors or lists of N x D tensors (one per layer); axis 0 of the
                          outputs follows x_feats, as in compute_score
        n_splits: number of random half splits of the query items
        depths: relative depths for the selection-free check; depth d uses layer round(d * (L-1))
        later_layers: if True, selection is restricted to cells with relative depth > 0.5 on both
                      sides (same rule as compute_score). Curves are computed for every cell.
    Returns a dict (all numpy):
        scores:            (Lx, Ly, N-1) full-sample mutual kNN, identical to mutual_knn_all_k
        area_halves:       (Lx, Ly, 2*n_splits) area under NC for each half; half 2s is A of split s,
                           half 2s+1 is B
        selectable:        (Lx, Ly) bool, cells the selection may choose
        split_masks:       (2*n_splits, N) bool query masks
        cell_full:         (2,) cell chosen on all items (in-sample selection)
        cells_heldout:     (n_splits, 2, 2) cell chosen on half h of split s ...
        curves_heldout:    (n_splits, 2, N-1) ... and its curve on the OTHER half
        curves_selfhalf:   (n_splits, 2, N-1) ... and its curve on the half it was chosen on
        depths, cells_depth (D, 2), curves_depth (D, N-1): fixed-relative-depth control cells, all items
    """
    if isinstance(x_feats, torch.Tensor):
        x_feats = [x_feats[:, i, :] for i in range(x_feats.shape[1])]
    if isinstance(y_feats, torch.Tensor):
        y_feats = [y_feats[:, j, :] for j in range(y_feats.shape[1])]

    def prep(f):
        return F.normalize(f, p=2, dim=-1) if normalize else f

    Lx, Ly = len(x_feats), len(y_feats)
    n = x_feats[0].shape[0]
    q = np.arange(1, n) / (n - 1)                                        # exact null mean

    g = torch.Generator().manual_seed(seed)
    masks = torch.zeros(2 * n_splits, n, dtype=torch.bool)
    for s in range(n_splits):
        perm = torch.randperm(n, generator=g)
        masks[2 * s, perm[: n // 2]] = True
        masks[2 * s + 1, perm[n // 2:]] = True
    sizes = masks.sum(dim=1).double().numpy()

    selectable = np.ones((Lx, Ly), dtype=bool)
    if later_layers:
        selectable[: Lx // 2 + 1, :] = False
        selectable[:, : Ly // 2 + 1] = False

    curves = np.full((Lx, Ly, 2 * n_splits, n - 1), np.nan, dtype=np.float32)
    for i in tqdm(range(Lx), desc="held-out layer selection", leave=False):
        xi = prep(x_feats[i])
        for j in range(Ly):
            curves[i, j] = mutual_knn_all_k_grouped(xi, prep(y_feats[j]), masks).cpu().numpy()

    # the two halves of any split cover all items, so split 0 gives the full-sample curve
    scores = (curves[:, :, 0] * sizes[0] + curves[:, :, 1] * sizes[1]) / n
    area = np.mean(curves - q, axis=-1)                                  # (Lx, Ly, 2S)
    area_full = np.where(selectable, np.mean(scores - q, axis=-1), -np.inf)

    def pick(a):
        return np.unravel_index(np.argmax(np.where(selectable, a, -np.inf)), a.shape)

    cells_heldout = np.zeros((n_splits, 2, 2), dtype=int)
    curves_heldout = np.zeros((n_splits, 2, n - 1), dtype=np.float32)
    curves_selfhalf = np.zeros((n_splits, 2, n - 1), dtype=np.float32)
    for s in range(n_splits):
        for h in range(2):
            sel, ev = 2 * s + h, 2 * s + (1 - h)
            i, j = pick(area[:, :, sel])
            cells_heldout[s, h] = (i, j)
            curves_heldout[s, h] = curves[i, j, ev]
            curves_selfhalf[s, h] = curves[i, j, sel]

    cells_depth = np.array([(int(round(d * (Lx - 1))), int(round(d * (Ly - 1)))) for d in depths])
    curves_depth = np.stack([scores[i, j] for i, j in cells_depth])

    return dict(
        scores=scores, area_halves=area, selectable=selectable, split_masks=masks.numpy(),
        cell_full=np.array(np.unravel_index(np.argmax(area_full), area_full.shape)),
        cells_heldout=cells_heldout, curves_heldout=curves_heldout, curves_selfhalf=curves_selfhalf,
        depths=np.array(depths), cells_depth=cells_depth, curves_depth=curves_depth,
        n_splits=n_splits, seed=seed,
    )


def layer_control_report(res):
    """One-line summary: how stable the selection is and how much in-sample selection inflates kappa."""
    n = res["scores"].shape[-1] + 1
    q = np.arange(1, n) / (n - 1)
    x = q[:-1]

    def kappa_at(curve, v):
        kap = (curve[:-1] - x) / (1 - x)
        return float(np.interp(v, x, kap))

    full = res["scores"][tuple(res["cell_full"])]
    same = np.mean([(c == res["cell_full"]).all() for c in res["cells_heldout"].reshape(-1, 2)])
    out = [f"full-sample cell {tuple(int(v) for v in res['cell_full'])}, held-out picks it in {same:.0%} of half-splits"]
    for v in (0.01, 0.1, 0.3):
        ho = np.mean([kappa_at(c, v) for c in res["curves_heldout"].reshape(-1, n - 1)])
        sh = np.mean([kappa_at(c, v) for c in res["curves_selfhalf"].reshape(-1, n - 1)])
        out.append(f"kappa@{v}: full {kappa_at(full, v):.3f} / selected-half {sh:.3f} / held-out {ho:.3f}")
    for d, c, cur in zip(res["depths"], res["cells_depth"], res["curves_depth"]):
        out.append(f"depth {d}: cell {tuple(int(v) for v in c)} kappa@0.01 {kappa_at(cur, 0.01):.3f} kappa@0.3 {kappa_at(cur, 0.3):.3f}")
    return "; ".join(out)


def subsample_uncertainty(x_feats, y_feats, subsample_size=1024, n_subsamples=100, seed=0,
                          depths=(0.5, 0.75, 1.0), class_counts=(16, 32), class_sources=("x", "y"),
                          class_perms=5, later_layers=False, normalize=True):
    """
    Sampling uncertainty of the N = subsample_size results, from random subsets (without replacement)
    of a larger pool of items. Resampling with replacement would duplicate items, and a duplicate is
    every item's nearest neighbor, so subsets are drawn instead.

    Each subset repeats the full pipeline: mutual kNN for every layer pair, layer-pair selection by
    area under NC (so selection variability is included), the fixed-depth cells, and optionally the
    within-class null for the selected pair with k-means classes fitted on that subset.

    Args:
        x_feats, y_feats: N_pool x L x D tensors or lists of N_pool x D tensors; axis 0 of cells
                          follows x_feats, as in compute_score
        class_counts: numbers of classes for the within-class null; empty to skip it
        class_sources: as in class_structure_control.py, "x" = language-side clusters, "y" = vision-side
                       clusters; compute_alignment passes (vision, language), so "x" clusters y_feats
    Returns a dict (numpy):
        subsets (B, n) item indices; cells_selected (B, 2); curves_selected (B, n-1);
        depths, cells_depth (D, 2), curves_depth (B, D, n-1);
        class_keys ["source|C"], null_within (B, len(class_keys), n-1) mean over class_perms
    """
    from class_structure_control import spherical_kmeans, class_permutations, null_curves

    if isinstance(x_feats, torch.Tensor):
        x_feats = [x_feats[:, i, :] for i in range(x_feats.shape[1])]
    if isinstance(y_feats, torch.Tensor):
        y_feats = [y_feats[:, j, :] for j in range(y_feats.shape[1])]

    def prep(f):
        return F.normalize(f, p=2, dim=-1) if normalize else f

    Lx, Ly = len(x_feats), len(y_feats)
    pool = x_feats[0].shape[0]
    n = subsample_size
    assert n < pool, f"subsample size {n} must be smaller than the pool of {pool} items"
    q = np.arange(1, n) / (n - 1)

    selectable = np.ones((Lx, Ly), dtype=bool)
    if later_layers:
        selectable[: Lx // 2 + 1, :] = False
        selectable[:, : Ly // 2 + 1] = False
    cells_depth = np.array([(int(round(d * (Lx - 1))), int(round(d * (Ly - 1)))) for d in depths])
    class_keys = [f"{s}|{c}" for s in class_sources for c in class_counts]

    g = torch.Generator().manual_seed(seed)
    subsets = np.zeros((n_subsamples, n), dtype=np.int32)
    cells_selected = np.zeros((n_subsamples, 2), dtype=int)
    curves_selected = np.zeros((n_subsamples, n - 1), dtype=np.float32)
    curves_depth = np.zeros((n_subsamples, len(depths), n - 1), dtype=np.float32)
    null_within = np.zeros((n_subsamples, len(class_keys), n - 1), dtype=np.float32)

    for b in tqdm(range(n_subsamples), desc="subsamples", leave=False):
        idx = torch.randperm(pool, generator=g)[:n].sort().values
        subsets[b] = idx.numpy()
        idx = idx.to(x_feats[0].device)
        xs = [prep(f[idx]) for f in x_feats]
        ys = [prep(f[idx]) for f in y_feats]
        ones = torch.ones(1, n, device=idx.device)

        curves = np.full((Lx, Ly, n - 1), np.nan, dtype=np.float32)
        for i in range(Lx):
            for j in range(Ly):
                curves[i, j] = mutual_knn_all_k_grouped(xs[i], ys[j], ones)[0].cpu().numpy()
        area = np.where(selectable, np.mean(curves - q, axis=-1), -np.inf)
        i, j = np.unravel_index(np.argmax(area), area.shape)
        cells_selected[b] = (i, j)
        curves_selected[b] = curves[i, j]
        curves_depth[b] = np.stack([curves[a, c] for a, c in cells_depth])

        for kk, key in enumerate(class_keys):
            src, C = key.split("|")
            feats = ys[j] if src == "x" else xs[i]
            labels = spherical_kmeans(feats, int(C), n_init=3, seed=seed + b)
            perms = class_permutations(labels, class_perms, g)
            null_within[b, kk] = null_curves(xs[i], ys[j], perms).mean(0)

    return dict(
        subsets=subsets, subsample_size=n, pool_size=pool, cells_selected=cells_selected,
        curves_selected=curves_selected, depths=np.array(depths), cells_depth=cells_depth,
        curves_depth=curves_depth, class_keys=class_keys, null_within=null_within,
        class_perms=class_perms, seed=seed,
    )


def uncertainty_report(res, points=(0.01, 0.1, 0.3)):
    """One-line summary: selection stability and 95% intervals of kappa (and kappa beyond class)."""
    n = res["subsample_size"]
    x = (np.arange(1, n) / (n - 1))[:-1]

    def kappa(curves, ref=None):
        ref = x if ref is None else ref[..., :-1]
        return (curves[..., :-1] - ref) / (1 - ref)

    def interval(k):
        vals = np.stack([np.interp(points, x, row) for row in k])
        lo, mid, hi = np.percentile(vals, [2.5, 50, 97.5], axis=0)
        return " ".join(f"{p}: {m:.3f} [{a:.3f}, {c:.3f}]" for p, a, m, c in zip(points, lo, mid, hi))

    cells, counts = np.unique(res["cells_selected"], axis=0, return_counts=True)
    top = cells[np.argmax(counts)]
    out = [f"selected cell {tuple(int(v) for v in top)} in {counts.max() / counts.sum():.0%} of subsets",
           "kappa " + interval(kappa(res["curves_selected"]))]
    for kk, key in enumerate(res["class_keys"]):
        out.append(f"kappa beyond class {key} " + interval(kappa(res["curves_selected"], res["null_within"][:, kk])))
    return "; ".join(out)


def compute_alignment(
        x_feat_paths, 
        y_feat_paths, 
        metric, 
        topk, 
        dist, 
        num_permutations, 
        quantile,  
        later_layers, 
        out_dir,
        null_calibration=True, 
        precise=True,
        n=None,
        layer_control=False,
        heldout_splits=10,
        control_depths=(0.5, 0.75, 1.0),
        seed=0,
        uncertainty=False,
        subsample_size=1024,
        n_subsamples=100,
        class_counts=(16, 32),
        class_perms=5,
    ):
    """
    Args:
        x_feat_paths: list of paths to x features
        y_feat_paths: list of paths to y features
        metric: the metric to use
        topk: the number of nearest neighbors to use (specific to knn metrics)
        precise: if true use exact quantiling. (helpful to set to false if running on cpu)
            this is more of a feature to speed up matmul if using float32 
            used in measure_alignment.py
    Returns:
        alignment_scores: a numpy array of shape len(x_feat_paths) x len(y_feat_paths)
        alignment_indices: a numpy array of shape len(x_feat_paths) x len(y_feat_paths) x 2
    """

    a, b =get_models('val', 'all')
    models = a+b

    def parse_fname(fname):
        for model in models:
            if model.replace('/', '_') in fname:
                return READABLE_NAMES[model]
        assert False, f"model name {fname} is not supported!"

    os.makedirs(args.output_dir, exist_ok=True)

    symmetric_metric = (sorted(x_feat_paths) == sorted(y_feat_paths))
    if metric == "cycle_knn":
        symmetric_metric = False

    # alignment_scores = np.zeros((len(x_feat_paths), len(y_feat_paths)))
    # alignment_indices = np.zeros((len(x_feat_paths), len(y_feat_paths), 2))

    pbar = tqdm(total=len(y_feat_paths) * len(x_feat_paths))

    all_null = []
    alignment_scores = None   # stays None in --layer-control and --uncertainty modes, which save their own results

    for i, x_fp in enumerate(x_feat_paths):
        raw_x = torch.load(x_fp, map_location="cuda:0")["feats"]
        if isinstance(raw_x, torch.Tensor):
            x_feats = prepare_features(raw_x[:n].float(), exact=precise)
        else:
            x_feats = [prepare_features(layer[:n].float(), exact=precise) for layer in raw_x]
        
        # x_feats = prepare_features(torch.load(x_fp, map_location="cuda:0")["feats"].float(), exact=precise)
            
        for j, y_fp in enumerate(y_feat_paths):
            if symmetric_metric:
                if i > j:
                    pbar.update(1)
                    continue           

            raw_y = torch.load(y_fp, map_location="cuda:0")["feats"]
            if isinstance(raw_y, torch.Tensor):
                y_feats = prepare_features(raw_y[:n].float(), exact=precise)
            else:
                y_feats = [prepare_features(layer[:n].float(), exact=precise) for layer in raw_y]

            x_model_name = parse_fname(x_fp)
            y_model_name = parse_fname(y_fp)

            if layer_control:
                # same argument order as compute_score below: axis 0 follows y_feats
                res = heldout_layer_selection(
                    y_feats, x_feats, n_splits=heldout_splits, seed=seed, depths=control_depths,
                    later_layers=later_layers, normalize=True,
                )
                save_path = to_alignment_filename(out_dir, x_model_name, y_model_name, metric, topk, dist, n)
                save_path = save_path.replace(".npy", "_layer_control.npy")
                res.update({"x_model": x_fp, "y_model": y_fp})
                np.save(save_path, res)
                tqdm.write(f"[layer control] {x_model_name} x {y_model_name}: {layer_control_report(res)}")
                pbar.update(1)
                del y_feats
                torch.cuda.empty_cache()
                continue

            if uncertainty:
                res = subsample_uncertainty(
                    y_feats, x_feats, subsample_size=subsample_size, n_subsamples=n_subsamples, seed=seed,
                    depths=control_depths, class_counts=class_counts, class_perms=class_perms,
                    later_layers=later_layers, normalize=True,
                )
                save_path = to_alignment_filename(out_dir, x_model_name, y_model_name, metric, topk, dist, n)
                save_path = save_path.replace(".npy", f"_uncertainty_n{subsample_size}.npy")
                res.update({"x_model": x_fp, "y_model": y_fp})
                np.save(save_path, res)
                tqdm.write(f"[uncertainty] {x_model_name} x {y_model_name}: {uncertainty_report(res)}")
                pbar.update(1)
                del y_feats
                torch.cuda.empty_cache()
                continue

            # alignment scores: per-layer alignment scores
            alignment_scores, null_max = compute_score(
                y_feats, x_feats,
                metric=metric, topk=topk, dist=dist,
                null_calibration=null_calibration, 
                normalize=True,
                num_permutations=num_permutations,
                quantile=quantile,
                later_layers = later_layers
            )

            save_path = to_alignment_filename(
                out_dir,
                x_model_name,
                y_model_name,
                metric,
                topk, dist, n
            )

            np.save(save_path, {
                    "scores": alignment_scores,
                    # per cell: max null score over all permutations (per k for vector metrics).
                    # same shape as "scores"; None if no calibration.
                    "null_max": null_max,
                    "x_model": x_fp,
                    "y_model": y_fp
                })

            all_null.append(null_max)
            pbar.update(1)

            del y_feats
            torch.cuda.empty_cache()


    # if null_calibration:
    #     np.save(
    #         os.path.join(out_dir, f'{metric}_{topk}_{dist}_null_values.npy'), {
    #             "values": np.stack(all_null).flatten()
    #         }
    #     )
    return alignment_scores#, alignment_indices



def to_alignment_filename(output_dir, model_x, model_y, metric, topk, dist, n):
    dist_flag = f'_d{dist}' if dist > 0 else ''
    k_flag = f'_k{topk}' if dist == 0 else ''
    n_flag = f'_n{n}' if n is not None else ''
    save_path = os.path.join(
        output_dir,
        f"{model_x}_{model_y}_{metric}{k_flag}{dist_flag}{n_flag}.npy"
    )
    return save_path

if __name__ == "__main__":
    """
    recommended to use llm as modality_x since it will load each LLM features once
    """
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",        type=str, default="prh/minhuh")
    parser.add_argument("--subset",         type=str, default="wit_1024")

    parser.add_argument("--modality_x",     type=str, default="all", choices=["vision", "language", "all"])
    parser.add_argument("--modality_y",     type=str, default="all", choices=["vision", "language", "all"])

    parser.add_argument("--modelset",       type=str, default="val", choices=["val", "test"])
    parser.add_argument("--metric",         type=str, default="mutual_knn", choices=metrics.AlignmentMetrics.SUPPORTED_METRICS)
    parser.add_argument("--topk",           type=int, default=10)
    parser.add_argument("--dist",           type=float, default=0.0)

    parser.add_argument("--input_dir",      type=str, default="/workspace/hf")
    parser.add_argument("--input_file_x",      type=str, default=None)
    parser.add_argument("--input_file_y",      type=str, default=None)
    parser.add_argument("--output_dir",     type=str, default="/workspace/results/emily/alignment")
    parser.add_argument("--precise",        action="store_true")
    parser.add_argument("--force_remake",   action="store_true")
    parser.add_argument("--n", type=int, default=None)

    # parser.add_argument("--null-calibrate", action="store_true")
    parser.add_argument("--num-permutations", type=int, default=200)
    parser.add_argument("--quantile", type=float, default=0.95)

    parser.add_argument("--later-layers",  action="store_true")

    # held-out layer selection and fixed-depth layer control (mutual_knn_all_k only; no permutations)
    parser.add_argument("--layer-control", action="store_true")
    parser.add_argument("--heldout-splits", type=int, default=10)
    parser.add_argument("--control-depths", type=str, default="0.5,0.75,1.0")
    parser.add_argument("--seed", type=int, default=0)

    # uncertainty: repeat the pipeline on random subsets of a larger pool (mutual_knn_all_k only)
    parser.add_argument("--uncertainty", action="store_true")
    parser.add_argument("--subsample-size", type=int, default=1024)
    parser.add_argument("--n-subsamples", type=int, default=100)
    parser.add_argument("--class-counts", type=str, default="16,32", help="empty string skips the within-class null")
    parser.add_argument("--class-perms", type=int, default=5)

    args = parser.parse_args()
    if args.layer_control or args.uncertainty:
        assert not (args.layer_control and args.uncertainty), "use one of --layer-control and --uncertainty"
        assert args.metric == "mutual_knn_all_k", "--layer-control and --uncertainty require --metric mutual_knn_all_k"
    
    if not args.precise:
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    
    # save_path = to_alignment_filename(args.output_dir, args.metric, args.topk, args.dist)
    
    # if os.path.exists(save_path) and not args.force_remake:
    #     print(f"alignment already exists at {save_path}")
    #     exit()


    if args.input_file_x is not None:
        assert args.input_file_x is not None and args.input_file_y is not None, \
            "pass both --input_file_x and --input_file_y"
        models_x_paths = [args.input_file_x]
        models_y_paths = [args.input_file_y]
        models_x = [(args.input_file_x, args.modality_x)]
        models_y = [(args.input_file_y, args.modality_y)]
    else:
        llm_models, lvm_models = get_models(args.modelset, modality='all')

        def _models_for(modality):
            if modality == "language":
                return [(m, "language") for m in llm_models]
            elif modality == "vision":
                return [(m, "vision") for m in lvm_models]
            return [(m, "language") for m in llm_models] + [(m, "vision") for m in lvm_models]

        models_x = _models_for(args.modality_x)
        models_y = _models_for(args.modality_y)

        models_x_paths = [to_feature_filename(args.input_dir, mod, m) for m, mod in models_x]
        models_y_paths = [to_feature_filename(args.input_dir, mod, m) for m, mod in models_y]
    
    for fn in models_x_paths + models_y_paths:
        assert os.path.exists(fn), fn
    
    print(f"dataset:\t{args.dataset}")
    print(f"metric: \t{args.metric}")
    if 'knn' in args.metric:
        print(f"topk:\t{args.topk}")
    if 'nd' in args.metric:
        print(f"dist:\t{args.dist}")

    
    print(f"models_x_paths:")    
    pprint(models_x_paths)
    print("\nmodels_y_paths:")
    pprint(models_y_paths)
    
    print('\nmeasuring alignment')
    # os.makedirs(os.path.dirname(save_path), exist_ok=True)

    compute_alignment(
        models_x_paths, 
        models_y_paths, 
        args.metric, 
        args.topk, 
        args.dist,
        args.num_permutations, 
        args.quantile, 
        args.later_layers, 
        args.output_dir,
        n=args.n,
        layer_control=args.layer_control,
        heldout_splits=args.heldout_splits,
        control_depths=tuple(float(d) for d in args.control_depths.split(",")),
        seed=args.seed,
        uncertainty=args.uncertainty,
        subsample_size=args.subsample_size,
        n_subsamples=args.n_subsamples,
        class_counts=tuple(int(c) for c in args.class_counts.split(",") if c.strip()),
        class_perms=args.class_perms,
    )

    # np.save(save_path, {
    #     "scores": alignment_scores,
    #     "indices": alignment_indices,
    #     "x_models": [m for m, _ in models_x],
    #     "y_models": [m for m, _ in models_y],
    # })
    print(f"saved to {args.output_dir}")