"""
Class-structure control for mutual kNN over all k: how much of the cross-model alignment is
explained by coarse class membership, and does the scale profile track class size?

For each LLM x LVM pair and layer pair:
  * raw:          mutual-kNN overlap for k = 1..N-1 (neighbors among all N items)
  * global null:  pairings shuffled across all items (expected value k/(N-1); computed as a check)
  * within-class null: pairings shuffled only inside each class. It keeps every item's class but
                  breaks the item-level correspondence, so it measures the alignment that class
                  membership alone produces.
  Surviving fraction at k: (raw - within-class null) / (raw - k/(N-1)). Near 1: the alignment is
  finer than the classes. Near 0: it is class-level.

Classes. WiT has no class labels, so by default classes come from spherical k-means on each
model's own features at the layer being compared, separately for the language side ("x") and the
vision side ("y"), at several numbers of classes C (class size about N/C). Real labels can be
given with --labels-file (one integer per item, same item order as the features); they are used
as an extra source "file".

Layer pairs.
  selected: the pair chosen by area under NC (cell_full in the layer-control results, see
            measure_alignment.py --layer-control); if no result is found, it is recomputed in-sample
  last:     the last layer on each side

Output: one {llm}_{lvm}_mutual_knn_all_k_class_control.npy per pair, a dict with
  x_model, y_model, n, num_classes, sources, num_permutations, seed,
  layers:       {layer_name: (vision_layer, language_layer)}
  raw:          {layer_name: (N-1,)}
  null_global:  {layer_name: (N-1,)} mean over permutations
  labels:       {"layer|source|C": (N,) int}
  null_within:  {"layer|source|C": (N-1,)} mean over permutations
  null_within_sd: same keys, SD over permutations
  Axis convention as in measure_alignment.py: index 0 of a cell is the vision layer.

Usage (from geometry_aware_convergence/):
  python class_structure_control.py --layer-control-dir /workspace/results/emily/mutual_knn_all_k_layer_control \
      --output_dir /workspace/results/emily/mutual_knn_all_k_class_control
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from measure_alignment import mutual_knn_all_k_grouped
from tasks import get_models, READABLE_NAMES
from utils import prepare_features, to_feature_filename


# ------------------------------------------------------------------------------- building blocks

def overlap_curve(feats_A, feats_B):
    """Mean mutual-kNN overlap for k = 1..N-1 over all query items."""
    n = feats_A.shape[0]
    ones = torch.ones(1, n, device=feats_A.device)
    return mutual_knn_all_k_grouped(feats_A, feats_B, ones)[0].cpu().numpy()


def spherical_kmeans(feats, num_classes, n_init=5, iters=100, seed=0):
    """
    k-means with cosine similarity on L2-normalized features (k-means++ initialization).
    Returns integer labels (N,) for the run with the highest total similarity to its centroid.
    """
    X = F.normalize(feats.float(), dim=-1)
    n = X.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_score = None, -np.inf
    for _ in range(n_init):
        # k-means++ on cosine distance
        idx = [int(torch.randint(n, (1,), generator=g))]
        d = 1 - X @ X[idx[0]]
        for _ in range(1, num_classes):
            p = d.clamp_min(0).cpu().double()
            p = p / p.sum() if p.sum() > 0 else torch.full_like(p, 1 / n)
            idx.append(int(torch.multinomial(p, 1, generator=g)))
            d = torch.minimum(d, 1 - X @ X[idx[-1]])
        C = X[idx].clone()
        labels = None
        for _ in range(iters):
            sim = X @ C.T
            new = sim.argmax(dim=1)
            if labels is not None and torch.equal(new, labels):
                break
            labels = new
            for c in range(num_classes):
                members = labels == c
                if members.any():
                    C[c] = F.normalize(X[members].mean(0), dim=0)
                else:  # empty class: move its centroid to the worst-fit item
                    C[c] = X[int(sim.max(dim=1).values.argmin())]
        score = float((X * C[labels]).sum())
        if score > best_score:
            best, best_score = labels.cpu().numpy(), score
    return best


def class_permutations(labels, num_permutations, generator):
    """(P, N) permutations that move every item only within its own class."""
    labels = np.asarray(labels)
    n = len(labels)
    perms = torch.arange(n).repeat(num_permutations, 1)
    groups = [torch.as_tensor(np.flatnonzero(labels == c)) for c in np.unique(labels)]
    for p in range(num_permutations):
        for idx in groups:
            perms[p, idx] = idx[torch.randperm(len(idx), generator=generator)]
    return perms


def null_curves(feats_A, feats_B, perms):
    """Overlap curves with the rows of feats_B re-paired by each permutation; (P, N-1)."""
    return np.stack([overlap_curve(feats_A, feats_B[p.to(feats_B.device)]) for p in perms])


def surviving_fraction(raw, null_within):
    n = len(raw) + 1
    q = np.arange(1, n) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (raw - null_within) / (raw - q)


# ------------------------------------------------------------------------------- one model pair

def load_layers(path, n, precise):
    raw = torch.load(path, map_location="cuda:0")["feats"]
    if isinstance(raw, torch.Tensor):
        feats = prepare_features(raw[:n].float(), exact=precise)
        return [feats[:, i, :] for i in range(feats.shape[1])]
    return prepare_features([layer[:n].float() for layer in raw], exact=precise)


def select_in_sample(vis, lang):
    """Fallback when no layer-control result exists: largest area under NC over all cells."""
    best, best_area = None, -np.inf
    for i in range(len(vis)):
        for j in range(len(lang)):
            c = overlap_curve(vis[i], lang[j])
            area = np.mean(c - np.arange(1, len(c) + 1) / len(c))
            if area > best_area:
                best, best_area = (i, j), area
    return best


def class_control_pair(vis, lang, layer_cells, num_classes, sources, labels_file, num_permutations,
                       kmeans_init, seed):
    """
    vis, lang: lists of (N, D) feature tensors, one per layer (already outlier-clipped)
    layer_cells: {layer_name: (vision_layer, language_layer)}
    """
    gen = torch.Generator().manual_seed(seed)
    n = vis[0].shape[0]
    out = dict(layers=layer_cells, raw={}, null_global={}, labels={}, null_within={}, null_within_sd={})
    for name, (i, j) in layer_cells.items():
        A = F.normalize(vis[i], dim=-1)
        B = F.normalize(lang[j], dim=-1)
        out["raw"][name] = overlap_curve(A, B)
        glob_perms = torch.stack([torch.randperm(n, generator=gen) for _ in range(num_permutations)])
        out["null_global"][name] = null_curves(A, B, glob_perms).mean(0)

        label_sets = []
        for src in sources:
            feats = B if src == "x" else A                     # x = language side, y = vision side
            for C in num_classes:
                label_sets.append((src, C, spherical_kmeans(feats, C, n_init=kmeans_init, seed=seed)))
        if labels_file is not None:
            lab = np.load(labels_file)[:n]
            label_sets.append(("file", int(len(np.unique(lab))), lab))

        for src, C, lab in tqdm(label_sets, desc=f"class control ({name})", leave=False):
            key = f"{name}|{src}|{C}"
            nulls = null_curves(A, B, class_permutations(lab, num_permutations, gen))
            out["labels"][key] = np.asarray(lab, dtype=np.int32)
            out["null_within"][key] = nulls.mean(0)
            out["null_within_sd"][key] = nulls.std(0)
    return out


def report(res):
    n = res["n"]
    q = np.arange(1, n) / (n - 1)
    lines = []
    for name, raw in res["raw"].items():
        dev = np.max(np.abs(res["null_global"][name] - q))
        parts = [f"{name}: global-null check max |mean - k/(N-1)| {dev:.4f}"]
        for key, nw in res["null_within"].items():
            if not key.startswith(name + "|"):
                continue
            s = surviving_fraction(raw, nw)
            parts.append(f"{key.split('|', 1)[1]} surviving@0.01/0.1/0.3 "
                         + "/".join(f"{np.interp(v, q, s):.2f}" for v in (0.01, 0.1, 0.3)))
        lines.append("; ".join(parts))
    return "\n  ".join(lines)


# ------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="/workspace/hf")
    ap.add_argument("--modelset", type=str, default="val", choices=["val", "test"])
    ap.add_argument("--output_dir", type=str, default="/workspace/results/emily/mutual_knn_all_k_class_control")
    ap.add_argument("--layer-control-dir", type=str, default=None,
                    help="results of measure_alignment.py --layer-control, used for the selected layer pair")
    ap.add_argument("--layers", type=str, default="selected,last")
    ap.add_argument("--num-classes", type=str, default="8,16,32,64,128")
    ap.add_argument("--label-sources", type=str, default="x,y", help="x = language side, y = vision side")
    ap.add_argument("--labels-file", type=str, default=None, help="optional (N,) integer labels in item order")
    ap.add_argument("--num-permutations", type=int, default=20)
    ap.add_argument("--kmeans-init", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--precise", action="store_true")
    ap.add_argument("--force_remake", action="store_true")
    args = ap.parse_args()

    if not args.precise:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    os.makedirs(args.output_dir, exist_ok=True)
    layer_names = [s.strip() for s in args.layers.split(",") if s.strip()]
    num_classes = [int(c) for c in args.num_classes.split(",")]
    sources = [s.strip() for s in args.label_sources.split(",") if s.strip()]
    assert set(layer_names) <= {"selected", "last"}, layer_names
    assert set(sources) <= {"x", "y"}, sources

    llms, lvms = get_models(args.modelset, modality="all")
    pbar = tqdm(total=len(llms) * len(lvms))
    for llm in llms:
        lang = load_layers(to_feature_filename(args.input_dir, "language", llm), args.n, args.precise)
        x_name = READABLE_NAMES[llm]
        for lvm in lvms:
            y_name = READABLE_NAMES[lvm]
            save_path = os.path.join(args.output_dir, f"{x_name}_{y_name}_mutual_knn_all_k_class_control.npy")
            if os.path.exists(save_path) and not args.force_remake:
                pbar.update(1)
                continue
            vis = load_layers(to_feature_filename(args.input_dir, "vision", lvm), args.n, args.precise)

            cells = {}
            if "selected" in layer_names:
                lc = None
                if args.layer_control_dir is not None:
                    lc = os.path.join(args.layer_control_dir,
                                      f"{x_name}_{y_name}_mutual_knn_all_k_k10_layer_control.npy")
                if lc is not None and os.path.exists(lc):
                    cells["selected"] = tuple(int(v) for v in np.load(lc, allow_pickle=True).item()["cell_full"])
                else:
                    tqdm.write(f"[class control] no layer-control result for {x_name} x {y_name}; selecting in-sample")
                    cells["selected"] = select_in_sample(vis, lang)
            if "last" in layer_names:
                cells["last"] = (len(vis) - 1, len(lang) - 1)

            res = class_control_pair(vis, lang, cells, num_classes, sources, args.labels_file,
                                     args.num_permutations, args.kmeans_init, args.seed)
            res.update(x_model=llm, y_model=lvm, n=vis[0].shape[0], num_classes=num_classes,
                       sources=sources, num_permutations=args.num_permutations, seed=args.seed)
            np.save(save_path, res)
            tqdm.write(f"[class control] {x_name} x {y_name}:\n  {report(res)}")
            pbar.update(1)
            del vis
            torch.cuda.empty_cache()
        del lang
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
