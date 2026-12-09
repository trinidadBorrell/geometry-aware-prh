"""Composed subsets with a chosen number of classes and items per class, to separate class size from k/N."""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from class_structure_control import class_permutations, null_curves, overlap_curve, spherical_kmeans
from utils import prepare_features


def load_feature_file(path, precise):
    raw = torch.load(path, map_location="cuda:0")["feats"]
    if isinstance(raw, torch.Tensor):
        feats = prepare_features(raw.float(), exact=precise)
        return [feats[:, i, :] for i in range(feats.shape[1])]
    return prepare_features([layer.float() for layer in raw], exact=precise)


def select_cell(vis, lang, n, generator):
    """Layer pair with the largest area under NC on one random n-item subset of the pool (the usual rule)."""
    idx = torch.randperm(vis[0].shape[0], generator=generator)[:n]
    q = np.arange(1, n) / (n - 1)
    best, best_area = None, -np.inf
    for i in tqdm(range(len(vis)), desc="layer selection", leave=False):
        A = F.normalize(vis[i][idx.to(vis[i].device)], dim=-1)
        for j in range(len(lang)):
            B = F.normalize(lang[j][idx.to(lang[j].device)], dim=-1)
            area = float(np.mean(overlap_curve(A, B) - q))
            if area > best_area:
                best, best_area = (i, j), area
    return best


def compose(pool_labels, num_classes, per_class, rng):
    """Item indices and labels for a subset of `num_classes` pool clusters with `per_class` items each,
    or None if fewer than `num_classes` clusters have that many members."""
    sizes = np.bincount(pool_labels)
    eligible = np.flatnonzero(sizes >= per_class)
    if len(eligible) < num_classes:
        return None
    chosen = rng.choice(eligible, num_classes, replace=False)
    idx = np.concatenate([rng.choice(np.flatnonzero(pool_labels == c), per_class, replace=False) for c in chosen])
    lab = np.repeat(np.arange(num_classes), per_class)
    return idx, lab


def centroids(feats, lab):
    C = int(lab.max()) + 1
    onehot = F.one_hot(torch.as_tensor(lab, device=feats.device, dtype=torch.long), C).float()
    return F.normalize(onehot.T @ feats, dim=-1)


def subset_curves(A, B, idx, lab, num_permutations, generator, parts=True):
    """
    A, B: (pool, D) L2-normalized features (vision, language); idx: subset item indices; lab: class per item.
    raw and null_within over k = 1..N-1; item: mean within-class overlap over k = 1..m-1 (equal class sizes);
    centroid: overlap between the two models' class centroids over k = 1..C-1.
    """
    t = torch.as_tensor(idx, device=A.device, dtype=torch.long)
    a, b = A[t], B[t]
    out = dict(raw=overlap_curve(a, b),
               null_within=null_curves(a, b, class_permutations(lab, num_permutations, generator)).mean(0))
    if parts:
        m = int(np.sum(lab == 0))
        out["item"] = np.mean([overlap_curve(a[torch.as_tensor(np.flatnonzero(lab == c), device=A.device)],
                                             b[torch.as_tensor(np.flatnonzero(lab == c), device=A.device)])
                               for c in range(int(lab.max()) + 1)], axis=0) if m > 2 else np.zeros(m - 1)
        out["centroid"] = overlap_curve(centroids(a, lab), centroids(b, lab))
    return out


def half_point(curve_raw, curve_null):
    """First k at which the surviving share (raw - null_within) / (raw - k/(N-1)) falls to 0.5, or nan."""
    n = len(curve_raw) + 1
    q = np.arange(1, n) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (curve_raw - curve_null) / (curve_raw - q)
    below = np.flatnonzero(s[: int(0.9 * n)] <= 0.5)
    return float(below[0] + 1) if len(below) else np.nan


def run_pair(vis, lang, cells, sources, pool_classes, fixed_n, class_counts, fixed_m, replicates,
             num_permutations, kmeans_init, seed):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    out = dict(layers=cells, pool_labels={}, results={}, skipped=[])
    for name, (i, j) in cells.items():
        A, B = F.normalize(vis[i], dim=-1), F.normalize(lang[j], dim=-1)
        for src in sources:
            pool_lab = spherical_kmeans(B if src == "x" else A, pool_classes, n_init=kmeans_init, seed=seed)
            out["pool_labels"][f"{name}|{src}"] = np.asarray(pool_lab, dtype=np.int32)
            points = [("fixed_n", C, fixed_n // C) for C in class_counts if fixed_n // C >= 2]
            points += [("fixed_m", C, fixed_m) for C in class_counts]
            sizes = sorted({C * m for _, C, m in points})
            for design, C, m in tqdm(points, desc=f"composed subsets ({name}, {src})", leave=False):
                reps = []
                for _ in range(replicates):
                    sub = compose(pool_lab, C, m, rng)
                    if sub is None:
                        break
                    reps.append(subset_curves(A, B, *sub, num_permutations, gen))
                if len(reps) < replicates:
                    out["skipped"].append(f"{name}|{src}|{design}|C{C}_m{m}")
                    continue
                out["results"][f"{name}|{src}|{design}|C{C}_m{m}"] = dict(
                    design=design, C=C, m=m, n=C * m,
                    **{k: np.stack([r[k] for r in reps]).astype(np.float32) for k in reps[0]})
            for n in sizes:   # random subsets at the same sizes, with the pool clusters as (unequal) classes
                reps = []
                for _ in range(replicates):
                    idx = rng.choice(len(pool_lab), n, replace=False)
                    _, lab = np.unique(pool_lab[idx], return_inverse=True)
                    reps.append(subset_curves(A, B, idx, lab, num_permutations, gen, parts=False))
                out["results"][f"{name}|{src}|random|N{n}"] = dict(
                    design="random", C=pool_classes, m=n / pool_classes, n=n,
                    **{k: np.stack([r[k] for r in reps]).astype(np.float32) for k in reps[0]})
    return out


def report(res):
    lines = []
    for key, r in res["results"].items():
        if r["design"] == "random":
            continue
        half = np.nanmedian([half_point(a, b) for a, b in zip(r["raw"], r["null_within"])])
        lines.append(f"{key}: N {r['n']}, half point k {half:.1f} = {half / r['m']:.2f} class sizes = k/N {half / r['n']:.3f}")
    if res["skipped"]:
        lines.append("skipped (too few pool clusters with enough items): " + ", ".join(res["skipped"]))
    return "\n  ".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_file_x", type=str, required=True, help="language features of the pool")
    ap.add_argument("--input_file_y", type=str, required=True, help="vision features of the pool")
    ap.add_argument("--name_x", type=str, default=None)
    ap.add_argument("--name_y", type=str, default=None)
    ap.add_argument("--output_dir", type=str, default="/workspace/results/emily/mutual_knn_all_k_class_size_composition")
    ap.add_argument("--cell", type=str, default=None, help="selected layer pair 'vision,language'; chosen on a random subset if omitted")
    ap.add_argument("--layers", type=str, default="selected,last")
    ap.add_argument("--label-sources", type=str, default="y,x", help="y = vision-side pool clusters, x = language-side")
    ap.add_argument("--pool-classes", type=int, default=128)
    ap.add_argument("--fixed-n", type=int, default=1024)
    ap.add_argument("--class-counts", type=str, default="8,16,32,64,128")
    ap.add_argument("--fixed-m", type=int, default=32)
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--num-permutations", type=int, default=5)
    ap.add_argument("--kmeans-init", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precise", action="store_true")
    ap.add_argument("--force_remake", action="store_true")
    args = ap.parse_args()

    if not args.precise:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.output_dir, exist_ok=True)
    name_x = args.name_x or os.path.basename(os.path.dirname(args.input_file_x))
    name_y = args.name_y or os.path.basename(os.path.dirname(args.input_file_y))
    save_path = os.path.join(args.output_dir, f"{name_x}_{name_y}_mutual_knn_all_k_class_size_composition.npy")
    if os.path.exists(save_path) and not args.force_remake:
        print(f"[composition] exists: {save_path}")
        return

    lang = load_feature_file(args.input_file_x, args.precise)
    vis = load_feature_file(args.input_file_y, args.precise)
    layer_names = [s.strip() for s in args.layers.split(",") if s.strip()]
    sources = [s.strip() for s in args.label_sources.split(",") if s.strip()]
    assert set(layer_names) <= {"selected", "last"} and set(sources) <= {"x", "y"}
    cells = {}
    if "selected" in layer_names:
        cells["selected"] = (tuple(int(v) for v in args.cell.split(",")) if args.cell
                             else select_cell(vis, lang, args.fixed_n, torch.Generator().manual_seed(args.seed)))
    if "last" in layer_names:
        cells["last"] = (len(vis) - 1, len(lang) - 1)

    res = run_pair(vis, lang, cells, sources, args.pool_classes, args.fixed_n,
                   [int(c) for c in args.class_counts.split(",")], args.fixed_m, args.replicates,
                   args.num_permutations, args.kmeans_init, args.seed)
    res.update(x_model=name_x, y_model=name_y, pool_size=vis[0].shape[0], pool_classes=args.pool_classes,
               fixed_n=args.fixed_n, fixed_m=args.fixed_m, replicates=args.replicates,
               num_permutations=args.num_permutations, seed=args.seed)
    np.save(save_path, res)
    print(f"[composition] {name_x} x {name_y}, cells {cells}:\n  {report(res)}")


if __name__ == "__main__":
    main()
