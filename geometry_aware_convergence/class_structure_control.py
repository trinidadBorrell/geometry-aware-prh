"""Class-structure control for mutual kNN over all k (within-class null). Documented in progress/paper_1209."""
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


def project_top(feats, dim):
    """
    Project onto the top-`dim` right singular vectors of the (uncentered) features. Without truncation this
    is a rotation, so cosine kNN is unchanged; truncation only drops the low-variance directions. Features
    whose width is already <= dim are returned unchanged.
    """
    X = feats.float()
    if dim is None or X.shape[1] <= dim:
        return X
    _, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return X @ Vh[:dim].T


def effective_rank(feats):
    """Participation ratio of the squared singular values of the L2-normalized features."""
    s2 = torch.linalg.svdvals(F.normalize(feats.float(), dim=-1)).double() ** 2
    return float(s2.sum() ** 2 / (s2 ** 2).sum())


def hubness(feats, k=10):
    """Skewness of the k-occurrence distribution (how often each item is among others' k nearest neighbors)."""
    X = F.normalize(feats.float(), dim=-1)
    n = X.shape[0]
    sim = X @ X.T
    sim.fill_diagonal_(-float("inf"))
    counts = torch.bincount(sim.topk(k, dim=1).indices.reshape(-1), minlength=n).double()
    c = counts - counts.mean()
    return float((c ** 3).mean() / (c ** 2).mean() ** 1.5)


def geometry_stats(vis_feats, lang_feats):
    return dict(width_vision=int(vis_feats.shape[1]), width_language=int(lang_feats.shape[1]),
                eff_rank_vision=effective_rank(vis_feats), eff_rank_language=effective_rank(lang_feats),
                hubness_vision=hubness(vis_feats), hubness_language=hubness(lang_feats))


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
                       kmeans_init, seed, project_dim=None):
    """
    vis, lang: lists of (N, D) feature tensors, one per layer (already outlier-clipped)
    layer_cells: {layer_name: (vision_layer, language_layer)}
    project_dim: if set, both sides are projected onto their top-`project_dim` directions first; the
    geometry statistics are stored before ("geometry_full") and after ("geometry") projection
    """
    gen = torch.Generator().manual_seed(seed)
    n = vis[0].shape[0]
    out = dict(layers=layer_cells, raw={}, null_global={}, labels={}, null_within={}, null_within_sd={},
               geometry={}, geometry_full={})
    for name, (i, j) in layer_cells.items():
        A = F.normalize(project_top(vis[i], project_dim), dim=-1)
        B = F.normalize(project_top(lang[j], project_dim), dim=-1)
        out["geometry"][name] = geometry_stats(A, B)
        if project_dim is not None:
            out["geometry_full"][name] = geometry_stats(vis[i], lang[j])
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


def neighbor_class_share(feats, labels):
    """
    Share of each item's k nearest neighbors (cosine, self excluded) that are in the item's own class,
    averaged over items, for k = 1..N-1. Random neighbors give sum_c n_c (n_c - 1) / (N (N - 1)).
    """
    X = F.normalize(feats.float(), dim=-1)
    n = X.shape[0]
    sim = X @ X.T
    sim.fill_diagonal_(-float("inf"))
    order = sim.argsort(dim=1, descending=True)[:, : n - 1]
    lab = torch.as_tensor(np.asarray(labels), device=X.device, dtype=torch.long)
    same = (lab[order] == lab[:, None]).float()
    k = torch.arange(1, n, device=X.device, dtype=torch.float32)
    return (same.cumsum(dim=1) / k).mean(0).cpu().numpy()


def chance_class_share(labels):
    counts = np.bincount(np.asarray(labels)).astype(float)
    n = counts.sum()
    return float(np.sum(counts * (counts - 1)) / (n * (n - 1)))


def cluster_tightness_pair(vis, lang, layer_cells, label_sets):
    """
    For each layer pair and each stored labeling, the neighbor class share in the vision model and in the
    language model. Own-side entries (vision model with vision-side clusters, language model with
    language-side clusters) measure cluster tightness; cross entries measure how far one model's
    neighborhoods follow the other model's clusters.
    label_sets: {"layer|src|C": (N,) labels}
    """
    out = dict(layers=layer_cells, share={}, chance={})
    for name, (i, j) in layer_cells.items():
        for key, lab in label_sets.items():
            if not key.startswith(name + "|"):
                continue
            out["chance"][key] = chance_class_share(lab)
            out["share"][f"{key}|vision"] = neighbor_class_share(vis[i], lab)
            out["share"][f"{key}|language"] = neighbor_class_share(lang[j], lab)
    return out


def tightness_report(res):
    n = res["n"]
    k10, parts = 9, []
    for key, ch in res["chance"].items():
        if not key.endswith("|16"):
            continue
        cl = int(round(n / int(key.split("|")[2]))) - 1
        sv, sl = res["share"][f"{key}|vision"], res["share"][f"{key}|language"]
        parts.append(f"{key}: vision {sv[k10]:.2f}/{sv[cl]:.2f}, language {sl[k10]:.2f}/{sl[cl]:.2f} "
                     f"(k=10 / k=N/C; chance {ch:.3f})")
    return "\n  ".join(parts)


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
    ap.add_argument("--tightness", action="store_true",
                    help="cluster tightness: neighbor class share per model, for the class-control labels")
    ap.add_argument("--project-dim", type=int, default=None,
                    help="projection control: project both sides onto their top-d singular directions first")
    ap.add_argument("--class-control-dir", type=str, default=None,
                    help="with --tightness: class-control results whose layer pairs and labels are reused")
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
            suffix = "cluster_tightness" if args.tightness else "class_control"
            if args.project_dim is not None and not args.tightness:
                suffix += f"_proj{args.project_dim}"
            save_path = os.path.join(args.output_dir, f"{x_name}_{y_name}_mutual_knn_all_k_{suffix}.npy")
            if os.path.exists(save_path) and not args.force_remake:
                pbar.update(1)
                continue
            vis = load_layers(to_feature_filename(args.input_dir, "vision", lvm), args.n, args.precise)

            if args.tightness:
                cc = None
                if args.class_control_dir is not None:
                    cc = os.path.join(args.class_control_dir, f"{x_name}_{y_name}_mutual_knn_all_k_class_control.npy")
                if cc is not None and os.path.exists(cc):
                    prev = np.load(cc, allow_pickle=True).item()
                    cells = {k: tuple(int(v) for v in c) for k, c in prev["layers"].items() if k in layer_names}
                    label_sets = {k: v for k, v in prev["labels"].items() if k.split("|")[0] in cells}
                else:
                    tqdm.write(f"[tightness] no class-control result for {x_name} x {y_name}; refitting clusters")
                    cells = {"last": (len(vis) - 1, len(lang) - 1)}
                    if "selected" in layer_names:
                        cells["selected"] = select_in_sample(vis, lang)
                    label_sets = {}
                    for name, (i, j) in cells.items():
                        for src in sources:
                            feats = lang[j] if src == "x" else vis[i]
                            for C in num_classes:
                                label_sets[f"{name}|{src}|{C}"] = spherical_kmeans(
                                    F.normalize(feats, dim=-1), C, n_init=args.kmeans_init, seed=args.seed)
                res = cluster_tightness_pair(vis, lang, cells, label_sets)
                res.update(x_model=llm, y_model=lvm, n=vis[0].shape[0], seed=args.seed)
                np.save(save_path, res)
                tqdm.write(f"[tightness] {x_name} x {y_name}:\n  {tightness_report(res)}")
                pbar.update(1)
                del vis
                torch.cuda.empty_cache()
                continue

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
                                     args.num_permutations, args.kmeans_init, args.seed, args.project_dim)
            res.update(x_model=llm, y_model=lvm, n=vis[0].shape[0], num_classes=num_classes, project_dim=args.project_dim,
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
