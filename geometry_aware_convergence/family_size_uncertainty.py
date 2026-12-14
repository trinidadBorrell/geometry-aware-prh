"""Paired resampling of the class control over all model pairs (fig06 intervals): the same item subsets in every pair."""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from class_structure_control import class_permutations, load_layers, null_curves, overlap_curve, spherical_kmeans
from metrics import remove_outliers
from tasks import get_models, READABLE_NAMES
from utils import to_feature_filename


def pool_path(input_dir, pool, modality, model):
    if pool == "wit_1024":
        return to_feature_filename(input_dir, modality, model)
    return os.path.join(input_dir, "wit_1m", "shards", model.replace("/", "_"), f"{pool}.pt")


def load_pool(path, pool, keep, precise):
    """Outlier-clipped features of the layers in `keep`, {layer: (pool, D) cuda tensor}. Clipping uses all layers,
    as in class_structure_control.py; large pools are clipped on the CPU."""
    if pool == "wit_1024":
        layers = load_layers(path, None, precise)
        return {i: layers[i] for i in keep}
    raw = torch.load(path, map_location="cpu")["feats"]
    feats = remove_outliers(raw.float(), q=0.95, exact=precise) if isinstance(raw, torch.Tensor) else None
    if feats is not None:
        return {i: feats[:, i, :].cuda() for i in keep}
    raw = [layer.float() for layer in raw]
    return {i: remove_outliers(raw[i], q=0.95, exact=precise).cuda() for i in keep}


def num_layers(path):
    raw = torch.load(path, map_location="cpu", mmap=True)["feats"]
    return raw.shape[1] if isinstance(raw, torch.Tensor) else len(raw)


def num_items(path):
    raw = torch.load(path, map_location="cpu", mmap=True)["feats"]
    return raw.shape[0] if isinstance(raw, torch.Tensor) else raw[0].shape[0]


def resample_pair(vis, lang, cells, subsets, sources, num_classes, num_permutations, kmeans_init, seed, grid):
    """
    vis, lang: {layer: (pool, D)}; cells: {name: (vision layer, language layer)}; subsets: (B, n) item indices.
    Per subset and cell: raw overlap and within-class null (k-means refitted on the subset) on the k/(n-1) grid.
    """
    B, n = subsets.shape
    q = np.arange(1, n) / (n - 1)
    out = dict(raw={}, null_within={})
    for name, (i, j) in cells.items():
        keys = [f"{name}|{src}|{C}" for src in sources for C in num_classes]
        raw = np.zeros((B, len(grid)), dtype=np.float32)
        nw = {key: np.zeros((B, len(grid)), dtype=np.float32) for key in keys}
        for b in tqdm(range(B), desc=f"subsets ({name})", leave=False):
            gen = torch.Generator().manual_seed(seed + b)
            t = torch.as_tensor(subsets[b], device=vis[i].device, dtype=torch.long)
            A, Bf = F.normalize(vis[i][t], dim=-1), F.normalize(lang[j][t], dim=-1)
            raw[b] = np.interp(grid, q, overlap_curve(A, Bf))
            for src in sources:
                for C in num_classes:
                    lab = spherical_kmeans(Bf if src == "x" else A, C, n_init=kmeans_init, seed=seed + b)
                    curves = null_curves(A, Bf, class_permutations(lab, num_permutations, gen))
                    nw[f"{name}|{src}|{C}"][b] = np.interp(grid, q, curves.mean(0))
        out["raw"][name] = raw
        out["null_within"].update(nw)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="/workspace/hf")
    ap.add_argument("--modelset", type=str, default="val", choices=["val", "test"])
    ap.add_argument("--output_dir", type=str, default="/workspace/results/emily/mutual_knn_all_k_family_size_uncertainty")
    ap.add_argument("--layer-control-dir", type=str, required=True,
                    help="results of measure_alignment.py --layer-control; the selected cell is held fixed")
    ap.add_argument("--pool", type=str, default="shard_0000",
                    help="'wit_1024' (the items of the 140-pair run) or a 10k shard name under wit_1m/shards/<model>/")
    ap.add_argument("--subsample-size", type=int, default=1024)
    ap.add_argument("--n-subsamples", type=int, default=100)
    ap.add_argument("--layers", type=str, default="selected,last")
    ap.add_argument("--num-classes", type=str, default="16")
    ap.add_argument("--label-sources", type=str, default="y", help="x = language side, y = vision side")
    ap.add_argument("--num-permutations", type=int, default=10)
    ap.add_argument("--kmeans-init", type=int, default=5)
    ap.add_argument("--grid-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precise", action="store_true")
    ap.add_argument("--force_remake", action="store_true")
    ap.add_argument("--check", action="store_true", help="only list missing feature and layer-control files")
    args = ap.parse_args()

    if not args.precise:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    layer_names = [s.strip() for s in args.layers.split(",") if s.strip()]
    sources = [s.strip() for s in args.label_sources.split(",") if s.strip()]
    num_classes = [int(c) for c in args.num_classes.split(",")]
    assert set(layer_names) <= {"selected", "last"} and set(sources) <= {"x", "y"}

    llms, lvms = get_models(args.modelset, modality="all")
    lc_path = lambda llm, lvm: os.path.join(
        args.layer_control_dir, f"{READABLE_NAMES[llm]}_{READABLE_NAMES[lvm]}_mutual_knn_all_k_k10_layer_control.npy")
    missing = [pool_path(args.input_dir, args.pool, "language", m) for m in llms]
    missing += [pool_path(args.input_dir, args.pool, "vision", m) for m in lvms]
    missing = [p for p in missing if not os.path.exists(p)]
    if "selected" in layer_names:
        missing += [lc_path(a, b) for a in llms for b in lvms if not os.path.exists(lc_path(a, b))]
    if missing or args.check:
        print("missing:\n  " + "\n  ".join(missing) if missing else "all inputs present")
        assert not missing, "every pair must use the same pool; fix the missing files or choose another --pool"
        return

    os.makedirs(args.output_dir, exist_ok=True)
    sizes = {num_items(pool_path(args.input_dir, args.pool, "vision", m)) for m in lvms}
    sizes |= {num_items(pool_path(args.input_dir, args.pool, "language", m)) for m in llms}
    assert len(sizes) == 1, f"feature files of the pool hold different numbers of items: {sizes}"
    pool_size = sizes.pop()
    n = args.subsample_size
    if args.pool == "wit_1024" and n >= pool_size:
        n = pool_size // 2
        print(f"[family size uncertainty] pool of {pool_size} items: half-samples of {n}")
    assert n < pool_size, f"subsample size {n} must be smaller than the pool of {pool_size}"
    rng = np.random.default_rng(args.seed)
    subsets = np.stack([np.sort(rng.choice(pool_size, n, replace=False)) for _ in range(args.n_subsamples)])
    grid = np.geomspace(1 / (n - 1), 0.9, args.grid_size)

    pbar = tqdm(total=len(llms) * len(lvms))
    for llm in llms:
        lang_path = pool_path(args.input_dir, args.pool, "language", llm)
        n_lang = num_layers(lang_path)
        todo = []
        for lvm in lvms:
            save_path = os.path.join(args.output_dir, f"{READABLE_NAMES[llm]}_{READABLE_NAMES[lvm]}"
                                                      f"_mutual_knn_all_k_family_size_uncertainty.npy")
            if os.path.exists(save_path) and not args.force_remake:
                pbar.update(1)
                continue
            vis_path = pool_path(args.input_dir, args.pool, "vision", lvm)
            cells = {}
            if "selected" in layer_names:
                cells["selected"] = tuple(int(v) for v in np.load(lc_path(llm, lvm), allow_pickle=True).item()["cell_full"])
            if "last" in layer_names:
                cells["last"] = (num_layers(vis_path) - 1, n_lang - 1)
            todo.append((lvm, vis_path, cells, save_path))
        if not todo:
            continue
        lang = load_pool(lang_path, args.pool, sorted({c[1] for _, _, cells, _ in todo for c in cells.values()}),
                         args.precise)
        for lvm, vis_path, cells, save_path in todo:
            vis = load_pool(vis_path, args.pool, sorted({c[0] for c in cells.values()}), args.precise)
            res = resample_pair(vis, lang, cells, subsets, sources, num_classes, args.num_permutations,
                                args.kmeans_init, args.seed, grid)
            res.update(x_model=llm, y_model=lvm, layers=cells, pool=args.pool, pool_size=pool_size, n=n,
                       subsets=subsets, grid=grid, num_classes=num_classes, sources=sources,
                       num_permutations=args.num_permutations, seed=args.seed)
            np.save(save_path, res)
            tqdm.write(f"[family size uncertainty] {READABLE_NAMES[llm]} x {READABLE_NAMES[lvm]} done, cells {cells}")
            pbar.update(1)
            del vis
            torch.cuda.empty_cache()
        del lang
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
