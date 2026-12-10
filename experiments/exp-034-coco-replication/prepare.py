"""exp-034: COCO val2017 in the formats the WIT pipelines read, and the vision features.

Stages:
- `data`: download val2017 images and the 2017 caption annotations (container disk), then write
    `<out>/d2.parquet`          5000 rows sorted by image id: image_id, file, caption (the first
                                caption by annotation id), caption_2 ... caption_5. It plays the
                                role of exp-016's `d2.parquet` (WIT-10k) for exp-032 `run_b.py`.
    `<out>/coco1024.json`       the first captions of a fixed seed-0 subset of 1024 images
                                (COCO-1024, PRH's protocol), with `<out>/coco1024_files.json`.
    `<out>/train_captions.txt`  all train2017 captions (same-source word vectors, ladder).
- `vit`: CLS of every block of DINOv2-g and CLIP-H on COCO-5k (exp-016's `vit_cls`), saved as
    `<out>/features/<key>__d2l.pt` with 7 evenly spaced layers (exp-016's format and layer choice);
    and PRH's 17 vision models on COCO-1024 with platonic-rep's `extract_lvm_features`, pushed to
    the activation cache under dataset `coco`, subset `coco_val2017_1024`.

    python experiments/exp-034-coco-replication/prepare.py data --out <dir> --raw /root/coco
    python experiments/exp-034-coco-replication/prepare.py vit --out <dir> --raw /root/coco --cache <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
URLS = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}
DATASET, SUBSET = "coco", "coco_val2017_1024"
N_SMALL = 1024
VITS_5K = {
    "vit_giant_patch14_dinov2.lvd142m__cls": "vit_giant_patch14_dinov2.lvd142m",
    "vit_huge_patch14_clip_224.laion2b__cls": "vit_huge_patch14_clip_224.laion2b",
}


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def download(raw: Path) -> None:
    import urllib.request

    raw.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        z = raw / name
        if not z.exists():
            log(f"downloading {url}")
            urllib.request.urlretrieve(url, z)
        marker = raw / f".{name}.extracted"
        if not marker.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(raw)
            marker.touch()


def captions_by_image(path: Path) -> dict[int, list[str]]:
    """image id -> captions, ordered by annotation id; whitespace normalised."""
    ann = json.loads(path.read_text(encoding="utf-8"))["annotations"]
    out: dict[int, list[tuple[int, str]]] = {}
    for a in ann:
        out.setdefault(a["image_id"], []).append((a["id"], " ".join(a["caption"].split())))
    return {i: [c for _, c in sorted(v)] for i, v in out.items()}


def coco1024(ids: list[int], seed: int = 0) -> list[int]:
    """The fixed COCO-1024 subset: positions in the id-sorted COCO-5k list."""
    return sorted(np.random.default_rng(seed).permutation(len(ids))[:N_SMALL].tolist())


def stage_data(args) -> None:
    import pandas as pd

    download(args.raw)
    caps = captions_by_image(args.raw / "annotations" / "captions_val2017.json")
    ids = sorted(caps)
    rows = []
    for i in ids:
        c = (caps[i] + [""] * 5)[:5]
        rows.append({"image_id": i, "file": f"{i:012d}.jpg", "caption": c[0],
                     **{f"caption_{j + 1}": c[j] for j in range(1, 5)}})  # fmt: skip
    df = pd.DataFrame(rows)
    assert len(df) == 5000 and (df["caption"].str.len() > 0).all()
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "d2.parquet")
    sub = coco1024(ids)
    (args.out / "coco1024.json").write_text(json.dumps([rows[p]["caption"] for p in sub]))
    (args.out / "coco1024_files.json").write_text(json.dumps([rows[p]["file"] for p in sub]))
    train = captions_by_image(args.raw / "annotations" / "captions_train2017.json")
    with (args.out / "train_captions.txt").open("w", encoding="utf-8") as fh:
        for i in sorted(train):
            for c in train[i]:
                fh.write(c + "\n")
    log(f"COCO-5k: {len(df)} images; COCO-1024: {len(sub)}; train captions: {sum(map(len, train.values()))}")


class Images:
    """Images decoded on access, converted to RGB (COCO has some greyscale images)."""

    def __init__(self, folder: Path, files: list[str]):
        self.folder, self.files = folder, files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image

        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return Image.open(self.folder / self.files[i]).convert("RGB")


class ImageRecords(Images):
    """platonic-rep reads `dataset[j]['image']`."""

    def __getitem__(self, i):
        return {"image": super().__getitem__(i)}


def stage_vit(args) -> None:
    import pandas as pd
    import torch

    X16 = _module("exp016_extract", ROOT / "exp-016-positive-controls" / "extract.py")
    df = pd.read_parquet(args.out / "d2.parquet", columns=["file"])
    images = Images(args.raw / "val2017", df["file"].tolist())
    for key, name in VITS_5K.items():
        if args.only_1024 or (args.out / "features" / f"{key}__d2l.pt").exists():
            continue
        feats = X16.vit_cls(name, images, args.batch, "cuda")  # [n, L, d]
        X16.save(args.out, key, "d2", feats, None, {"model": name, "source": "COCO val2017"})
        del feats
        torch.cuda.empty_cache()

    # PRH's 17 vision models on COCO-1024, through platonic-rep's own extractor
    sys.path.insert(0, str(REPO / "platonic-rep"))
    from aristotelian.prh.prh_models import get_models
    from extract_features import extract_lvm_features  # platonic-rep

    from geoprh import activation_cache as ac

    _, lvms = get_models("val")
    files = json.loads((args.out / "coco1024_files.json").read_text())
    data = ImageRecords(args.raw / "val2017", files)
    tmp = args.scratch / "lvm"
    ns = SimpleNamespace(output_dir=str(tmp), dataset=DATASET, subset=SUBSET, pool="cls",
                         force_remake=False, batch_size=16)  # fmt: skip
    variant = ac.Variant(dataset=DATASET, subset=SUBSET, pool="cls", caption_idx=None, modality="vision")
    import utils  # platonic-rep

    for m in lvms:
        if ac.cached_layers(args.cache, m, variant):
            continue
        extract_lvm_features([m], data, ns)
        f = Path(utils.to_feature_filename(str(tmp), DATASET, SUBSET, m, pool="cls", prompt=None, caption_idx=None))
        n = ac.push_model(args.cache, m, variant, f, extractor="exp-034 prepare.py via platonic-rep")
        f.unlink()
        log(f"lvm {m}: {n} layers cached")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["data", "vit"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw", type=Path, default=Path("/root/coco"))
    p.add_argument("--cache", type=Path, default=Path("/root/exp034/activations"))
    p.add_argument("--scratch", type=Path, default=Path("/root/exp034"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--only-1024", action="store_true", help="vit: skip DINOv2/CLIP on COCO-5k (exp-037)")
    a = p.parse_args()
    {"data": stage_data, "vit": stage_vit}[a.stage](a)


if __name__ == "__main__":
    main()
