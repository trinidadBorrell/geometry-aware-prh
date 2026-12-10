"""exp-036 (E1) data: caption sets of the four regimes and the vision features, protocol §1-§2.

Stages (each skips what exists):
- `docci`:    DOCCI descriptions + images (train + test), the seed-0 subset of 10,240 as exp-022
              drew it (evaluation) and the remainder (development); images downscaled to 512 px
              once, as exp-022. -> <data>/docci.parquet (example_id, caption, image, role)
- `wit`:      WIT held-out rows from Koepke et al.'s wit_1m (the evaluation set is its first
              10,240 rows, exp-006/016): rows 10,240-20,479 with images (development) and the
              captions of rows 20,480-120,479 (domain-fitted word vectors). The first 64 rows are
              checked against exp-016's d2.parquet. -> <data>/wit_dev.parquet, wit_fit.parquet
- `coco`:     COCO val2017 (evaluation, exp-034's d2.parquet order), 5,000 train2017 images drawn
              with seed 0 (development), all train2017 captions (domain fit).
              -> <data>/coco_dev.parquet, coco_fit.txt
- `captions`: caption sets (first sentence, first 3, full) with spaCy en_core_web_sm's sentence
              recogniser. -> <data>/captions_<dataset>_<role>.parquet, one column per set
- `vision`:   the five vision models x datasets, 7 evenly spaced blocks (exp-016's layer rule and
              file format), cache first: /workspace/activations/<model>/<dataset>/features.pt with
              meta.json. Existing WIT-10k features of exp-016 (CLS) and exp-027 (I-JEPA mean) are
              linked by path in vision_index.json instead of recomputed. Development sets: DINOv2-g only
              (the robustness protocol reads the primary vision model).
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCCI_TEXT = "https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines"
DOCCI_IMAGES = "https://storage.googleapis.com/docci/data/docci_images.tar.gz"
WIT_REPO = "datasets/askoepke/wit_1m_recaptioned"
COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_VAL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_IMG = "http://images.cocodataset.org/train2017/{}"
N_EVAL, N_FIT = 10240, 100_000
VISION = {  # key -> (model, pooling)
    "dinov2g": ("vit_giant_patch14_dinov2.lvd142m", "cls"),
    "maeh": ("vit_huge_patch14_224.mae", "cls"),
    "ijepah": ("facebook/ijepa_vith14_1k", "avg"),
    "augregl": ("vit_large_patch16_224.augreg_in21k", "cls"),
    "cliph": ("vit_huge_patch14_clip_224.laion2b", "cls"),
}
SETS = {  # dataset -> {set: (source column, sentences or None = full)}
    "wit": {"orig": ("caption", None), "g1": ("gemini_caption", 1), "g3": ("gemini_caption", 3),
            "gfull": ("gemini_caption", None)},
    "coco": {"c1": ("caption", None)},
    "docci": {"d1": ("caption", 1), "d3": ("caption", 3), "dfull": ("caption", None)},
}  # fmt: skip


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


def _resize(blob: bytes) -> bytes | None:
    from PIL import Image

    try:
        im = Image.open(io.BytesIO(blob)).convert("RGB")
    except OSError:
        return None
    im.thumbnail((512, 512), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


# ---------------------------------------------------------------- data


def stage_docci(a) -> None:
    import tarfile

    import pandas as pd

    target = a.data / "docci.parquet"
    if target.exists():
        return
    raw = a.raw / "docci"
    raw.mkdir(parents=True, exist_ok=True)
    txt, tgz = raw / "descriptions.jsonl", raw / "images.tar.gz"
    for url, f in ((DOCCI_TEXT, txt), (DOCCI_IMAGES, tgz)):
        if not f.exists():
            log(f"downloading {url}")
            urllib.request.urlretrieve(url, f)
    rows = [json.loads(x) for x in txt.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("split", "train") in ("train", "test")]
    order = np.random.default_rng(0).permutation(len(rows))  # exp-022's draw
    role = {rows[i]["example_id"]: ("eval" if j < N_EVAL else "dev") for j, i in enumerate(order)}
    desc = {r["example_id"]: r["description"] for r in rows}
    ids, blobs = [], []
    with tarfile.open(tgz) as tar:
        for m in tar:
            stem = Path(m.name).stem
            if m.isfile() and stem in desc:
                ids.append(stem)
                blobs.append(tar.extractfile(m).read())
    log(f"DOCCI: {len(ids)} of {len(desc)} images found; resizing")
    with ProcessPoolExecutor(a.workers) as pool:
        small = list(pool.map(_resize, blobs, chunksize=32))
    del blobs
    keep = [i for i, b in enumerate(small) if b is not None]
    df = pd.DataFrame({"example_id": [ids[i] for i in keep], "caption": [desc[ids[i]] for i in keep],
                       "image": [small[i] for i in keep], "role": [role[ids[i]] for i in keep]})  # fmt: skip
    # evaluation rows in the draw's order (exp-022's row order), then development
    rank = {rows[i]["example_id"]: j for j, i in enumerate(order)}
    df = df.iloc[np.argsort([rank[e] for e in df["example_id"]], kind="stable")].reset_index(drop=True)
    df.to_parquet(target)
    tgz.unlink(missing_ok=True)
    log(f"DOCCI: {(df.role == 'eval').sum()} evaluation, {(df.role == 'dev').sum()} development rows")


def _wit_files():
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(f for f in fs.glob(f"{WIT_REPO}/**/*.parquet") if "wit_1m" in f and "wit_1024" not in f)
    assert files, "no wit_1m parquet files found"
    return fs, files


def _wit_rows(start: int, stop: int, columns: list[str]):
    """Rows [start, stop) of wit_1m in file order, only `columns`, one row group at a time."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    fs, files = _wit_files()
    pos, out = 0, []
    for f in files:
        pf = pq.ParquetFile(fs.open(f, "rb"))
        for g in range(pf.num_row_groups):
            m = pf.metadata.row_group(g).num_rows
            if pos + m > start and pos < stop:
                t = pf.read_row_group(g, columns=columns)
                lo, hi = max(start - pos, 0), min(stop - pos, m)
                out.append(t.slice(lo, hi - lo))
            pos += m
            if pos >= stop:
                return pa.concat_tables(out).to_pandas()
    return pa.concat_tables(out).to_pandas()


def stage_wit(a) -> None:
    import pandas as pd

    ev = pd.read_parquet(a.exp016 / "d2.parquet", columns=["caption"])
    head = _wit_rows(0, 64, ["original_caption"])
    same = (head["original_caption"].str.strip() == ev["caption"].iloc[:64].str.strip()).mean()
    assert same > 0.95, f"wit_1m row order differs from exp-016's d2 ({same:.2f} of 64 match)"
    if not (a.data / "wit_dev.parquet").exists():
        dev = _wit_rows(N_EVAL, 2 * N_EVAL, ["image", "original_caption", "gemini_caption"])
        imgs = dev["image"].map(lambda x: x["bytes"] if isinstance(x, dict) else x).tolist()
        with ProcessPoolExecutor(a.workers) as pool:
            small = list(pool.map(_resize, imgs, chunksize=32))
        dev = pd.DataFrame({"caption": dev["original_caption"], "gemini_caption": dev["gemini_caption"],
                            "image": small})  # fmt: skip
        dev = dev[dev["image"].notna()].reset_index(drop=True)
        dev.to_parquet(a.data / "wit_dev.parquet")
        log(f"WIT development: {len(dev)} rows")
    if not (a.data / "wit_fit.parquet").exists():
        fit = _wit_rows(2 * N_EVAL, 2 * N_EVAL + N_FIT, ["original_caption", "gemini_caption"])
        fit.rename(columns={"original_caption": "caption"}).to_parquet(a.data / "wit_fit.parquet")
        log(f"WIT fit captions: {len(fit)} rows")


def stage_coco(a) -> None:
    import zipfile

    import pandas as pd

    raw = a.raw / "coco"
    raw.mkdir(parents=True, exist_ok=True)
    for url in (COCO_ANN, COCO_VAL):
        z = raw / Path(url).name
        if not (raw / f".{z.name}.done").exists():
            log(f"downloading {url}")
            urllib.request.urlretrieve(url, z)
            with zipfile.ZipFile(z) as f:
                f.extractall(raw)
            z.unlink()
            (raw / f".{z.name}.done").touch()
    PC = _module("exp034_prepare", ROOT / "exp-034-coco-replication" / "prepare.py")
    train = PC.captions_by_image(raw / "annotations" / "captions_train2017.json")
    if not (a.data / "coco_fit.txt").exists():
        with (a.data / "coco_fit.txt").open("w", encoding="utf-8") as fh:
            for i in sorted(train):
                for c in train[i]:
                    fh.write(c + "\n")
    if not (a.data / "coco_dev.parquet").exists():
        ids = sorted(train)
        pick = sorted(np.random.default_rng(0).permutation(len(ids))[:5000].tolist())
        files = [f"{ids[p]:012d}.jpg" for p in pick]

        def get(f):
            with urllib.request.urlopen(COCO_IMG.format(f), timeout=60) as r:
                return r.read()

        with ThreadPoolExecutor(32) as pool:
            blobs = list(pool.map(get, files))
        with ProcessPoolExecutor(a.workers) as pool:
            small = list(pool.map(_resize, blobs, chunksize=32))
        pd.DataFrame({"image_id": [ids[p] for p in pick], "caption": [train[ids[p]][0] for p in pick],
                      "image": small}).to_parquet(a.data / "coco_dev.parquet")  # fmt: skip
        log("COCO development: 5000 train2017 images")


def _sources(a) -> dict:
    """(dataset, role) -> DataFrame with the caption columns."""
    import pandas as pd

    out = {
        ("wit", "eval"): pd.read_parquet(a.exp016 / "d2.parquet", columns=["caption", "gemini_caption"]).iloc[:N_EVAL],
        ("coco", "eval"): pd.read_parquet(a.exp034 / "d2.parquet", columns=["caption", "file"]),
    }
    d = pd.read_parquet(a.data / "docci.parquet", columns=["caption", "role"])
    out[("docci", "eval")] = d[d.role == "eval"].reset_index(drop=True)
    out[("docci", "dev")] = d[d.role == "dev"].reset_index(drop=True)
    for ds in ("wit", "coco"):
        f = a.data / f"{ds}_dev.parquet"
        if f.exists():
            out[(ds, "dev")] = pd.read_parquet(f, columns=[c for c in ("caption", "gemini_caption") if ds == "wit" or c == "caption"])
    return out


def first_sentences(nlp, texts: list[str], k: int) -> list[str]:
    out = []
    for doc in nlp.pipe(texts, batch_size=256):
        sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        out.append(" ".join(sents[:k]) if sents else doc.text.strip())
    return out


def stage_captions(a) -> None:
    import pandas as pd
    import spacy

    nlp = spacy.load("en_core_web_sm", exclude=["parser", "ner", "lemmatizer", "attribute_ruler", "tagger"])
    nlp.enable_pipe("senter")
    nlp.max_length = 2_000_000
    stats = {}
    for (ds, role), df in _sources(a).items():
        f = a.data / f"captions_{ds}_{role}.parquet"
        if f.exists():
            continue
        cols = {}
        for name, (src, k) in SETS[ds].items():
            texts = [" ".join(str(t).split()) for t in df[src].tolist()]
            cols[name] = texts if k is None else first_sentences(nlp, texts, k)
            words = pd.Series(cols[name]).str.split().str.len()
            stats[f"{ds}/{role}/{name}"] = {"n": len(texts), "words_median": float(words.median()),
                                            "words_p90": float(words.quantile(0.9))}  # fmt: skip
        pd.DataFrame(cols).to_parquet(f)
        log(f"captions {ds}/{role}: {', '.join(f'{k} {v}' for k, v in stats.items() if k.startswith(f'{ds}/{role}/'))}")
    if stats:
        (a.data / "caption_stats.json").write_text(json.dumps(stats, indent=1))


# ---------------------------------------------------------------- vision


def _images(a, ds: str, role: str):
    import pandas as pd
    from PIL import Image

    X16 = _module("exp016_extract", ROOT / "exp-016-positive-controls" / "extract.py")
    if ds == "wit" and role == "eval":
        return X16.load_d2(a.exp016 / "d2.parquet", N_EVAL)[2]
    if ds == "coco" and role == "eval":
        files = pd.read_parquet(a.exp034 / "d2.parquet", columns=["file"])["file"].tolist()
        folder = a.raw / "coco" / "val2017"
        return X16.LazyImages(len(files), lambda i: Image.open(folder / files[i]))
    src = {"docci": a.data / "docci.parquet"}.get(ds, a.data / f"{ds}_{role}.parquet")
    df = pd.read_parquet(src, columns=["image", "role"] if ds == "docci" else ["image"])
    if ds == "docci":
        df = df[df.role == role]
    blobs = df["image"].tolist()
    return X16.LazyImages(len(blobs), lambda i: Image.open(io.BytesIO(blobs[i])))


def _existing(a, key: str) -> Path | None:
    """WIT-10k features already on the volume (exp-016 CLS, exp-027 I-JEPA mean)."""
    model, pool = VISION[key]
    if pool == "cls":
        f = a.exp016 / "features" / f"{model}__cls__d2l.pt"
        return f if f.exists() else None
    hits = sorted(a.exp027.glob(f"features/*{model.split('/')[-1]}*__d2l.pt")) if a.exp027 else []
    return hits[0] if hits else None


def stage_vision(a) -> None:
    import torch

    X16 = _module("exp016_extract", ROOT / "exp-016-positive-controls" / "extract.py")
    X27 = _module("exp027_extract", ROOT / "exp-027-ijepa-vs-llm" / "extract.py")
    index_f = a.data / "vision_index.json"
    index = json.loads(index_f.read_text()) if index_f.exists() else {}
    jobs = [(ds, "eval", k) for ds in a.datasets for k in VISION]
    jobs += [(ds, "dev", "dinov2g") for ds in a.datasets]
    for ds, role, key in jobs:
        tag = f"{ds}_{role}"
        if f"{key}/{tag}" in index and Path(index[f"{key}/{tag}"]).exists():
            continue
        if ds == "wit" and role == "eval" and (f := _existing(a, key)) is not None:
            index[f"{key}/{tag}"] = str(f)
            index_f.write_text(json.dumps(index, indent=1))
            continue
        model, pool = VISION[key]
        out = a.activations / model.replace("/", "__") / f"{tag}_7blocks"
        f = out / "features.pt"
        if not f.exists():
            images = _images(a, ds, role)
            if pool == "cls":
                feats = X16.vit_cls(model, images, a.batch, "cuda")
            else:
                m = X27.load_ijepa(model, "cuda")
                with torch.no_grad():
                    feats = X27.ijepa_mean(m, X27.timm_transform(), images, a.batch, "cuda", model)
                del m
            n = feats.shape[0]
            idx = X16.layer_subset(feats.shape[1], max(n, X16.N_SMALL + 1))
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"layers": X16._half(feats[:, idx]), "layer_idx": idx,
                        "meta": {"model": model, "pool": pool, "dataset": tag, "n": n}}, f)  # fmt: skip
            (out / "meta.json").write_text(json.dumps({
                "model": model, "layers": idx, "dataset": tag, "pool": pool, "seed": 0,
                "dtype": str(X16._half(feats[:1]).dtype), "shape": [n, len(idx), feats.shape[2]],
                "made_by": "exp-036 prepare.py vision"}, indent=1))  # fmt: skip
            log(f"vision {key} {tag}: {tuple(feats.shape)} -> {f}")
            del feats
            torch.cuda.empty_cache()
        index[f"{key}/{tag}"] = str(f)
        index_f.write_text(json.dumps(index, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stages", help="comma-separated: docci,wit,coco,captions,vision")
    p.add_argument("--data", type=Path, required=True, help="output folder (captions, small parquets)")
    p.add_argument("--raw", type=Path, default=Path("/root/exp036/raw"))
    p.add_argument("--exp016", type=Path, required=True, help="exp-016 output (d2.parquet, features/)")
    p.add_argument("--exp027", type=Path, default=None, help="exp-027 output (features/)")
    p.add_argument("--exp034", type=Path, required=True, help="exp-034 output (d2.parquet)")
    p.add_argument("--activations", type=Path, default=Path("/workspace/activations"))
    p.add_argument("--datasets", type=lambda s: s.split(","), default=["wit", "coco", "docci"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    fns = {"docci": stage_docci, "wit": stage_wit, "coco": stage_coco, "captions": stage_captions,
           "vision": stage_vision}  # fmt: skip
    for s in a.stages.split(","):
        log(f"stage {s}")
        fns[s](a)


if __name__ == "__main__":
    main()
