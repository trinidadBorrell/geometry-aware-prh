"""exp-055 (local, CPU): lemma sets as sparse matrices, and document frequencies of the lemmas in WikiText-103.

    uv run python experiments/exp-055-overlap-frontier/prep.py
A lemma occurs in a paragraph if one of its surface forms does; each surface form counts for the lemma it most often has in
the captions, so WikiText itself is never tagged. Paragraphs as in exp-036 (more than 50 characters).
Writes results/exp-055-overlap-frontier/prep/{lemmas.json, <set>.npz}.
"""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("results/exp-055-overlap-frontier")
SETS = ["wit/orig", "coco/c1", "docci/dfull", "wit/gfull"]
SHARDS = 12


def read(key: str) -> tuple[list[list[str]], list]:
    """(lemmas per caption, [surface, lemma, count]); the parts of lemmas.py are interleaved."""
    files = sorted((OUT / "lemmas").glob(f"lem_{key.replace('/', '_')}_*.json"), key=lambda f: int(f.stem.rsplit("_", 1)[1]))
    parts = [json.loads(f.read_text()) for f in files]
    caps = [None] * sum(len(p["caps"]) for p in parts)
    for i, p in enumerate(parts):
        caps[i :: len(parts)] = p["caps"]
    return caps, [x for p in parts for x in p["sf"]]


def doc_freq(texts: list[str], surface: list[str], lemma_of: np.ndarray, n_lemmas: int) -> np.ndarray:
    """In how many texts each lemma occurs."""
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(vocabulary=surface, binary=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    to = sp.csr_matrix((np.ones(len(surface), np.float32), (np.arange(len(surface)), lemma_of)), shape=(len(surface), n_lemmas))
    df = np.zeros(n_lemmas, dtype=np.int64)
    for s in range(0, len(texts), 20_000):
        df += np.asarray(((cv.transform(texts[s : s + 20_000]) @ to) > 0).sum(0)).ravel()
    return df


def wikitext_shard(shard: int) -> tuple[int, np.ndarray]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    z = json.loads((OUT / "prep/lemmas.json").read_text())
    f = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/train-0000{shard % 2}-of-00002.parquet", repo_type="dataset")
    docs = [x for x in pq.read_table(f)["text"].to_pylist() if len(x) > 50][shard // 2 :: SHARDS // 2]
    return len(docs), doc_freq(docs, z["surface"], np.array(z["lemma_of"]), len(z["lemmas"]))


def main() -> None:
    (OUT / "prep").mkdir(parents=True, exist_ok=True)
    data, forms = {}, defaultdict(Counter)
    for key in SETS:
        data[key], sf = read(key)
        for a, b, n in sf:
            forms[a][b] += n
    lemmas = sorted({w for caps in data.values() for c in caps for w in c})
    col = {w: i for i, w in enumerate(lemmas)}
    surface = sorted(forms)
    lemma_of = [col[forms[s].most_common(1)[0][0]] for s in surface]
    z = {"lemmas": lemmas, "surface": surface, "lemma_of": lemma_of}
    (OUT / "prep/lemmas.json").write_text(json.dumps(z))
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(wikitext_shard, range(SHARDS)))
    z |= {"wikitext_n": sum(n for n, _ in parts), "wikitext_df": sum(d for _, d in parts).tolist()}
    (OUT / "prep/lemmas.json").write_text(json.dumps(z))
    for key, caps in data.items():
        np.savez_compressed(OUT / "prep" / f"{key.replace('/', '_')}.npz", indptr=np.cumsum([0, *map(len, caps)]), indices=np.array([col[w] for c in caps for w in c], np.int32))
    idf = np.log((1 + z["wikitext_n"]) / (1 + np.array(z["wikitext_df"]))) + 1
    print(f"{len(lemmas)} lemmas, {len(surface)} forms, {z['wikitext_n']} paragraphs;", " ".join(f"{w} {idf[col[w]]:.1f}" for w in ("image", "lighting", "visible", "view", "man", "zebra")))


if __name__ == "__main__":
    main()
