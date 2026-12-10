# exp-034: the WIT analyses on COCO (human captions)

**Status:** planned 2026-11-29 · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-034-coco-replication/`, local copy in `results/exp-034-coco-replication/`

## Why

Findings 1, 2 and 4 rest on Wikipedia images (WIT). Their captions are of two extreme kinds: short reference captions, often non-visual ("Samuel W. Gould, US Representative from Maine"), and 600-token generated descriptions.

COCO captions sit in between: short (about 10 words), human-written, and describing the whole image. COCO also has 5 captions per image. Repeating the WIT analyses on COCO tests whether the paper's claims hold on a second image collection with ordinary human captions. It also gives Finding 3 (SugarCrepe++, also COCO val2017) a matching base.

## Data

- **Images:** COCO val2017, 5000 images. Captions: `captions_val2017.json`, 5 per image (annotations CC BY 4.0; images under their Flickr licences, research use).
- **Primary caption:** the first caption by annotation id. Captions 2-5 are used for one robustness check.
- **Two scales, mirroring WIT:**

| Set | n | Mirrors | Used for |
|---|---|---|---|
| COCO-5k | 5000 (all val images) | WIT-10k | Findings 1 and 2: ladder, input edits, depth |
| COCO-1024 | 1024 (fixed seed-0 subset of COCO-5k) | PRH's WIT-1024 | Finding 4: 15 LLMs x 17 ViTs, null of the max, capability |

## Analyses

### A. The ladder on COCO-5k (Finding 1; mirrors exp-029 and exp-032 A)

- **Text representations:**
  - TF-IDF variants;
  - 1-2-grams and content-word bigrams;
  - static word vectors: exp-029's Wikipedia-10x and C4 vectors, GloVe, and "same-source" vectors fitted on COCO train2017 captions, the analogue of exp-028's caption vectors;
  - the 4 main LLMs (BLOOMZ-1b7, BLOOMZ-7b1, OpenLLaMA-7B, LLaMA-13B), all layers;
  - Llama-3.1-8B and Qwen2.5-7B, so the ladder includes current models.
- **Vision:** DINOv2-g and CLIP-H, 7 stored layers (exp-016 extraction).
- **Selection:** held-out halves, both directions; mutual kNN k = 10, 100, 1000 and linear CKA, calibrated.
- **Caption check:** the ladder repeated on caption 2. Are the levels and the ordering a property of COCO, or of which human wrote the caption?

### B. Input edits on COCO-5k (Finding 2; mirrors exp-032 B and exp-026)

- **Conditions:** intact, words shuffled (seeds 0 and 1), no function words, no function words then shuffled, no nouns, and nouns only, with random-deletion controls.
- **LLMs:** OpenLLaMA-7B, BLOOMZ-7b1 and Llama-3.1-8B. The third answers "the edits use only old LLMs".
- **Readouts:** every LLM layer x 7 ViT layers, so Finding 2's depth figures can be drawn for COCO and WIT together.

### C. Capability on COCO-1024 (Finding 4; mirrors exp-031)

- **Models:** the same 15 LLMs, intact and words shuffled (seed 0), against PRH's 17 ViTs.
- **Scoring:** calibrated with the null of the max (200 permutations, `geoprh.prh_calibration`).
- **Capability:** the existing harness scores (exp-031 `bench/`); nothing new to run.

### D. Two human captions of the same image (cheap, CPU)

How far apart are captions 1 and 2 of the same image, as seen by words and by each LLM? This gives a text-side reference for the levels: how much of the alignment survives a different human describing the same image.

## Readouts, fixed before the run

1. **Ladder (A).**
   - Ordering of words, static vectors and LLMs at each measure.
   - Whether the bag of words matches the LLMs at fine scale. Prediction: between WIT's two caption types. COCO captions are short like WIT's originals but descriptive like Gemini's, so the words should be stronger than on WIT originals and weaker than on Gemini.
2. **Edits (B).**
   - Word-shuffled LLMs fall between the words and intact LLMs, in every LLM x ViT pair.
   - No function words stays close to intact.
   - The same pattern holds for Llama-3.1-8B.
3. **Capability (C).**
   - The range over LLMs is narrower shuffled than intact.
   - Per benchmark, the capability slope of intact alignment exceeds that of shuffled alignment, with mutual 10-NN Spearman and slope reported per ViT.
   - In CKA, the shuffled trend is about flat.
4. **Captions (A, D).** Ordering and level differences on caption 2 stay within the spread over LLM x ViT pairs on caption 1.

## Code: adapters, not new pipelines

1. `prepare_coco.py`:
   - downloads val2017 images and annotations to container disk;
   - writes `coco5k.parquet` in exp-016's `d2.parquet` schema (`image`, `caption`, plus `caption_2`... `caption_5`, `image_id`);
   - writes the COCO-1024 subset as texts and image lists for the PRH-protocol path.
2. **A caption-set option** (`--caption-sets name:column,...`) for exp-029 `run.py`, exp-032 `run_a.py` and exp-032 `run_b.py`. They currently hard-code WIT's `{orig, gemini}`. Default behaviour unchanged.
3. **exp-031 `extract.py`:** a dataset name and texts file for COCO-1024 (`TEXTS_FILE` already exists), and an LVM feature step for the 17 ViTs from an image list, written to the activation cache under `Variant(dataset="coco", subset="val2017_1024")`.
4. **Tests:** each adapter reproduces its WIT behaviour, by default arguments and the existing tests. Local smoke runs on 64 COCO images.

## Run plan and cost

All on one RTX PRO 4500 pod ($0.72/h), in this order (each stage resumable, rows written to the volume):

| Stage | Work | Estimate |
|---|---|---|
| 0 | download and prepare COCO; vision features (DINOv2, CLIP on 5k; 17 ViTs on 1024) | 0.5 h |
| A | 6 LLMs x 5k captions x 2 caption indices; lexical and static rungs on CPU | 0.7 h |
| B | 3 LLMs x 8 conditions x 5k, every layer scored | 1.2 h |
| C | 15 LLMs x 2 conditions x 1024, then calibration (15 x 17 x 2 pairs) | 1.5 h |
| D | local, from saved features | - |

**Total:** about 4 h, about $3. Only rows and summaries are saved to the volume (it is near quota). Features stay on container disk, except the small ones needed for D.

**Also in the same session:** the newer LLMs on SugarCrepe++ (exp-033 `score`, 3 LLMs, about 20 min). It reuses the COCO images already on disk.
