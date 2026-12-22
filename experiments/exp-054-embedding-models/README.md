# exp-054: text embedding models of several sizes

**Status:** done 2026-12-22.

**Question.** Do text embedding models converge towards vision with size as LLMs do? At similar size, which align better? Where do they stand against
word-level references, among all captions and among captions that share no word (or no noun)? How far do text representations agree with each other?

## Models

| model | parameters | documented readout | MTEB (eng, v2), model card |
|---|---:|---|---:|
| Qwen3-Embedding-0.6B / 4B / 8B | 0.6B / 4B / 8B | last token, final layer | 70.7 / 74.6 / 75.2 |
| granite-embedding-small-english-r2 / english-r2 | 47M / 149M | CLS token, final layer | 61.1 / 62.8 |
| EmbeddingGemma-300m | 0.3B | token mean and two dense layers | 69.7 |
| Qwen3-0.6B / 4B / 8B-Base | 0.6B / 4B / 8B | none (LLMs) | - |

- EmbeddingGemma is loaded from `unsloth/embeddinggemma-300m`, whose weights and tokenizer have the same sha256 as Google's. The PI accepts its licence.
- Qwen3-Embedding-8B was scored in exp-052, its other readouts only among all captions. It is run again to pair every size under every rule; its `own` scores
  must match exp-052's within .004.

## Design (fixed before any score of the new models)

- Caption sets, candidate rules, vision models, k = 10 and 100, 50 random pairings: as exp-052 (`score.py`). Linear CKA as exp-053, 20 pairings.
- **k/N curve:** every readout at k/n from 0.1 to 10%, scored as in exp-053 (20 pairings) and saved in `kn.jsonl` for later use; its raw scores at k = 10 and 100
  must equal those of `score.py`.
- **Readouts:** `own`: the documented embedding. `token` and `mean`: the embedding token, or the mean over the caption's tokens, at every layer,
  prepared like the LLMs; calibrated alignment takes the maximum over layers for the data and for each random pairing.
- **Trend:** one slope of calibrated alignment on log10 parameters within families, for 22 LLMs (the 19 and the three Qwen3 base models) and for the
  embedding families with several sizes (Qwen3-Embedding, Granite). Embedding models have no HellaSwag score, so size is the common axis. 95% intervals
  over images, models fixed; no p-values for five embedding models in two families.
- **Similar size:** Qwen3-Embedding 0.6B, 4B, 8B against the mean of the LLMs with 0.4-0.7B, 2.9-4.1B and 6.5-8.5B parameters.
- **Text against text:** calibrated alignment between all pairs of 22 LLMs, six embedding models and the word-level representations (`text.py`, `agree.py`).
- **Changed on 2026-12-22, after the first scores were seen, at the PI's request:** the original primary contrast, embedding model minus its base model, was
  dropped (`analyze.py` still computes it). Slope, similar-size and text-to-text comparisons above were defined then; they are descriptive.
- **Prompts:** no instruction for captions, as the cards say for documents. EmbeddingGemma documents a document prompt: with it (`own`) and without (`plain`).
- **Checks:** `own` against sentence-transformers' output (cosine > .999), tiny-model tests in `tests/test_exp054.py`.
- **Caption data:** no card names COCO or Flickr30k captions, but Granite's says that part of its data is proprietary and Qwen's does not list its data.
  A lead on COCO could therefore come from seen captions; the other sets are the check.

## Run

`infra/runpod/run_exp054.sh` on two pods: ROLE=a the 8B pair, ROLE=b the rest. Outputs: `/workspace/results/oddharak/exp-054-embedding-models/{a,b}/`;
features under `/workspace/activations/<model>/` (own output of every model; all layers of the base models, about 20 GB).

## Results

`compare.py` (slope, similar size, word-level references), `agree.py` (text to text), figure and tables: `paper/make_figures.py fig_embedding`,
`paper/make_exp054.py`. Mean of four vision models, mutual k-NN, k = 10, own output.

| | short Wikipedia all / no word | COCO all / no word | DOCCI all / no noun | long Wikipedia all / no noun |
|---|---|---|---|---|
| slope per tenfold parameters, LLMs | .014 / .013 | .008 / .014 | .026 / .017 | .026 / .015 |
| slope, embedding models | .012 / .011 | .007 / .014 | .027 / .024 | .023 / .031 |
| embedding minus LLMs, 0.5-0.6B | +.004 / +.003 | +.041 / +.048 | +.056 / +.009 | +.004 / -.042 |
| 3-4B | -.002 / -.003 | +.040 / +.045 | +.058 / +.010 | +.001 / -.028 |
| 7-8B | -.000 / -.002 | +.039 / +.048 | +.059 / +.014 | +.002 / -.026 |

- Slopes of embedding models lie inside the range of the LLM families in every case.
- All six exceed every word-level reference on short Wikipedia, COCO and DOCCI, with and without shared words; on long descriptions TF-IDF exceeds three of
  them, and without shared nouns the best word vectors exceed all six. With tokens averaged at the best layer, that deficit turns into a lead (+.006 to +.017).
- LLM-LLM agreement (other family) .46 to .67, embedding-embedding .26 to .54, LLM-embedding .18 to .38. Among captions without a shared content word LLMs
  still agree with word counts (COCO .17), embedding models do not (.01): only function words can produce this.
- Agreement of LLMs with embedding models rises with LLM size on all sets and rules (.004 to .049 per tenfold parameters).
- Checks: own output against sentence-transformers, cosine >= .9996; Qwen3-Embedding-8B within .0004 of exp-052; self-overlap of every representation is 1.
- Other scales (`scales.py`): at k = 100 LLMs gain more with size on the short sets (COCO .023 against .007), slopes stay close on the long ones. Linear CKA:
  slopes embedding / LLMs .032 / .035, .016 / .009, .045 / .032, .076 / .040 (short Wikipedia, COCO, DOCCI, long Wikipedia); at similar size the lead
  stays on COCO (+.033 to +.052), vanishes on DOCCI, and turns negative on long Wikipedia (-.035 to -.073).
- k/N curves of every readout are saved in `{a,b}/kn.jsonl`; raw scores at k = 10 and 100 equal those in `rows/` within 1e-5.
