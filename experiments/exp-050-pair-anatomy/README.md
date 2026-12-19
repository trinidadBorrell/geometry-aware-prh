# exp-050: which caption pairs carry the LLMs' lead over word counts (COCO caption 1)

**Status: rules and code fixed 2026-12-19, before any score.** Rules: `../protocol-acl2027.md`, changelog of
2026-12-19 (exp-050).

## Question

exp-048 measured how much of the LLMs' agreement with images is left once a word-level representation is accounted
for. It could not say what that agreement is. This experiment looks at the pairs of captions behind the score.

## Accounting

Mutual 10-NN counts, for each image, how many of its caption's 10 nearest captions are also among its 10 nearest
images. Call (i, j) a pair of a representation when caption j is among caption i's 10 nearest, and confirmed when
image j is among image i's 10 nearest. The score is confirmed pairs / 10n, so

    intact - counts = (confirmed pairs only the LLM has - confirmed pairs only counts has) / 10n

exactly. Every gained or lost pair can then be inspected:
- what the two captions share (a content word, only a stem, only function words, nothing);
- which simpler representation already has it: word weights (`tfidf_wt`), word meaning (`fasttext_wt`), the LLM's own
  word vectors (embedding layer), the LLM reading the words in shuffled order;
- what is left for word order.

## Files

- `lists.py` (GPU pod): 10-NN lists of the five vision models (7 layers), six word-level representations, and per
  LLM the intact, embedding-layer and shuffled-caption lists at E1's best layers. Checks against E1's stored per-image
  overlaps. The shuffled-caption features were never stored, so the LLMs run again (E1's code and seeds).
- `pairs.py` (CPU): readouts 1-5 of the protocol entry, `analysis.md` and `analysis.json`.
- `../../tests/test_exp050_pairs.py`: pair classes, the identities against a pair-by-pair loop, the whole analysis on
  synthetic lists.
- `../../infra/runpod/run_exp050.sh`: smoke run, lists, analysis, self-termination.
