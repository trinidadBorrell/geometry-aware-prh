# exp-044: alignment against the neighbourhood size

**Status: run 2026-12-15 on an RTX PRO 4500 (2.8 h, $1.63).** All readers reproduce the stored exp-036 scores to 0.0005.

Question: do LLMs keep their lead over word counts and word vectors when a caption's neighbourhood gets larger?
Mutual k-NN at equal fractions k/n (0.1% to 10%), so that the four caption sets can be compared. Design and readouts:
`../protocol-acl2027.md`, changelog of 2026-12-15.

- `run.py`: features, tie rule and best-layer rule of exp-036. Every reader that exp-036 scored must reproduce its stored
  k = 10 and 100 scores to 0.004, or the job stops.
- `../../infra/runpod/run_exp044.sh`: pod runner, terminates its own pod.
- `../../tests/test_exp044_neighbourhood.py`: the rank-based grid equals direct mutual k-NN, also under re-pairing.
- `analyze.py`: levels and contrasts, writes `results/exp-044-neighbourhood-size/analysis.json`.

The first launch ran out of GPU memory on BLOOMZ-7b1 (16,000 tokens per batch on 32 GB); the rest ran with 5,000.

## Results

LLM minus GloVe (unweighted), mean over ten LLMs and the four vision models trained without captions. All ten LLMs are ahead in every cell. Mutual k-NN
is not linear in k, so neither growth nor tapering along a row shows that the readers diverge or converge.

| k/n | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|---|---|
| Wikipedia, short | .023 | .028 | .036 | .043 | .050 | .057 | .060 |
| COCO | .008 | .013 | .025 | .040 | .052 | .056 | .053 |
| DOCCI | .087 | .096 | .105 | .110 | .113 | .111 | .099 |
| Wikipedia, long | .048 | .052 | .055 | .057 | .057 | .056 | .051 |

With word weights on COCO: TF-IDF ties the LLMs for the closest neighbours and falls behind from 2%; weighted GloVe is passed at
about 5%; weighted fastText stays ahead of all ten LLMs at every size.
