# exp-046: unimodal alignment, word-vector medians, capability on calibrated scores

Every score is calibrated alignment: best layer pair of the two representations, minus the mean of the same maximum over random re-pairings (mutual k-NN, k = 10 unless noted). No new forward passes; all features come from earlier experiments.

| Stage (`cpu.py`) | Question | Output |
|---|---|---|
| `pairs` | Vision-vision, LLM-LLM (COCO), words-vision and words-LLM, four caption sets | `pairs.jsonl` |
| `wit1024` | Word-level baselines on PRH's 1,024 Wikipedia images | `wit1024.jsonl` |
| `captions` | Five COCO caption sets; one representation on two people's captions | `captions.jsonl` |
| `panel` | The nine further LLMs on COCO (19 in all) | `panel.jsonl` |
| `kn`, `disjoint` | Five word-vector sets over k/N and between captions that share no content word | `kn.jsonl`, `disjoint.jsonl` |

`analyze.py` writes `results/exp-046-unimodal/analysis.json`; the paper's scripts read it.

## Results
- **Check:** stored E1 scores reproduced to .0002, word-disjoint ones (exp-040) to .0002.
- **Unimodal vs cross-modal, COCO (median):** LLM-LLM .661, vision-vision .374, LLM-vision .083. Word vectors-LLM .344, word counts-LLM .452. On every caption set the lowest unimodal pair exceeds the highest LLM-vision pair.
- **Two captions:** an LLM agrees with itself across two people's captions at .073 to .104. All ten LLMs align better with DINOv2 (.088 to .115), the supervised ViT and CLIP; not with I-JEPA and MAE.
- **Median of five word-vector sets:** LLMs lead by +.022 / +.008 / +.075 / +.048 (short Wikipedia, COCO, DOCCI, long Wikipedia). Weighted: +.021 / -.005 / +.057 / +.043.
- **Word-disjoint:** on COCO the lead over the median grows from +.008 to +.022 at k = 10, but not at k = 100 (.037 to .033). Weighted fastText stays ahead of the LLMs by .010.
- **Capability:** within-family slopes are positive for four benchmarks on all caption sets. 19 LLMs: p <= .011. Ten LLMs (two per family): p = .057 at best, the smallest possible.

## Not covered
LLM-LLM pairs on DOCCI and the two 10,240-image Wikipedia sets: no LLM features are stored for them.

## Run
CPU pod (cpu3c, 16 vCPU, 32 GB) via `infra/runpod/run_exp046.sh`, about one hour. `run.py` is the GPU version; `cpu.py` imports its loaders.
