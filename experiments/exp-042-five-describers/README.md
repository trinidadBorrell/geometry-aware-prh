# exp-042: five COCO describers, the human counterpart of exp-033's paraphrase

**Status:** done 2026-12-12 · **Owner:** oddharak · **Code:** `five.py` (stages `lex` local, `run` pod, `report` local), pod runner `infra/runpod/run_exp042.sh` · **Outputs:** `/workspace/results/oddharak/exp-042-five-describers/`, local copy in `results/exp-042-five-describers/` (`five.json`, `five.md` with every table, `A_boot_values.pt`)

Saved features only (exp-039's LLM features of all five COCO captions, E1's COCO-5k vision features, exp-033's P1/P2 features): no forward passes. One RTX PRO 4000 pod, 29 min.

## Question

exp-033 found that the Mistral paraphrase P2, which keeps P1's meaning, aligns worse with vision than P1, and that inside an LLM P2 is farther from P1 than the false caption N. Is a meaning-preserving rewrite special, or does any change of wording cost as much? COCO gives five independent human captions per image: same image, different people, different words and sometimes different objects.

## Design

- **A. COCO-5k (n = 5000).** c1..c5 = the first five captions by annotation id. The order is arbitrary, so the five sets are exchangeable.
  - Each set against DINOv2-g and CLIP-H, calibrated mutual 10-NN and linear CKA, cell (text layer, ViT layer) chosen on the mean over the five sets.
  - Paired bootstrap over images (1000 resamples): all ten contrasts c_i - c_j.
  - Text-text without a ViT: c_i in representation a vs c_j in representation b.
- **B. exp-033's SugarCrepe++ images** (all in COCO-5k). P1 is one of the image's five COCO captions (C), de-gendered or truncated by SugarCrepe in 21-27% of items (swap_exact 146 of 568; lowest string match 0.53). O1..O4 = the other four.
  - At exp-033's cells: A(P1), A(P2), A(C), A(O) (mean of the four); contrasts P1 - P2, P2 - O, C - O, P1 - C.
  - Text-text inside one representation.
- **Representations:** word counts, GloVe (count x WikiText-103 IDF; count-weighted mean), ten LLMs in A, exp-033's five in B. Nothing fitted on the captions.
- **Checks:** A(P1), A(P2) reproduce exp-033 `clarify.json` to 0.0005 (count ties). The same caption text from the two LLM extractions (exp-033 vs exp-039, different clamp values) has row cosine >= 0.84 at the cell, and A(P1) - A(C) is within 0.009.

## Results

**A1. Who wrote the caption does not matter for vision alignment.** At n = 5000 the five sets differ by at most 0.005 in mutual 10-NN for every representation and both ViTs, with 0 of 10 pairs significant. CKA gives up to 0.011, significant only for word counts and two LLM cells.

| mutual 10-NN, mean over c1..c5 (n = 5000) | DINOv2 | CLIP |
|---|---|---|
| word counts | .060 | .066 |
| GloVe-wt | .112 | .120 |
| LLMs (10) | .089-.116 | .096-.125 |

**A2. LLM-LLM agreement is about the string, not the image.** Text-text, mutual 10-NN, n = 5000:

| pair | value |
|---|---|
| same caption, two LLMs | .579 (.475-.737) |
| two describers, one LLM | .092 (.073-.104) |
| two describers, two LLMs | .089 (.078-.100) |
| two describers: word counts / GloVe-wt | .037 / .106 |

- Changing the describer inside one LLM costs as much as changing both the describer and the LLM.
- Once the text changes, LLM-LLM agreement (.09) is at the level of LLM-vision agreement (.09-.12).
- GloVe keeps as much across describers as the best LLM.
- CKA: same caption, two LLMs .76-.95; two describers, one LLM .46-.62; GloVe-wt .56.

**B. The paraphrase aligns worse than another person's caption.** swap_exact (n = 568), mutual 10-NN, DINOv2 / CLIP; * = 95% CI excludes 0:

| representation | A(P1) | A(P2) | A(O) | P1 - P2 | P2 - O | C - O |
|---|---|---|---|---|---|---|
| word counts | .145 / .157 | .116 / .122 | .134 / .136 | +.029* / +.035* | -.018 / -.014 | +.005 / +.015 |
| GloVe-wt | .289 / .287 | .271 / .268 | .292 / .291 | +.018* / +.018* | -.021 / -.023 | -.005 / -.004 |
| BLOOMZ-7b1 | .300 / .308 | .264 / .272 | .287 / .292 | +.036* / +.036* | -.023 / -.020 | +.012 / +.015 |
| OpenLLaMA-7B | .298 / .303 | .256 / .259 | .285 / .288 | +.042* / +.045* | -.029* / -.029* | +.010 / +.013 |
| Llama-3.1-8B | .309 / .316 | .267 / .271 | .294 / .298 | +.042* / +.045* | -.026* / -.027* | +.015 / +.014 |
| Qwen2.5-7B | .294 / .299 | .233 / .229 | .270 / .278 | +.061* / +.070* | -.038* / -.049* | +.025* / +.024* |
| Gemma-2-9B | .321 / .330 | .280 / .278 | .309 / .314 | +.041* / +.052* | -.029* / -.037* | +.012 / +.016 |

- P2 - O is negative on all five sets for every LLM.
  - LLMs at k10: -.006 to -.049, significant in 28 of 50 cells.
  - Lexical rungs pay less: -.010 to -.041. The large lexical values come from word counts on replace_att.
- CKA: 48 of 50 LLM cells negative (-.040 to +.001), 31 significant; swap_exact LLMs -.008 to -.037.
- C - O is positive for LLMs in CKA (+.016 to +.041 on swap_exact) and about 0 for GloVe. The caption SugarCrepe picked aligns a little better under LLMs than the other four, so C is not exchangeable with O. This does not change P2 - O's sign.

Text-text inside one representation, swap_exact, mutual 10-NN:

| representation | P1~P2 | C~O | O~O | P2~O |
|---|---|---|---|---|
| word counts | .289 | .071 | .075 | .058 |
| GloVe-wt | .655 | .252 | .263 | .238 |
| LLMs (5) | .349-.438 | .231-.285 | .226-.278 | .177-.234 |

- Every representation places P2 nearer to P1 than another describer's caption is. For GloVe P2 is 2.6x as near as O; for LLMs only 1.5-1.7x.
- P2 is farther from the other describers (P2~O) than C is (C~O).
- So the paraphrase keeps P1's content better than a second describer does, yet its alignment with vision falls below that describer's.

## Reading

1. **Vision alignment measures what independent descriptions share** (A1): each describer is an equally good view of the image.
2. **Text-text convergence on identical captions overstates convergence about the world** (A2). Two LLMs reading the same string agree 6x more than one LLM reading two people's captions of the same image. That second number is at the level of LLM-vision alignment.
3. **A meaning-preserving rewrite in another register costs more alignment than a different person's description** (B).
   - Inside the LLMs P2 keeps P1's content better than O does, so the loss is not lost content.
   - Every P2 is in the same Mistral register, yet the LLMs' P2 neighbourhoods match the images worse.
   - This fits LLM caption geometry being organised partly by form and template, which the image does not determine.
   - Word-based rungs pay part of the same price (P2 adds and swaps words), but less.
   - This is exp-033's style-over-content result, now set against a human baseline at the same n.

## Caveats

- **P2 is one paraphraser, Mistral, in one register.** Separating "style" from "Mistral's particular word choices" needs a second paraphrase source.
- **C is the caption SugarCrepe chose**, not a random one, so it is not exchangeable with O1..O4. P2 is compared with both C (via P1) and O.
- **Cells are chosen on the evaluation data**, symmetric in the conditions. A uses its own cells; B uses exp-033's.
- **mkNN values depend on n.** n = 5000 values (A) and n = 524-823 values (B) cannot be compared directly.
- **exp-040 `triangle` measured A2 earlier**, with the max over layer pairs and no intervals: .661 for two LLMs on one caption, .092 for one LLM on two captions. This study adds chosen cells, CKA and the bootstrap.
