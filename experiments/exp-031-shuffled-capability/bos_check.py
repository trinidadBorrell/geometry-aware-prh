"""How BOS / first-token handling affects pooled LLM features, bpb and alignment (WIT-1024).

Conditions per model (same forward pass where possible):
  prh      default tokenizer; mean over all non-pad tokens (BOS included if the tokenizer adds one)
  content  same forward pass; mean over caption tokens only (BOS / prefix excluded)
  prefix   doc-start token prepended (BOS, or EOS if the tokenizer has no BOS); mean over caption
           tokens only  [only for tokenizers that add no BOS]
Run (local GPU, 2026-11-28):
    uv run python experiments/exp-031-shuffled-capability/bos_check.py <texts.json> <model> \
        results/activations vit_small_patch14_dinov2.lvd142m,vit_base_patch16_clip_224.laion2b
Readouts: first-token norm vs other tokens per layer; length homophily of 10-NN; calibrated
mutual 10-NN and CKA (best layer pair) against cached ViTs; bpb per-caption mean vs corpus-level.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from geoprh import activation_cache as ac
from geoprh import prh_calibration as pc

texts = json.loads(Path(sys.argv[1]).read_text())
model_id = sys.argv[2]
root = Path(sys.argv[3])
vits = sys.argv[4].split(",")
dev = "cuda"

tok = AutoTokenizer.from_pretrained(model_id)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(dev).eval()
ids = tok(texts)["input_ids"]
adds_bos = tok.bos_token_id is not None and all(x[0] == tok.bos_token_id for x in ids)
n_tok = np.array([len(x) - int(adds_bos) for x in ids])  # caption tokens


def run(seqs, skip_first: bool):
    """Pooled features [n, L, d] (all non-pad, and caption-only), per-caption bits, first/other norms."""
    enc = tok.pad({"input_ids": seqs}, padding="longest", return_tensors="pt")
    allp, contp, bits, fn, on = [], [], [], [], []
    for i in range(0, len(seqs), 4):
        b = {k: v[i : i + 4].to(dev) for k, v in enc.items()}
        with torch.no_grad():
            out = lm(**b, output_hidden_states=True)
        m = b["attention_mask"].float()
        first = m.argmax(1)  # first non-pad position (left padding)
        cm = m.clone()
        if skip_first:
            cm[torch.arange(len(cm)), first] = 0
        hs = torch.stack(out.hidden_states, 1).float()  # [b, L, t, d]
        allp.append(((hs * m[:, None, :, None]).sum(2) / m.sum(1)[:, None, None]).cpu())
        contp.append(((hs * cm[:, None, :, None]).sum(2) / cm.sum(1)[:, None, None]).cpu())
        norms = hs.norm(dim=-1)  # [b, L, t]
        fn.append(norms[torch.arange(len(m)), :, first].cpu())
        on.append(((norms * cm[:, None, :]).sum(2) / cm.sum(1)[:, None]).cpu())
        lp = torch.log_softmax(out.logits.float()[:, :-1], -1)
        nll = -lp.gather(-1, b["input_ids"][:, 1:, None])[..., 0] * m[:, :-1]
        bits.append((nll.sum(1) / math.log(2)).cpu())
    return torch.cat(allp), torch.cat(contp), torch.cat(bits), torch.cat(fn), torch.cat(on)


nbytes = torch.tensor([len(t.encode()) for t in texts], dtype=torch.float64)
res = {"model": model_id, "adds_bos": adds_bos}
feats = {}
a, c, bits, fn, on = run(ids, skip_first=adds_bos)
feats["prh"] = a
feats["content"] = c if adds_bos else a  # no BOS: caption tokens are all tokens
res["bpb_default_mean_of_captions"] = float((bits / nbytes).mean())
res["bpb_default_corpus"] = float(bits.sum() / nbytes.sum())
res["first_over_other_norm_by_layer"] = (fn.median(0).values / on.median(0).values).tolist()
if not adds_bos:
    pid = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    _, c2, bits2, fn2, on2 = run([[pid, *x] for x in ids], skip_first=True)
    feats["prefix"] = c2
    res["bpb_prefix_mean_of_captions"] = float((bits2 / nbytes).mean())
    res["bpb_prefix_corpus"] = float(bits2.sum() / nbytes.sum())
    res["prefix_first_over_other_norm_by_layer"] = (
        fn2.median(0).values / on2.median(0).values
    ).tolist()
lm = None
torch.cuda.empty_cache()


def homophily(f: torch.Tensor, k: int = 10) -> float:
    """Share of a caption's 10 nearest neighbours (cosine) whose token count is within 1."""
    x = torch.nn.functional.normalize(f.to(dev), dim=-1)
    s = x @ x.T
    s.fill_diagonal_(-2)
    nn = s.topk(k, dim=1).indices.cpu().numpy()
    return float((np.abs(n_tok[nn] - n_tok[:, None]) <= 1).mean())


rng = np.random.default_rng(0)
base = float(
    (np.abs(n_tok[rng.integers(0, len(n_tok), (len(n_tok), 10))] - n_tok[:, None]) <= 1).mean()
)
res["homophily_random"] = base
specs = pc.parse_specs("mutual_knn,cka_lin", "10")
vis = {
    v: pc._caches(
        pc._layers(v, ac.Variant(pool="cls", caption_idx=None, modality="vision"), root, 0.95, dev),
        specs,
    )
    for v in vits
}
for name, f in feats.items():
    L = f.shape[1]
    res[f"homophily_{name}_by_layer"] = [homophily(f[:, j]) for j in range(L)]
    lang = pc._caches(pc.prepare_features(f, q=0.95, exact=False, device=dev), specs)
    for v in vits:
        for s in specs:
            r = pc._calibrate(s, vis[v], lang, permutations=200, alpha=0.05, seed=0)
            res[f"{name}/{v}/{s.key}"] = {
                "excess": r["raw_score"] - r["mu0"],
                "best": r["best_indices"],
            }
    cos = torch.nn.functional.cosine_similarity(feats["prh"], f, dim=-1).median(0).values
    res[f"cos_prh_vs_{name}_by_layer"] = cos.tolist()
print(json.dumps(res))
