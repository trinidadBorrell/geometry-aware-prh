"""exp-054: readouts of padded batches equal those of single captions, for tiny random models of the three architectures."""

import importlib.util
from pathlib import Path

import pytest
import torch
import transformers as T

X = Path(__file__).resolve().parent.parent / "experiments"
s = importlib.util.spec_from_file_location("exp054_extract", X / "exp-054-embedding-models/extract.py")
E = importlib.util.module_from_spec(s)
s.loader.exec_module(E)
KW = dict(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2)


def tiny(repo):
    torch.manual_seed(0)
    if repo == E.GEMMA:
        c = T.Gemma3TextConfig(**KW, num_key_value_heads=1, head_dim=8, use_bidirectional_attention=True, sliding_window=64)
        return T.Gemma3TextModel(c).eval()
    if "granite" in repo:
        return T.ModernBertModel(T.ModernBertConfig(**KW, pad_token_id=0, reference_compile=False, attn_implementation="sdpa")).eval()
    return T.Qwen3Model(T.Qwen3Config(**KW, num_key_value_heads=1, head_dim=8)).eval()


@pytest.mark.parametrize("repo", [E.QWEN[0], E.BASE[0], E.GRANITE[0], E.GEMMA])
@pytest.mark.parametrize("side", ["left", "right"])
@torch.no_grad()
def test_readouts(repo, side):
    if side == "left" and "granite" in repo:
        pytest.skip("Granite pads on the right")
    model, ids = tiny(repo), [[5, 6, 7, 8, 9, 3], [11, 12, 3], [21, 22, 23, 24, 3]]
    pad = lambda x, v: [v] * (6 - len(x)) + x if side == "left" else x + [v] * (6 - len(x))  # noqa: E731
    x, m = torch.tensor([pad(i, 0) for i in ids]), torch.tensor([pad([1] * len(i), 0) for i in ids])
    h = model(input_ids=x, attention_mask=m, output_hidden_states=True)
    got = E.readouts(h.hidden_states, h.last_hidden_state, m, repo)
    for i, t in enumerate(ids):
        h = model(input_ids=torch.tensor([t]), output_hidden_states=True)
        a, last = torch.stack([q[0] for q in h.hidden_states]), h.last_hidden_state[0]  # [L, t, d]
        qwen = "Qwen3" in repo
        want = {"mean": a[:, : len(t) - 1 if qwen else None].mean(1), "own": (last.mean(0) if repo == E.GEMMA else last[-1 if qwen else 0])[None]}
        if repo != E.GEMMA:
            want["token"] = a[:, -1 if qwen else 0]
        assert set(got) == set(want)
        for r, w in want.items():
            assert torch.allclose(got[r][i], w, atol=2e-5), (r, i)


def test_end_token():
    class Tok:
        def convert_tokens_to_ids(self, t):
            return 3

        def __call__(self, texts, **kw):
            return {"input_ids": [[ord(c) for c in t] for t in texts]}

    assert E.tokens(Tok(), E.QWEN[0], ["ab", "", "a\x03"]) == [[97, 98, 3], [3], [97, 3]]


def test_prepared_equals_exp052():
    if not torch.cuda.is_available():
        pytest.skip("cuda")
    s = importlib.util.spec_from_file_location("exp052_extract", X / "exp-052-word-disjoint/extract.py")
    P = importlib.util.module_from_spec(s)
    s.loader.exec_module(P)
    f = torch.randn(300, 3, 20)
    for a, b in zip(P.prepare(f)[0], E.prepared(f), strict=True):
        assert torch.equal(a, b.cpu())


def test_deep_lists_start_with_exp052_lists():
    if not torch.cuda.is_available():
        pytest.skip("cuda")
    m = {"all": ~torch.eye(400, dtype=torch.bool).cuda()}
    x = [torch.randn(400, 8) for _ in range(2)]
    deep = E.deep_lists(x, m, {"all": 250})["all"]
    assert deep.shape == (2, 400, 250) and torch.equal(deep[:, :, :100], E.C.lists_for(x, m)["all"])
