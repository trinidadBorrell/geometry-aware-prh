"""exp-045: the interval rule, Holm, and coverage of the interval when LLM families and images both vary."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

spec = importlib.util.spec_from_file_location("exp045", Path(__file__).resolve().parents[1] / "experiments/exp-045-intervals/intervals.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

FAMS = [f for f in "abcde" for _ in range(2)]


def test_families_only_is_a_t_interval_on_family_means():
    x = np.random.default_rng(0).normal(1, 1, 10)
    m = x.reshape(5, 2).mean(1)
    e = M.interval(x, FAMS)
    lo, hi = stats.t.interval(0.95, 4, loc=m.mean(), scale=stats.sem(m))
    assert e["lo"] == pytest.approx(lo) and e["hi"] == pytest.approx(hi)
    assert e["p"] == pytest.approx(stats.ttest_1samp(m, 0).pvalue)


def test_image_error_is_widened_and_added():
    e = M.interval(np.zeros(10), FAMS, se_image=0.1)
    assert e["se"] == pytest.approx(0.15) and e["hi"] == pytest.approx(0.15 * stats.t.ppf(0.975, 4))


def test_holm():
    assert M.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_every_llm_has_one_family():
    names = ["bigscience/bloomz-1b7", "openlm-research/open_llama_3b", "unsloth/Llama-3.2-3B", "NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-7B", "unsloth/gemma-2-9b"]
    assert [M.family(x) for x in names] == ["BLOOMZ", "OpenLLaMA", "Llama-3", "Llama-3", "Qwen2.5", "Gemma-2"]


def test_coverage_with_family_and_image_noise():
    rng, hit, n = np.random.default_rng(0), 0, 400
    for _ in range(1000):
        fam = np.repeat(rng.normal(0, 0.02, 5), 2) + rng.normal(0, 0.01, 10)
        x = 0.05 + fam[:, None] + rng.normal(0, 0.3, n)[None] + rng.normal(0, 0.1, (10, n))
        e = M.interval(x.mean(1), FAMS, M.image_se(x), widen=1.0)
        hit += e["lo"] < 0.05 < e["hi"]
    assert hit / 1000 > 0.94
