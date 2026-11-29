import numpy as np

from geoprh.deconfound import deconfounded, residualise


def test_residual_of_a_linear_function_is_small():
    rng = np.random.default_rng(0)
    b = rng.standard_normal((400, 20))
    y = b @ rng.standard_normal((20, 30))
    res = residualise(y, b)
    assert (res**2).sum() / ((y - y.mean(0)) ** 2).sum() < 1e-3


def test_residual_of_an_independent_signal_is_kept():
    rng = np.random.default_rng(1)
    b = rng.standard_normal((400, 20))
    y = rng.standard_normal((400, 30))
    res = residualise(y, b)
    assert (res**2).sum() / ((y - y.mean(0)) ** 2).sum() > 0.85


def test_part_beyond_the_baseline_is_detected_and_lexical_part_is_not():
    rng = np.random.default_rng(2)
    n = 600
    lex = rng.standard_normal((n, 10))  # shared through the baseline
    extra = rng.standard_normal((n, 10))  # shared beyond the baseline
    x = np.hstack([lex, extra])
    # Real representations always carry private variance; without it the residual is pure ridge
    # shrinkage inside the baseline's span (see the residual_share guard in deconfounded).
    noise = rng.standard_normal((n, 40)) * np.sqrt(10)
    y_lex = lex @ rng.standard_normal((10, 40)) + noise
    y_both = np.hstack([lex, extra]) @ rng.standard_normal((20, 40)) + noise
    a = deconfounded(x, y_lex, lex, permutations=10)
    c = deconfounded(x, y_both, lex, permutations=10)
    assert abs(a["cka"] - a["cka_null"]) < 4 * a["cka_null_sd"] + 0.02
    assert c["mknn"] - c["mknn_null"] > 0.1
