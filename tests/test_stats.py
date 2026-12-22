import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from asr_analytics import stats


def test_bootstrap_interval_covers_the_true_rate():
    rng, hits = np.random.default_rng(0), 0
    for i in range(200):
        words = rng.integers(10, 30, 80)
        errors = rng.binomial(words, 0.15)
        ci = stats.bootstrap_rate(errors, words, samples=400, seed=i)
        hits += ci.low <= 0.15 <= ci.high
    assert 0.89 <= hits / 200 <= 0.99


def test_bootstrap_is_reproducible_and_handles_small_input():
    assert stats.bootstrap_rate([1, 2, 0], [10, 10, 10]) == stats.bootstrap_rate([1, 2, 0], [10, 10, 10])
    assert np.isnan(stats.bootstrap_rate([1], [10]).low) and stats.bootstrap_rate([], []).n == 0


def test_median_interval_ignores_one_extreme_value():
    v = [0.1] * 10 + [0.2] * 10 + [0.3] * 10
    assert stats.bootstrap_median(v[:-1] + [50.0]).high <= 0.3 and stats.bootstrap_median(v).estimate == 0.2


def test_wilson_matches_published_value():
    low, high = stats.wilson(8, 10)
    assert (low, high) == (pytest.approx(0.4902, abs=1e-3), pytest.approx(0.9433, abs=1e-3))


def test_holm_by_hand():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_effect_sizes():
    assert stats.cliffs_delta([4, 5, 6], [1, 2, 3]) == 1
    assert stats.cliffs_delta([1, 2, 3], [1, 2, 3]) == 0
    assert stats.rank_biserial([1, 2, 3]) == 1 and stats.rank_biserial([0, 0]) == 0
    assert stats.rank_biserial([1, -2]) == pytest.approx(-1 / 3)
    assert [stats.delta_label(d) for d in (0.1, -0.2, 0.4, -0.6)] == ["negligible", "small", "medium", "large"]


def _frame(models, n=60, seed=1):
    rng, words = np.random.default_rng(seed), np.random.default_rng(seed).integers(15, 30, n)
    rows = [{"recording_id": i, "model": m, "errors": e, "ref_words": w} for m, rate in models.items()
            for i, (e, w) in enumerate(zip(rng.binomial(words, rate), words))]
    df = pd.DataFrame(rows)
    return df.assign(wer=df["errors"] / df["ref_words"], char_edits=df["errors"], ref_chars=df["ref_words"] * 5)


def test_model_comparison_finds_a_real_difference_only():
    table, omnibus = stats.compare_models(_frame({"a": 0.30, "b": 0.10, "c": 0.10}))
    ab = table[(table.model_a == "a") & (table.model_b == "b")].iloc[0]
    bc = table[(table.model_a == "b") & (table.model_b == "c")].iloc[0]
    assert ab.ci_low > 0 and ab.p_holm < 0.001 and ab.rank_biserial > 0.5
    assert bc.ci_low < 0 < bc.ci_high
    assert omnibus["p_value"] < 0.001 and omnibus["n"] == 60


def test_model_comparison_uses_shared_recordings_only():
    df = _frame({"a": 0.2, "b": 0.2})
    table, omnibus = stats.compare_models(df[~((df.model == "b") & (df.recording_id < 20))])
    assert table["n"].iloc[0] == 40 and omnibus is None


def test_group_comparison_matches_scipy_and_skips_tiny_groups():
    df = pd.concat([_frame({"m": 0.1}).assign(g="x"), _frame({"m": 0.3}, seed=2).assign(g="y"), _frame({"m": 0.3}, n=4).assign(g="tiny")])
    table, test = stats.compare_groups(df, "g")
    expected = sps.mannwhitneyu(df[df.g == "x"]["wer"], df[df.g == "y"]["wer"]).pvalue
    assert test["p_value"] == pytest.approx(expected) and test["effect"] < 0
    assert not table.set_index("g").loc["tiny", "tested"]


def test_correlation_matches_scipy_and_drops_constant_features():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": rng.normal(size=100), "flat": 1.0})
    df["wer"] = df["x"] + rng.normal(size=100)
    out = stats.correlations(df, ["x", "flat"])
    assert list(out["feature"]) == ["x"] and out["rho"][0] == pytest.approx(sps.spearmanr(df["x"], df["wer"]).statistic)
    assert out["ci_low"][0] < out["rho"][0] < out["ci_high"][0]


def test_regression_recovers_a_known_rate_ratio():
    rng = np.random.default_rng(5)
    x, words = rng.normal(size=2000), rng.integers(15, 30, 2000)
    df = pd.DataFrame({"x": x, "g": np.where(rng.random(2000) < 0.5, "a", "b"), "ref_words": words})
    df["errors"] = rng.poisson(words * 0.1 * np.exp(0.3 * x) * np.where(df["g"] == "b", 1.5, 1))
    out = stats.error_rate_regression(df, ["x"], ["g"]).set_index("term")["rate_ratio"]
    assert out["x"] == pytest.approx(np.exp(0.3 * x.std()), rel=0.06) and out["g: b"] == pytest.approx(1.5, rel=0.08)


def test_concentration():
    assert stats.concentration([1] * 10)["gini"] == pytest.approx(0)
    one = stats.concentration([0] * 9 + [5])
    assert one["top10_share"] == 1 and one["gini"] == pytest.approx(0.9)


def test_regression_flags_factors_that_move_together():
    rng = np.random.default_rng(6)
    x = rng.normal(size=300)
    df = pd.DataFrame({"x": x, "y": x + 0.05 * rng.normal(size=300), "z": rng.normal(size=300), "ref_words": 20, "errors": rng.poisson(3, 300)})
    vif = stats.error_rate_regression(df, ["x", "y", "z"], []).set_index("term")["vif"]
    assert vif["x"] > 100 and vif["z"] < 1.2
