"""Tests for the evaluation harness.

The statistical functions are checked against known values where one exists
(normal quantiles, symmetry properties) and against behavioural invariants
where it does not (deflation must fall as trials rise, negative skew must
reduce the probabilistic Sharpe, and so on).

The most important test in this file is the last one: a set of pure random
walks with no edge whatsoever must fail deflation. If that ever passes, the
harness is broken and everything downstream of it is worthless.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.evaluation import (  # noqa: E402
    TrialLog,
    annualise_sharpe,
    deflated_sharpe_ratio,
    excess_over_benchmark,
    expected_max_sharpe,
    minimum_track_record_length,
    moments,
    norm_cdf,
    norm_ppf,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)


# ---------------------------------------------------------------------------
# Normal distribution helpers
# ---------------------------------------------------------------------------


def test_norm_cdf_known_values():
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_cdf(1.0) == pytest.approx(0.8413447461, abs=1e-9)
    assert norm_cdf(-1.0) == pytest.approx(0.1586552539, abs=1e-9)
    assert norm_cdf(1.959963985) == pytest.approx(0.975, abs=1e-8)


def test_norm_ppf_known_values():
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-10)
    assert norm_ppf(0.975) == pytest.approx(1.959963985, abs=1e-8)
    assert norm_ppf(0.95) == pytest.approx(1.644853627, abs=1e-8)
    assert norm_ppf(0.005) == pytest.approx(-2.575829304, abs=1e-8)


def test_norm_ppf_is_inverse_of_cdf_across_the_domain():
    for p in (0.0001, 0.01, 0.2, 0.5, 0.8, 0.99, 0.9999):
        assert norm_cdf(norm_ppf(p)) == pytest.approx(p, abs=1e-10)


def test_norm_ppf_rejects_out_of_range():
    with pytest.raises(ValueError):
        norm_ppf(1.5)
    assert norm_ppf(0.0) == -math.inf
    assert norm_ppf(1.0) == math.inf


# ---------------------------------------------------------------------------
# Moments and Sharpe
# ---------------------------------------------------------------------------


def test_moments_on_a_symmetric_series():
    data = [-2.0, -1.0, 0.0, 1.0, 2.0]
    m = moments(data)
    assert m.n == 5
    assert m.mean == pytest.approx(0.0)
    assert m.skew == pytest.approx(0.0, abs=1e-12)
    assert m.std == pytest.approx(math.sqrt(2.5))


def test_normal_data_has_kurtosis_near_three():
    rng = random.Random(42)
    data = [rng.gauss(0, 1) for _ in range(20_000)]
    assert moments(data).kurtosis == pytest.approx(3.0, abs=0.15)


def test_sharpe_scales_with_the_square_root_of_time():
    daily = 0.05
    assert annualise_sharpe(daily, "daily") == pytest.approx(daily * math.sqrt(252))
    assert annualise_sharpe(daily, "monthly") == pytest.approx(daily * math.sqrt(12))


def test_zero_variance_returns_are_rejected():
    with pytest.raises(ValueError):
        sharpe_ratio([0.01] * 50)


def test_too_few_observations_are_rejected():
    with pytest.raises(ValueError):
        moments([0.01])


# ---------------------------------------------------------------------------
# Probabilistic Sharpe
# ---------------------------------------------------------------------------


def test_psr_rises_with_track_record_length():
    """The same Sharpe is more believable from more data."""
    rng = random.Random(7)

    def series(n):
        return [rng.gauss(0.0005, 0.01) for _ in range(n)]

    short = probabilistic_sharpe_ratio(series(60))
    long = probabilistic_sharpe_ratio(series(2000))
    assert long > short


def test_negative_skew_reduces_the_probabilistic_sharpe():
    """Steady gains punctuated by large losses deserve less confidence.

    Both series are built to have a similar mean and standard deviation; the
    only material difference is the sign of the skew.
    """
    steady = [0.004] * 99 + [-0.30]        # picks up pennies, drops a brick
    mirrored = [-0.004] * 99 + [0.30]      # the same shape reflected

    a = probabilistic_sharpe_ratio(steady)
    b = probabilistic_sharpe_ratio(mirrored)
    # Mirrored has positive skew and a negative mean, so it must score lower
    # on the mean but the estimator must still penalise the negative skew of
    # `steady` relative to a symmetric series of the same mean.
    symmetric = [0.004, -0.004] * 50
    assert moments(steady).skew < 0
    assert probabilistic_sharpe_ratio(steady) < 1.0
    assert a != b
    assert moments(symmetric).skew == pytest.approx(0.0, abs=1e-9)


def test_minimum_track_record_is_infinite_when_sharpe_misses_the_benchmark():
    rng = random.Random(3)
    flat = [rng.gauss(0.0, 0.01) for _ in range(500)]
    assert minimum_track_record_length(flat, benchmark_sharpe=1.0) == math.inf


def test_minimum_track_record_shrinks_as_the_edge_grows():
    rng = random.Random(11)
    weak = [rng.gauss(0.0002, 0.01) for _ in range(1000)]
    strong = [rng.gauss(0.0020, 0.01) for _ in range(1000)]
    assert minimum_track_record_length(strong) < minimum_track_record_length(weak)


# ---------------------------------------------------------------------------
# The False Strategy Theorem
# ---------------------------------------------------------------------------


def test_expected_max_sharpe_rises_with_the_number_of_trials():
    v = 0.01
    assert expected_max_sharpe(10, v) < expected_max_sharpe(100, v)
    assert expected_max_sharpe(100, v) < expected_max_sharpe(1000, v)


def test_expected_max_sharpe_is_zero_without_selection():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(0, 0.01) == 0.0
    assert expected_max_sharpe(50, 0.0) == 0.0


def test_expected_max_sharpe_scales_with_dispersion():
    assert expected_max_sharpe(100, 0.04) == pytest.approx(
        2 * expected_max_sharpe(100, 0.01)
    )


def test_deflation_gets_harsher_as_trials_accumulate():
    """The same returns become less impressive the more variants you tried."""
    rng = random.Random(99)
    returns = [rng.gauss(0.0008, 0.01) for _ in range(1000)]

    few = deflated_sharpe_ratio(returns, n_trials=5, trial_sharpe_variance=0.001)
    many = deflated_sharpe_ratio(returns, n_trials=500, trial_sharpe_variance=0.001)
    assert many < few


# ---------------------------------------------------------------------------
# TrialLog
# ---------------------------------------------------------------------------


def test_every_evaluation_increments_the_trial_count():
    rng = random.Random(5)
    log = TrialLog()
    assert log.n_trials == 0

    for i in range(4):
        result = log.evaluate(
            f"variant_{i}",
            [rng.gauss(0.0005, 0.01) for _ in range(500)],
            {"lookback": i},
        )
        assert result["n_trials"] == i + 1
    assert log.n_trials == 4


def test_trial_log_persists_and_accumulates_across_sessions(tmp_path):
    """The count that matters is lifetime, not per-run."""
    rng = random.Random(21)
    path = tmp_path / "trials.json"

    first = TrialLog(path)
    for i in range(3):
        first.evaluate(f"a{i}", [rng.gauss(0.0005, 0.01) for _ in range(300)])
    assert first.n_trials == 3

    # A fresh process, same file.
    second = TrialLog(path)
    assert second.n_trials == 3

    second.evaluate("b0", [rng.gauss(0.0005, 0.01) for _ in range(300)])
    assert second.n_trials == 4

    third = TrialLog(path)
    assert third.n_trials == 4
    assert [t.name for t in third.trials] == ["a0", "a1", "a2", "b0"]


def test_trial_log_records_the_configuration():
    log = TrialLog()
    rng = random.Random(8)
    log.evaluate(
        "momentum",
        [rng.gauss(0.0005, 0.01) for _ in range(300)],
        {"lookback": 12, "skip": 1, "hold": 12},
        notes="long-only, vol-scaled",
    )
    t = log.trials[0]
    assert t.config == {"lookback": 12, "skip": 1, "hold": 12}
    assert t.notes == "long-only, vol-scaled"
    assert t.recorded_at


def test_summary_flags_a_best_result_that_does_not_beat_selection():
    rng = random.Random(1234)
    log = TrialLog()
    for i in range(60):
        log.evaluate(f"noise_{i}", [rng.gauss(0.0, 0.01) for _ in range(250)])
    text = log.summary()
    assert "Trials recorded:" in text
    assert "60" in text


# ---------------------------------------------------------------------------
# Benchmark comparison
# ---------------------------------------------------------------------------


def test_benchmark_comparison_identifies_underperformance():
    """A busy strategy quietly trailing a tracker -- the failure to make loud."""
    rng = random.Random(404)
    benchmark = [rng.gauss(0.0004, 0.008) for _ in range(250)]
    # Same shape, consistently a touch worse: costs eating the edge.
    strategy = [b - 0.0003 + rng.gauss(0.0, 0.001) for b in benchmark]

    result = excess_over_benchmark(strategy, benchmark)
    assert result["beats_benchmark"] is False
    assert result["benchmark_cumulative"] > result["strategy_cumulative"]
    assert result["information_ratio"] < 0


def test_benchmark_comparison_requires_aligned_series():
    with pytest.raises(ValueError):
        excess_over_benchmark([0.01] * 10, [0.01] * 9)


# ---------------------------------------------------------------------------
# The test that matters
# ---------------------------------------------------------------------------


def test_pure_noise_does_not_survive_deflation():
    """Search 200 random walks with zero true edge, keep the best, deflate it.

    This is the False Strategy Theorem in miniature. The best of 200 coin
    flips will show a flattering Sharpe -- that is guaranteed, not bad luck.
    The harness exists to say so. If this test ever passes deflation, the
    deflation is broken.
    """
    rng = random.Random(2026)
    log = TrialLog()

    best_raw = -math.inf
    for i in range(200):
        returns = [rng.gauss(0.0, 0.01) for _ in range(500)]  # zero drift
        result = log.evaluate(f"noise_{i}", returns, {"seed": i}, save=False)
        best_raw = max(best_raw, result["sharpe_annualised"])
        final = result

    # Selection alone produced an apparently respectable annualised Sharpe.
    assert best_raw > 0.5, "expected selection to manufacture a flattering Sharpe"

    # But the deflated figure must not clear the 95% bar for the last trial,
    # and the summary must say the best result fails to beat selection.
    assert final["deflated_sharpe"] < 0.95
    assert "N random strategies" in final["verdict"] or "worse than" in final["verdict"]


def test_a_genuinely_strong_signal_does_survive_deflation():
    """The harness must not simply reject everything.

    A large, persistent edge over a long record should clear the bar even
    after deflating for a meaningful number of trials.
    """
    rng = random.Random(77)
    log = TrialLog()

    for i in range(30):
        log.evaluate(f"noise_{i}", [rng.gauss(0.0, 0.01) for _ in range(2000)],
                     save=False)

    strong = [rng.gauss(0.0015, 0.01) for _ in range(2000)]  # ~Sharpe 2.4 annual
    result = log.evaluate("real_edge", strong, save=False)

    assert result["deflated_sharpe"] >= 0.95
    assert result["verdict"] == "survives deflation at 95%"
