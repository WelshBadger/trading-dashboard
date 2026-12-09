"""
Strategy evaluation: deflated Sharpe, and an honest trial count.

The problem this solves
-----------------------
With only five years of data, as few as **45 strategy configurations** are
enough to produce an in-sample Sharpe of 1.0 whose expected out-of-sample
value is zero (Bailey, Borwein, Lopez de Prado & Zhu). Most parameter
sweeps exceed that before lunch. Worse, because financial series are
serially correlated, the selected configuration tends to have a *negative*
out-of-sample Sharpe rather than merely a zero one.

The False Strategy Theorem puts it starkly: even when every strategy tested
has a true Sharpe of zero, the *maximum* observed Sharpe across N trials is
positive and "significant" by construction. With enough trials there is no
Sharpe large enough to reject the null that the strategy is worthless.

The only defence is to count trials honestly and deflate. Harvey & Liu find
that at 100 trials, a reported annualised Sharpe of 1.0 takes a haircut of
52-75%, landing somewhere around 0.23-0.44. The common "just halve it"
heuristic is wrong in both directions.

Why the trial count lives in a file
-----------------------------------
The number that deflates your Sharpe is the number of configurations you
have *ever* tested, not the number in this script run. A TrialLog that
resets each session silently under-counts and hands back a flattering
figure. So `TrialLog` persists to JSON by default, accumulates across
sessions, and there is deliberately no way to obtain a deflated Sharpe
without recording the trial that produced it.

Every function here is stdlib-only, so this module runs anywhere.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "norm_cdf",
    "norm_ppf",
    "Moments",
    "moments",
    "sharpe_ratio",
    "annualise_sharpe",
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "minimum_track_record_length",
    "Trial",
    "TrialLog",
    "EULER_MASCHERONI",
]

EULER_MASCHERONI = 0.5772156649015329

# Trading periods per year, for annualisation.
PERIODS = {"daily": 252, "weekly": 52, "monthly": 12, "quarterly": 4, "annual": 1}


# ---------------------------------------------------------------------------
# Normal distribution, without scipy
# ---------------------------------------------------------------------------


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# Acklam's rational approximation to the inverse normal CDF.
# Relative error below 1.15e-9 across the whole domain.
_A = (
    -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
    1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
)
_B = (
    -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
    6.680131188771972e01, -1.328068155288572e01,
)
_C = (
    -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
    -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
)
_Dk = (
    7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
    3.754408661907416e00,
)
_P_LOW = 0.02425
_P_HIGH = 1.0 - _P_LOW


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (quantile function)."""
    if not 0.0 < p < 1.0:
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError(f"p must be in (0, 1), got {p!r}")

    if p < _P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5])
        den = ((((_Dk[0] * q + _Dk[1]) * q + _Dk[2]) * q + _Dk[3]) * q + 1.0)
        x = num / den
    elif p <= _P_HIGH:
        q = p - 0.5
        r = q * q
        num = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q
        den = (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0)
        x = num / den
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5])
        den = ((((_Dk[0] * q + _Dk[1]) * q + _Dk[2]) * q + _Dk[3]) * q + 1.0)
        x = -num / den

    # One Halley refinement step, which takes the error to machine precision.
    e = norm_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


# ---------------------------------------------------------------------------
# Sample moments
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Moments:
    n: int
    mean: float
    std: float
    skew: float
    kurtosis: float  # non-excess: 3.0 for a normal distribution


def moments(returns: Sequence[float]) -> Moments:
    n = len(returns)
    if n < 2:
        raise ValueError("need at least 2 observations")

    mean = sum(returns) / n
    m2 = sum((r - mean) ** 2 for r in returns) / n

    # A constant series will not produce m2 == 0 exactly: summing fifty
    # copies of 0.01 does not give 0.5 in binary floating point, so the
    # residuals are tiny rather than zero. Compare against the scale of the
    # data instead, or a flat series yields a nonsensical near-infinite
    # Sharpe rather than an error.
    scale = max((abs(r) for r in returns), default=0.0) or 1.0
    if math.sqrt(m2) <= scale * 1e-12:
        raise ValueError(
            "returns are constant (or numerically indistinguishable from "
            "constant); Sharpe is undefined"
        )

    m3 = sum((r - mean) ** 3 for r in returns) / n
    m4 = sum((r - mean) ** 4 for r in returns) / n

    # Sample standard deviation (ddof=1) for the Sharpe itself; population
    # moments for skew and kurtosis, matching Lopez de Prado's formulation.
    std = math.sqrt(sum((r - mean) ** 2 for r in returns) / (n - 1))
    return Moments(
        n=n,
        mean=mean,
        std=std,
        skew=m3 / (m2 ** 1.5),
        kurtosis=m4 / (m2 ** 2),
    )


def sharpe_ratio(returns: Sequence[float], risk_free: float = 0.0) -> float:
    """Sharpe at the observation frequency (not annualised)."""
    m = moments([r - risk_free for r in returns])
    return m.mean / m.std


def annualise_sharpe(sharpe: float, frequency: str = "daily") -> float:
    """Scale a per-period Sharpe to an annual one."""
    if frequency not in PERIODS:
        raise ValueError(f"frequency must be one of {sorted(PERIODS)}")
    return sharpe * math.sqrt(PERIODS[frequency])


# ---------------------------------------------------------------------------
# Probabilistic and deflated Sharpe
# ---------------------------------------------------------------------------


def probabilistic_sharpe_ratio(
    returns: Sequence[float],
    benchmark_sharpe: float = 0.0,
) -> float:
    """Probability that the true Sharpe exceeds `benchmark_sharpe`.

    Corrects for track-record length, skewness and fat tails. Negative skew
    and excess kurtosis both *reduce* it, which is the right behaviour: a
    strategy that makes steady small gains and occasional large losses has a
    less trustworthy Sharpe than its point estimate suggests.

    `benchmark_sharpe` is at the same frequency as `returns`.
    """
    m = moments(returns)
    sr = m.mean / m.std

    denom_sq = 1.0 - m.skew * sr + ((m.kurtosis - 1.0) / 4.0) * sr * sr
    if denom_sq <= 0:
        # Extreme higher moments; the estimator is not usable here.
        return float("nan")

    z = (sr - benchmark_sharpe) * math.sqrt(m.n - 1) / math.sqrt(denom_sq)
    return norm_cdf(z)


def expected_max_sharpe(
    n_trials: int,
    trial_sharpe_variance: float,
) -> float:
    """Expected maximum Sharpe from `n_trials` strategies whose true Sharpe is zero.

    This is the False Strategy Theorem. Run enough variants and a
    high Sharpe appears by construction; this is how high.

        E[max SR] ~= sigma * [ (1-g) * Z(1 - 1/N) + g * Z(1 - 1/(N*e)) ]

    where g is the Euler-Mascheroni constant and sigma is the standard
    deviation of Sharpe ratios across the trials.
    """
    if n_trials < 2:
        return 0.0  # no selection has taken place, so nothing to deflate
    if trial_sharpe_variance < 0:
        raise ValueError("variance cannot be negative")

    sigma = math.sqrt(trial_sharpe_variance)
    if sigma == 0:
        return 0.0

    n = float(n_trials)
    term = (
        (1.0 - EULER_MASCHERONI) * norm_ppf(1.0 - 1.0 / n)
        + EULER_MASCHERONI * norm_ppf(1.0 - 1.0 / (n * math.e))
    )
    return sigma * term


def deflated_sharpe_ratio(
    returns: Sequence[float],
    n_trials: int,
    trial_sharpe_variance: float,
) -> float:
    """Probability the strategy's true Sharpe beats what selection alone would give.

    This is the probabilistic Sharpe measured against the expected maximum
    from `n_trials`, rather than against zero. Read it as a probability:
    below 0.95 means you cannot distinguish this strategy from the best of
    N coin flips.
    """
    threshold = expected_max_sharpe(n_trials, trial_sharpe_variance)
    return probabilistic_sharpe_ratio(returns, benchmark_sharpe=threshold)


def minimum_track_record_length(
    returns: Sequence[float],
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """How many observations you would need to be `confidence` sure of the Sharpe.

    If this exceeds the length of your actual track record, the Sharpe you
    are looking at is not yet evidence of anything.
    """
    m = moments(returns)
    sr = m.mean / m.std
    if sr <= benchmark_sharpe:
        return float("inf")

    z = norm_ppf(confidence)
    denom_sq = 1.0 - m.skew * sr + ((m.kurtosis - 1.0) / 4.0) * sr * sr
    return 1.0 + denom_sq * (z / (sr - benchmark_sharpe)) ** 2


# ---------------------------------------------------------------------------
# The trial log
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Trial:
    """One strategy configuration that was evaluated."""

    name: str
    sharpe: float              # per-period
    n_observations: int
    config: dict[str, Any] = field(default_factory=dict)
    recorded_at: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.recorded_at:
            self.recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")


class TrialLog:
    """A persistent, append-only record of every configuration evaluated.

    Use it like this::

        log = TrialLog(Path("trials.json"))
        result = log.evaluate("momentum_12_1", returns, {"lookback": 12})
        print(result["deflated_sharpe"])

    Every call to `evaluate` increments the trial count, including the ones
    you discard in five seconds. That is the point: the count is what
    deflates the Sharpe, and a count you can quietly decline to increment
    is not a count.

    There is no method that returns a deflated Sharpe without recording a
    trial first. If you find yourself wanting one, you are about to lie to
    yourself.
    """

    def __init__(self, path: Path | str | None = None, frequency: str = "daily") -> None:
        if frequency not in PERIODS:
            raise ValueError(f"frequency must be one of {sorted(PERIODS)}")
        self.frequency = frequency
        self.path = Path(path) if path is not None else None
        self.trials: list[Trial] = []
        if self.path is not None and self.path.exists():
            self._load()

    # -- persistence ---------------------------------------------------

    def _load(self) -> None:
        assert self.path is not None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.frequency = data.get("frequency", self.frequency)
        self.trials = [Trial(**t) for t in data.get("trials", [])]

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "frequency": self.frequency,
            "trials": [asdict(t) for t in self.trials],
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # -- recording -----------------------------------------------------

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    def sharpe_variance(self) -> float:
        """Variance of Sharpe ratios across all recorded trials."""
        if self.n_trials < 2:
            return 0.0
        sharpes = [t.sharpe for t in self.trials]
        mean = sum(sharpes) / len(sharpes)
        return sum((s - mean) ** 2 for s in sharpes) / (len(sharpes) - 1)

    def evaluate(
        self,
        name: str,
        returns: Sequence[float],
        config: dict[str, Any] | None = None,
        notes: str = "",
        save: bool = True,
    ) -> dict[str, Any]:
        """Record a trial and report it, deflated against the running count."""
        m = moments(returns)
        sr = m.mean / m.std

        self.trials.append(
            Trial(
                name=name,
                sharpe=sr,
                n_observations=m.n,
                config=dict(config or {}),
                notes=notes,
            )
        )
        if save:
            self.save()

        variance = self.sharpe_variance()
        threshold = expected_max_sharpe(self.n_trials, variance)
        dsr = deflated_sharpe_ratio(returns, self.n_trials, variance)

        return {
            "name": name,
            "n_trials": self.n_trials,
            "sharpe": sr,
            "sharpe_annualised": annualise_sharpe(sr, self.frequency),
            "selection_threshold": threshold,
            "selection_threshold_annualised": annualise_sharpe(
                threshold, self.frequency
            ),
            "deflated_sharpe": dsr,
            "probabilistic_sharpe": probabilistic_sharpe_ratio(returns),
            "min_track_record": minimum_track_record_length(returns),
            "n_observations": m.n,
            "skew": m.skew,
            "kurtosis": m.kurtosis,
            "verdict": self._verdict(dsr),
        }

    @staticmethod
    def _verdict(dsr: float) -> str:
        if math.isnan(dsr):
            return "undefined -- extreme higher moments, check the return series"
        if dsr >= 0.95:
            return "survives deflation at 95%"
        if dsr >= 0.90:
            return "marginal -- survives at 90% but not 95%"
        if dsr >= 0.50:
            return "not distinguishable from the best of N random strategies"
        return "worse than selection alone would produce"

    # -- reporting -----------------------------------------------------

    def best(self) -> Trial | None:
        return max(self.trials, key=lambda t: t.sharpe, default=None)

    def summary(self) -> str:
        if not self.trials:
            return "No trials recorded."

        variance = self.sharpe_variance()
        threshold = expected_max_sharpe(self.n_trials, variance)
        best = self.best()
        assert best is not None

        lines = [
            f"Trials recorded:            {self.n_trials}",
            f"Best Sharpe (annualised):   "
            f"{annualise_sharpe(best.sharpe, self.frequency):.3f}  ({best.name})",
            f"Selection threshold:        "
            f"{annualise_sharpe(threshold, self.frequency):.3f}",
        ]
        if best.sharpe <= threshold:
            lines.append(
                "  -> The best result does not exceed what testing this many "
                "variants would produce from noise alone."
            )
        else:
            lines.append(
                f"  -> Best exceeds the threshold by "
                f"{annualise_sharpe(best.sharpe - threshold, self.frequency):.3f}."
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Benchmark comparison
# ---------------------------------------------------------------------------


def excess_over_benchmark(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
) -> dict[str, float]:
    """Compare a strategy to buy-and-hold over the same period.

    The brief requires this comparison to be permanently visible rather than
    a footnote. It is startlingly easy to feel successful while trailing a
    tracker fund, and making the comparison unavoidable is the only defence.
    """
    if len(strategy_returns) != len(benchmark_returns):
        raise ValueError("series must be the same length")

    diff = [s - b for s, b in zip(strategy_returns, benchmark_returns)]
    ms, mb, md = moments(strategy_returns), moments(benchmark_returns), moments(diff)

    def cumulative(rs: Iterable[float]) -> float:
        total = 1.0
        for r in rs:
            total *= 1.0 + r
        return total - 1.0

    return {
        "strategy_sharpe": ms.mean / ms.std,
        "benchmark_sharpe": mb.mean / mb.std,
        "strategy_cumulative": cumulative(strategy_returns),
        "benchmark_cumulative": cumulative(benchmark_returns),
        "information_ratio": md.mean / md.std,
        "beats_benchmark": cumulative(strategy_returns) > cumulative(benchmark_returns),
    }
