"""
The signal layer: what, if anything, is worth trading right now.

Design principle
----------------
**The default answer is "nothing".** A recommendation engine that always
finds something to suggest is a slot machine with a chart on it. This one
has to clear an explicit cost hurdle before it will name a trade, and on
most days for most pairs it will not.

What it does and does not claim
-------------------------------
It does NOT predict returns. Nobody can, and a number presented as an
expected move would be invented. What it reports instead are facts drawn
from the recorded history:

  * the direction of recent momentum, which is the only crypto signal with
    real academic support (2-4 week cross-sectional momentum);
  * what a round trip in that pair costs right now;
  * **how often, historically, this pair has actually moved more than that
    cost over the holding period** -- a measured hit rate, not a forecast.

That last number is the honest one. It says how often the move was big
enough to be worth paying for. It says nothing about whether the move went
the way you wanted, which is the part nobody can promise.

Known limits, stated plainly
----------------------------
* The published crypto momentum result is a **long-short** figure, and the
  research puts most of its return in the short leg. Revolut X is spot-only
  and long-only, so you can capture at best a fraction of it.
* Published edges decay roughly 58% once everyone else finds them. The 2x
  hurdle in `CostModel.clears_hurdle` exists to absorb some of that.
* A momentum reading computed from a few days of data is noise. The engine
  refuses to produce one until it has enough history, and says how much
  more it needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum

from engine.costs import CostModel, InstrumentClass
from engine.history import PriceHistory
from engine.instruments import Instrument

__all__ = [
    "Direction",
    "Action",
    "Signal",
    "Verdict",
    "SignalEngine",
    "MIN_DAYS_FOR_MOMENTUM",
]

D = Decimal

#: Momentum over fewer days than this is noise. The supported crypto result
#: forms over 2-4 weeks; 14 days is the shortest defensible window.
MIN_DAYS_FOR_MOMENTUM = 14

#: The window the engine actually measures over, once it has the data.
MOMENTUM_DAYS = 21


class Direction(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    FLAT = "FLAT"


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    NO_TRADE = "NO TRADE"
    NEED_DATA = "COLLECTING DATA"


@dataclass(frozen=True, slots=True)
class Signal:
    rule: str
    direction: Direction
    magnitude_bps: Decimal      # how far it actually moved, in basis points
    detail: str


@dataclass(slots=True)
class Verdict:
    """What the engine thinks about one pair, and why."""

    pair: str
    action: Action
    reason: str
    cost_bps: Decimal = D("0")
    hurdle_bps: Decimal = D("0")
    instrument_class: str = "crypto"
    signals: list[Signal] = field(default_factory=list)
    hit_rate: float | None = None       # how often moves cleared the hurdle
    samples: int = 0
    days_of_history: float = 0.0
    days_needed: float = 0.0

    @property
    def actionable(self) -> bool:
        return self.action in (Action.BUY, Action.SELL)

    def to_dict(self) -> dict:
        return {
            "pair": self.pair,
            "action": self.action.value,
            "reason": self.reason,
            "cost_bps": float(self.cost_bps),
            "hurdle_bps": float(self.hurdle_bps),
            "instrument_class": self.instrument_class,
            "hit_rate": self.hit_rate,
            "samples": self.samples,
            "days_of_history": round(self.days_of_history, 2),
            "days_needed": round(self.days_needed, 2),
            "signals": [
                {
                    "rule": s.rule,
                    "direction": s.direction.value,
                    "magnitude_bps": float(s.magnitude_bps),
                    "detail": s.detail,
                }
                for s in self.signals
            ],
        }


class SignalEngine:
    """Turns recorded history plus live quotes into verdicts."""

    def __init__(
        self,
        history: PriceHistory,
        cost_model: CostModel | None = None,
        momentum_days: int = MOMENTUM_DAYS,
        min_days: int = MIN_DAYS_FOR_MOMENTUM,
    ) -> None:
        self.history = history
        self.costs = cost_model or CostModel.revolut_x()
        self.momentum_days = momentum_days
        self.min_days = min_days

    # -- costs ---------------------------------------------------------

    def _round_trip_bps(
        self,
        bid: Decimal,
        ask: Decimal,
        instrument_class: InstrumentClass = InstrumentClass.CRYPTO,
        trade_value: Decimal = D("500"),
    ) -> Decimal:
        """What it costs to get in and out, for THIS kind of instrument.

        Asset class dominates here. The same move is worth trading in a US
        share and not in an LSE main-market share, because stamp duty takes
        50 basis points off the second one before commission or spread.
        """
        mid = (bid + ask) / 2
        if mid <= 0:
            return D("9999")

        # The cost model wants the half-spread, since it charges one side
        # twice for a round trip.
        half_spread = (ask - bid) / mid * D("10000") / 2
        # We know the price, so we can give an exact share count rather than
        # letting the cost model guess. This matters for US equities, where
        # commission is charged per share against a floor and a cap.
        shares = trade_value / mid if mid > 0 else None
        breakdown = self.costs.round_trip(
            trade_value, instrument_class, shares=shares, spread_bps=half_spread
        )
        slippage = D("4")  # 2 bp each way, matching PaperBroker
        return breakdown.bps + slippage

    # -- the measured hit rate ----------------------------------------

    def _hit_rate(self, pair: str, hurdle_bps: Decimal) -> tuple[float | None, int]:
        """How often a `momentum_days` move exceeded `hurdle_bps`, either way.

        This is a fact about the past, computed from recorded observations.
        It is not a probability that the next move will clear -- and it says
        nothing at all about direction.
        """
        series = self.history.series(pair)
        if len(series) < 3:
            return None, 0

        window = timedelta(days=self.momentum_days)
        by_time = {c.ts: c for c in series}
        stamps = sorted(by_time)

        cleared = 0
        counted = 0
        for i, later in enumerate(stamps):
            target = later - window
            # Find the most recent observation at or before the window start.
            earlier = None
            for candidate in reversed(stamps[:i]):
                if candidate <= target:
                    earlier = candidate
                    break
            if earlier is None:
                continue
            a, b = by_time[earlier].mid, by_time[later].mid
            if a <= 0:
                continue
            move = abs((b - a) / a) * D("10000")
            counted += 1
            if move >= hurdle_bps:
                cleared += 1

        if counted == 0:
            return None, 0
        return cleared / counted, counted

    # -- momentum ------------------------------------------------------

    def _momentum(self, pair: str) -> Signal | None:
        now = datetime.now(timezone.utc)
        then = self.history.price_at_or_before(pair, now - timedelta(days=self.momentum_days))
        latest = self.history.latest(pair)
        if then is None or latest is None or then.mid <= 0:
            return None

        move = (latest.mid - then.mid) / then.mid * D("10000")
        direction = (
            Direction.UP if move > 0 else Direction.DOWN if move < 0 else Direction.FLAT
        )
        return Signal(
            rule=f"{self.momentum_days}-day momentum",
            direction=direction,
            magnitude_bps=move,
            detail=(
                f"{latest.mid:,.4f} now against {then.mid:,.4f} "
                f"{self.momentum_days} days ago"
            ),
        )

    # -- the verdict ---------------------------------------------------

    def assess(
        self,
        pair: str,
        bid: Decimal,
        ask: Decimal,
        instrument_class: InstrumentClass = InstrumentClass.CRYPTO,
        trade_value: Decimal = D("500"),
    ) -> Verdict:
        cost = self._round_trip_bps(bid, ask, instrument_class, trade_value)
        hurdle = cost * 2   # the same 2x margin the risk gate applies
        days = self.history.days_of(pair)

        if days < self.min_days:
            return Verdict(
                pair=pair,
                action=Action.NEED_DATA,
                reason=(
                    f"{days:.1f} of {self.min_days} days recorded. Momentum over a "
                    f"shorter window than this is noise, so no view is offered."
                ),
                cost_bps=cost,
                hurdle_bps=hurdle,
                instrument_class=instrument_class.value,
                days_of_history=days,
                days_needed=max(0.0, self.min_days - days),
            )

        momentum = self._momentum(pair)
        if momentum is None:
            return Verdict(
                pair=pair, action=Action.NEED_DATA,
                reason="History exists but not spanning the momentum window yet.",
                cost_bps=cost, hurdle_bps=hurdle,
                instrument_class=instrument_class.value, days_of_history=days,
                days_needed=max(0.0, self.min_days - days),
            )

        rate, samples = self._hit_rate(pair, hurdle)
        signals = [momentum]
        size = abs(momentum.magnitude_bps)

        if size < hurdle:
            return Verdict(
                pair=pair, action=Action.NO_TRADE,
                reason=(
                    f"Moved {size:.0f}bp over {self.momentum_days} days. A round trip "
                    f"costs {cost:.0f}bp and needs {hurdle:.0f}bp to be worth doing, "
                    f"so this move would not have paid for itself."
                ),
                cost_bps=cost, hurdle_bps=hurdle, signals=signals,
                instrument_class=instrument_class.value,
                hit_rate=rate, samples=samples, days_of_history=days,
            )

        action = Action.BUY if momentum.direction is Direction.UP else Action.SELL
        rate_text = (
            f" Historically {rate:.0%} of {self.momentum_days}-day moves in this pair "
            f"cleared that hurdle ({samples} windows measured)."
            if rate is not None else ""
        )
        return Verdict(
            pair=pair, action=action,
            reason=(
                f"Moved {size:.0f}bp over {self.momentum_days} days, against a "
                f"{hurdle:.0f}bp hurdle.{rate_text}"
            ),
            cost_bps=cost, hurdle_bps=hurdle, signals=signals,
            instrument_class=instrument_class.value,
            hit_rate=rate, samples=samples, days_of_history=days,
        )

    def assess_all(
        self,
        quotes: dict[str, tuple[Decimal, Decimal]],
        instruments: dict[str, Instrument] | None = None,
        trade_value: Decimal = D("500"),
    ) -> list[Verdict]:
        """Assess everything, actionable first.

        `instruments` maps symbol to Instrument so each is costed as what it
        actually is. Without it, everything is treated as crypto.
        """
        lookup = instruments or {}
        verdicts = []
        for symbol, (bid, ask) in quotes.items():
            inst = lookup.get(symbol)
            cls = inst.instrument_class if inst else InstrumentClass.CRYPTO
            verdicts.append(self.assess(symbol, bid, ask, cls, trade_value))
        order = {Action.BUY: 0, Action.SELL: 1, Action.NO_TRADE: 2, Action.NEED_DATA: 3}
        verdicts.sort(key=lambda v: (order[v.action], v.cost_bps))
        return verdicts

    def summary(self, verdicts: list[Verdict]) -> dict:
        actionable = [v for v in verdicts if v.actionable]
        coverage = self.history.coverage()
        return {
            "actionable": len(actionable),
            "assessed": len(verdicts),
            "collecting": sum(1 for v in verdicts if v.action is Action.NEED_DATA),
            "history_days": round(coverage["days"], 2),
            "observations": coverage["observations"],
            "min_days": self.min_days,
            "momentum_days": self.momentum_days,
        }
