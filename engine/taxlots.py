"""
UK Capital Gains Tax share-matching engine.

Implements the statutory identification rules for disposals of shares and
other fungible assets held by an individual (TCGA 1992), in the order HMRC
applies them:

    1. Same-day rule      -- s.105(1)
    2. 30-day rule        -- s.106A(5), (5A)  ("bed and breakfasting")
    3. Section 104 pool   -- s.104, at pooled average cost

The same rules apply to cryptoassets, with a separate pool per token type
(HMRC CRYPTO22200). NFTs are not pooled and are out of scope here.

Why this exists
---------------
A broker reports realised P&L on a FIFO or average-cost basis. HMRC does
not. For any system that re-enters the same instrument repeatedly, the two
answers diverge sharply, because nearly every disposal ends up matched
against a subsequent repurchase rather than against the pool. This module
produces the HMRC answer; it is not a substitute for the broker's.

Conventions
-----------
All monetary amounts are GBP Decimals. Quantities are Decimals so that
fractional crypto units work.

    Allowable cost of an acquisition = (quantity x price) + fees
    Disposal proceeds                = (quantity x price) - fees

"fees" means incidental costs of acquisition or disposal: commission, and
on a UK share purchase, stamp duty / SDRT. Both are allowable under
s.38 TCGA 1992.

Not tax advice. Verify against HMRC guidance and a qualified adviser
before relying on the output for a return.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from typing import Iterable, Sequence

__all__ = [
    "Side",
    "MatchRule",
    "Trade",
    "Allocation",
    "Disposal",
    "PoolState",
    "MatchResult",
    "match_disposals",
    "PENNY",
]

# The 30-day window is inclusive of the 30 days *following* the disposal.
BNB_WINDOW_DAYS = 30

PENNY = Decimal("0.01")
QTY_EXP = Decimal("0.00000001")  # 8dp, enough for satoshis


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class MatchRule(str, Enum):
    """Which statutory rule matched a slice of a disposal."""

    SAME_DAY = "same-day"          # s.105(1)
    THIRTY_DAY = "30-day"          # s.106A(5)
    POOL = "s.104 pool"            # s.104
    UNMATCHED = "unmatched"        # disposal exceeded holdings -- a data error


@dataclass(frozen=True, slots=True)
class Trade:
    """A single acquisition or disposal.

    `price` is per unit, excluding fees. `fees` are the incidental costs of
    the transaction (commission, and stamp duty on UK share purchases).
    """

    date: date
    asset: str
    side: Side
    quantity: Decimal
    price: Decimal
    fees: Decimal = Decimal("0")
    ref: str | None = None

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError(f"quantity must be positive, got {self.quantity!r}")
        if self.price < 0:
            raise ValueError(f"price cannot be negative, got {self.price!r}")
        if self.fees < 0:
            raise ValueError(f"fees cannot be negative, got {self.fees!r}")

    @property
    def gross(self) -> Decimal:
        return self.quantity * self.price

    @property
    def allowable_cost(self) -> Decimal:
        """Total acquisition cost including incidental costs."""
        return self.gross + self.fees

    @property
    def net_proceeds(self) -> Decimal:
        """Disposal proceeds net of incidental costs."""
        return self.gross - self.fees


@dataclass(frozen=True, slots=True)
class Allocation:
    """One slice of a disposal, matched under a single statutory rule."""

    rule: MatchRule
    quantity: Decimal
    cost: Decimal            # allowable cost attributed to this slice
    proceeds: Decimal        # disposal proceeds attributed to this slice
    acquired_on: date | None  # None for pool and unmatched slices

    @property
    def gain(self) -> Decimal:
        return self.proceeds - self.cost


@dataclass(slots=True)
class Disposal:
    """A disposal event, decomposed into its statutory matches."""

    date: date
    asset: str
    quantity: Decimal
    proceeds: Decimal
    allocations: list[Allocation] = field(default_factory=list)

    @property
    def cost(self) -> Decimal:
        return sum((a.cost for a in self.allocations), Decimal("0"))

    @property
    def gain(self) -> Decimal:
        return self.proceeds - self.cost

    @property
    def rules_used(self) -> list[MatchRule]:
        seen: list[MatchRule] = []
        for a in self.allocations:
            if a.rule not in seen:
                seen.append(a.rule)
        return seen

    def rounded_gain(self) -> Decimal:
        return self.gain.quantize(PENNY, rounding=ROUND_HALF_UP)


@dataclass(slots=True)
class PoolState:
    """The s.104 holding for one asset: a quantity and a pooled cost."""

    asset: str
    quantity: Decimal = Decimal("0")
    cost: Decimal = Decimal("0")

    @property
    def average_cost(self) -> Decimal:
        if self.quantity == 0:
            return Decimal("0")
        return self.cost / self.quantity

    def add(self, quantity: Decimal, cost: Decimal) -> None:
        self.quantity += quantity
        self.cost += cost

    def remove(self, quantity: Decimal) -> Decimal:
        """Remove `quantity` at pooled average cost; returns the cost removed."""
        if quantity <= 0:
            return Decimal("0")
        if quantity > self.quantity:
            raise ValueError(
                f"{self.asset}: cannot remove {quantity} from a pool of {self.quantity}"
            )
        # Take a proportionate share of cost, so rounding never strands pennies.
        if quantity == self.quantity:
            cost = self.cost
        else:
            cost = self.cost * (quantity / self.quantity)
        self.quantity -= quantity
        self.cost -= cost
        return cost


@dataclass(slots=True)
class MatchResult:
    disposals: list[Disposal]
    pools: dict[str, PoolState]
    warnings: list[str] = field(default_factory=list)

    def total_gain(self) -> Decimal:
        return sum((d.gain for d in self.disposals), Decimal("0"))

    def total_proceeds(self) -> Decimal:
        return sum((d.proceeds for d in self.disposals), Decimal("0"))

    def gains_for_tax_year(self, year_start: int) -> Decimal:
        """Net chargeable gains for the UK tax year beginning 6 April `year_start`."""
        start = date(year_start, 4, 6)
        end = date(year_start + 1, 4, 5)
        return sum(
            (d.gain for d in self.disposals if start <= d.date <= end), Decimal("0")
        )

    def proceeds_for_tax_year(self, year_start: int) -> Decimal:
        """Total disposal proceeds -- the £50,000 Self Assessment reporting trigger."""
        start = date(year_start, 4, 6)
        end = date(year_start + 1, 4, 5)
        return sum(
            (d.proceeds for d in self.disposals if start <= d.date <= end),
            Decimal("0"),
        )


# --------------------------------------------------------------------------
# Internal working types
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _DayAggregate:
    """s.105(1): all same-day acquisitions (or disposals) are one transaction."""

    date: date
    asset: str
    quantity: Decimal
    amount: Decimal  # allowable cost for buys, net proceeds for sells
    remaining: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        self.remaining = self.quantity

    @property
    def unit_amount(self) -> Decimal:
        if self.quantity == 0:
            return Decimal("0")
        return self.amount / self.quantity

    def take(self, quantity: Decimal) -> Decimal:
        """Consume `quantity`, returning the proportionate amount."""
        if quantity <= 0:
            return Decimal("0")
        if quantity > self.remaining:
            raise ValueError("internal: over-allocation of a day aggregate")
        amount = self.amount * (quantity / self.quantity)
        self.remaining -= quantity
        return amount


def _aggregate_by_day(
    trades: Iterable[Trade], side: Side
) -> dict[str, list[_DayAggregate]]:
    """Collapse trades into one aggregate per (asset, date), per s.105(1)."""
    buckets: dict[tuple[str, date], list[Trade]] = defaultdict(list)
    for t in trades:
        if t.side is side:
            buckets[(t.asset, t.date)].append(t)

    out: dict[str, list[_DayAggregate]] = defaultdict(list)
    for (asset, d), group in buckets.items():
        qty = sum((t.quantity for t in group), Decimal("0"))
        if side is Side.BUY:
            amount = sum((t.allowable_cost for t in group), Decimal("0"))
        else:
            amount = sum((t.net_proceeds for t in group), Decimal("0"))
        out[asset].append(_DayAggregate(date=d, asset=asset, quantity=qty, amount=amount))

    for asset in out:
        out[asset].sort(key=lambda a: a.date)
    return out


# --------------------------------------------------------------------------
# The matching algorithm
# --------------------------------------------------------------------------


def match_disposals(trades: Sequence[Trade]) -> MatchResult:
    """Apply the UK share identification rules to `trades`.

    The 30-day rule looks *forward* from a disposal, so a single
    chronological walk is not sufficient. This runs two passes:

      Pass 1  For each disposal in date order, allocate against same-day
              acquisitions, then against acquisitions in the following 30
              days (earliest acquisition first). Record the allocations and
              reserve that quantity so it never reaches the pool.

      Pass 2  Walk chronologically. Acquisitions contribute only their
              *unreserved* quantity to the s.104 pool; disposals draw their
              *unmatched* remainder from the pool at average cost.
    """
    if not trades:
        return MatchResult(disposals=[], pools={})

    acquisitions = _aggregate_by_day(trades, Side.BUY)
    disposals_by_asset = _aggregate_by_day(trades, Side.SELL)

    warnings: list[str] = []
    results: dict[tuple[str, date], Disposal] = {}

    # ---- Pass 1: same-day and 30-day matching -----------------------------
    for asset, sells in disposals_by_asset.items():
        buys = acquisitions.get(asset, [])

        for sell in sells:
            disposal = Disposal(
                date=sell.date,
                asset=asset,
                quantity=sell.quantity,
                proceeds=sell.amount,
            )
            results[(asset, sell.date)] = disposal
            unit_proceeds = sell.unit_amount

            # Rule 1 -- same day (s.105(1)).
            for buy in buys:
                if buy.date != sell.date or buy.remaining <= 0:
                    continue
                take = min(sell.remaining, buy.remaining)
                if take <= 0:
                    break
                cost = buy.take(take)
                sell.remaining -= take
                disposal.allocations.append(
                    Allocation(
                        rule=MatchRule.SAME_DAY,
                        quantity=take,
                        cost=cost,
                        proceeds=unit_proceeds * take,
                        acquired_on=buy.date,
                    )
                )
                break  # only one aggregate per (asset, day)

            # Rule 2 -- acquired within the 30 days after disposal (s.106A).
            if sell.remaining > 0:
                window_end = sell.date + timedelta(days=BNB_WINDOW_DAYS)
                for buy in buys:
                    if sell.remaining <= 0:
                        break
                    if not (sell.date < buy.date <= window_end):
                        continue
                    if buy.remaining <= 0:
                        continue
                    take = min(sell.remaining, buy.remaining)
                    cost = buy.take(take)
                    sell.remaining -= take
                    disposal.allocations.append(
                        Allocation(
                            rule=MatchRule.THIRTY_DAY,
                            quantity=take,
                            cost=cost,
                            proceeds=unit_proceeds * take,
                            acquired_on=buy.date,
                        )
                    )

    # ---- Pass 2: the s.104 pool ------------------------------------------
    pools: dict[str, PoolState] = {}
    all_assets = set(acquisitions) | set(disposals_by_asset)

    for asset in sorted(all_assets):
        pool = PoolState(asset=asset)
        pools[asset] = pool

        events: list[tuple[date, int, _DayAggregate]] = []
        # Sort key: date, then acquisitions (0) before disposals (1) on the
        # same day, so a same-day buy that was not consumed by the same-day
        # rule is still available to the pool for that day's disposal.
        for buy in acquisitions.get(asset, []):
            events.append((buy.date, 0, buy))
        for sell in disposals_by_asset.get(asset, []):
            events.append((sell.date, 1, sell))
        events.sort(key=lambda e: (e[0], e[1]))

        for _, kind, agg in events:
            if kind == 0:
                if agg.remaining > 0:
                    pool.add(agg.remaining, agg.take(agg.remaining))
                continue

            if agg.remaining <= 0:
                continue

            disposal = results[(asset, agg.date)]
            unit_proceeds = agg.unit_amount
            take = min(agg.remaining, pool.quantity)

            if take > 0:
                cost = pool.remove(take)
                agg.remaining -= take
                disposal.allocations.append(
                    Allocation(
                        rule=MatchRule.POOL,
                        quantity=take,
                        cost=cost,
                        proceeds=unit_proceeds * take,
                        acquired_on=None,
                    )
                )

            if agg.remaining > 0:
                # Disposing of more than was ever held. Almost always a data
                # problem: a missing opening balance, a corporate action, or
                # a transfer in from another account.
                warnings.append(
                    f"{asset}: disposal on {agg.date} exceeds holdings by "
                    f"{agg.remaining} units -- treated as nil cost. Check for a "
                    f"missing acquisition, transfer in, or corporate action."
                )
                disposal.allocations.append(
                    Allocation(
                        rule=MatchRule.UNMATCHED,
                        quantity=agg.remaining,
                        cost=Decimal("0"),
                        proceeds=unit_proceeds * agg.remaining,
                        acquired_on=None,
                    )
                )
                agg.remaining = Decimal("0")

    ordered = sorted(results.values(), key=lambda d: (d.date, d.asset))
    return MatchResult(disposals=ordered, pools=pools, warnings=warnings)
