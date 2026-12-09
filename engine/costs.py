"""
Transaction cost model.

The dominant, best-documented cause of retail trading losses is cost
multiplied by turnover, not stock selection. Barber & Odean found that
*gross* returns were roughly flat across every turnover level in 66,465 US
households -- the active traders were not picking worse stocks, they were
paying to trade. In the Taiwan data, commissions and transaction taxes
accounted for 66% of aggregate individual losses.

So this module is not an accounting convenience. It is the hard constraint
the signal layer has to clear before a trade is allowed, and it belongs in
the risk gate rather than in a report generated afterwards.

The headline UK number: a £2,000 round trip in an LSE main-market share
costs roughly 0.60%, of which 83% is stamp duty. The same trade in a US
stock costs about 0.03%. Twenty times cheaper, for identical mechanics.

Fee schedules are IBKR's published UK retail rates as at September 2026 and
Kraken's base spot tier. They change; see `CostModel` to override.

Not tax or investment advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum

__all__ = [
    "InstrumentClass",
    "CostModel",
    "CostBreakdown",
    "DEFAULT_SPREAD_BPS",
]

D = Decimal


class InstrumentClass(str, Enum):
    """What an instrument is, for cost purposes.

    The distinction that matters most is which UK instruments attract Stamp
    Duty Reserve Tax on purchase. ETFs escape it because the ones sold to UK
    investors are overwhelmingly Irish or Luxembourg domiciled, and AIM
    escapes it under the recognised growth market exemption.
    """

    UK_MAIN = "uk_main"        # LSE main market shares -- 0.5% SDRT on buys
    UK_GROWTH = "uk_growth"    # AIM / AQSE -- SDRT exempt, but wide spreads
    UK_ETF = "uk_etf"          # LSE-listed UCITS ETF -- SDRT exempt AND liquid
    UK_NEW_LISTING = "uk_new"  # listed on/after 27 Nov 2025 -- 3-year relief
    US_EQUITY = "us_equity"
    US_ETF = "us_etf"
    CRYPTO = "crypto"


#: Indicative round-trip half-spreads in basis points, by instrument class.
#: These are starting assumptions only. No free, authoritative table of UK
#: spreads by index band exists -- measure your own universe and replace
#: these. The trading service (SETS vs SETSqx vs SEAQ) predicts spread far
#: better than the market-cap band does.
DEFAULT_SPREAD_BPS: dict[InstrumentClass, Decimal] = {
    InstrumentClass.UK_MAIN: D("8"),      # FTSE 350, one side
    InstrumentClass.UK_GROWTH: D("250"),  # AIM on SETSqx -- deliberately brutal
    InstrumentClass.UK_ETF: D("5"),
    InstrumentClass.UK_NEW_LISTING: D("15"),
    InstrumentClass.US_EQUITY: D("2"),
    InstrumentClass.US_ETF: D("1"),
    InstrumentClass.CRYPTO: D("10"),
}

_SDRT_CLASSES = {InstrumentClass.UK_MAIN}
_UK_CLASSES = {
    InstrumentClass.UK_MAIN,
    InstrumentClass.UK_GROWTH,
    InstrumentClass.UK_ETF,
    InstrumentClass.UK_NEW_LISTING,
}
_CRYPTO_CLASSES = {InstrumentClass.CRYPTO}


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Every component of a round trip, so nothing hides in a total."""

    value: Decimal
    instrument_class: InstrumentClass
    commission: Decimal
    stamp_duty: Decimal
    levy: Decimal
    spread: Decimal

    @property
    def total(self) -> Decimal:
        return self.commission + self.stamp_duty + self.levy + self.spread

    @property
    def bps(self) -> Decimal:
        """Round-trip cost in basis points of traded value."""
        if self.value == 0:
            return D("0")
        return (self.total / self.value) * D("10000")

    @property
    def pct(self) -> Decimal:
        return self.bps / D("100")

    @property
    def tax_share(self) -> Decimal:
        """Proportion of the cost that is tax rather than market friction."""
        if self.total == 0:
            return D("0")
        return (self.stamp_duty + self.levy) / self.total

    def explain(self) -> str:
        lines = [
            f"Round trip on £{self.value:,.2f} ({self.instrument_class.value}):",
            f"  commission   £{self.commission:>10,.2f}",
            f"  stamp duty   £{self.stamp_duty:>10,.2f}",
            f"  levy         £{self.levy:>10,.2f}",
            f"  spread       £{self.spread:>10,.2f}",
            f"  {'-' * 24}",
            f"  total        £{self.total:>10,.2f}   "
            f"({self.pct:.3f}%, {self.bps:.1f} bps)",
        ]
        if self.tax_share > D("0.5"):
            lines.append(
                f"  {self.tax_share:.0%} of this is tax, not market friction."
            )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CostModel:
    """IBKR UK retail rates and Kraken base spot tier, September 2026.

    All rates are per side unless named otherwise. Override any field to
    model a different broker or a better commission tier.
    """

    # --- UK equities (IBKR tiered) ---
    uk_commission_rate: Decimal = D("0.0005")      # 0.05% of value
    uk_commission_min: Decimal = D("1.00")
    sdrt_rate: Decimal = D("0.005")                # 0.5%, purchases only
    ptm_levy: Decimal = D("1.50")                  # per trade over the threshold
    ptm_threshold: Decimal = D("10000")

    # --- US equities (IBKR tiered), expressed in GBP for simplicity ---
    us_commission_per_share: Decimal = D("0.0028")  # ~$0.0035 at 1.25 USD/GBP
    us_commission_min: Decimal = D("0.28")
    us_commission_max_rate: Decimal = D("0.01")     # capped at 1% of value

    # --- Crypto (venue-dependent; see the presets below) ---
    crypto_taker_rate: Decimal = D("0.008")         # Kraken base spot tier
    crypto_maker_rate: Decimal = D("0.004")

    spreads: dict[InstrumentClass, Decimal] = field(
        default_factory=lambda: dict(DEFAULT_SPREAD_BPS)
    )

    # ------------------------------------------------------------------
    # Venue presets
    # ------------------------------------------------------------------

    @classmethod
    def kraken(cls) -> "CostModel":
        """Kraken base spot tier -- 0.40% maker / 0.80% taker."""
        return cls()

    @classmethod
    def revolut_x(cls) -> "CostModel":
        """Revolut X -- 0% maker / 0.09% taker, flat, no volume tiers.

        Roughly nine times cheaper on the taker side than Kraken's base
        tier, which changes the crypto arithmetic materially: a strategy
        that Kraken's fees would bury can clear its costs here. Spot only,
        long only, and no FSCS protection -- Revolut X is registered with
        the FCA under the money-laundering regulations, which is an AML
        registration rather than authorisation for investment business.
        """
        return cls(
            crypto_taker_rate=D("0.0009"),
            crypto_maker_rate=D("0"),
        )

    # ------------------------------------------------------------------
    # One side
    # ------------------------------------------------------------------

    def commission(
        self,
        value: Decimal,
        instrument_class: InstrumentClass,
        shares: Decimal | None = None,
    ) -> Decimal:
        """Broker commission for one side of a trade."""
        if instrument_class in _CRYPTO_CLASSES:
            return value * self.crypto_taker_rate

        if instrument_class in _UK_CLASSES:
            return max(value * self.uk_commission_rate, self.uk_commission_min)

        # US: per-share with a floor and a percentage cap.
        if shares is None:
            # Without a share count, the FLOOR is the realistic answer. On any
            # ordinary trade the per-share charge is pennies and the minimum
            # binds; the 1% cap only bites on large share counts in very
            # low-priced stocks. Returning the cap here overstated US costs
            # roughly eighteen-fold and made US equities look more expensive
            # than UK ones -- the exact opposite of the truth, since UK shares
            # carry 50bp of stamp duty that US shares do not.
            return min(self.us_commission_min, value * self.us_commission_max_rate)
        raw = shares * self.us_commission_per_share
        return min(max(raw, self.us_commission_min), value * self.us_commission_max_rate)

    def stamp_duty(
        self, value: Decimal, instrument_class: InstrumentClass, is_purchase: bool
    ) -> Decimal:
        """SDRT. Charged on purchases of UK main-market shares only."""
        if not is_purchase or instrument_class not in _SDRT_CLASSES:
            return D("0")
        return value * self.sdrt_rate

    def levy(self, value: Decimal, instrument_class: InstrumentClass) -> Decimal:
        """PTM levy on UK trades above the threshold."""
        if instrument_class not in _UK_CLASSES:
            return D("0")
        return self.ptm_levy if value > self.ptm_threshold else D("0")

    def spread_cost(
        self,
        value: Decimal,
        instrument_class: InstrumentClass,
        spread_bps: Decimal | None = None,
    ) -> Decimal:
        """Half-spread paid on one side."""
        bps = spread_bps if spread_bps is not None else self.spreads[instrument_class]
        return value * bps / D("10000")

    # ------------------------------------------------------------------
    # Round trip
    # ------------------------------------------------------------------

    def round_trip(
        self,
        value: Decimal,
        instrument_class: InstrumentClass,
        shares: Decimal | None = None,
        spread_bps: Decimal | None = None,
    ) -> CostBreakdown:
        """Full cost of buying and later selling `value` of an instrument.

        Both sides are priced at the same value, which understates the cost
        slightly when a position appreciates and overstates it when it falls.
        The error is second order next to the spread assumption.
        """
        if value < 0:
            raise ValueError("value cannot be negative")

        commission = self.commission(value, instrument_class, shares) * 2
        duty = self.stamp_duty(value, instrument_class, is_purchase=True)
        lev = self.levy(value, instrument_class) * 2
        spread = self.spread_cost(value, instrument_class, spread_bps) * 2

        return CostBreakdown(
            value=value,
            instrument_class=instrument_class,
            commission=commission,
            stamp_duty=duty,
            levy=lev,
            spread=spread,
        )

    # ------------------------------------------------------------------
    # The gate
    # ------------------------------------------------------------------

    def clears_hurdle(
        self,
        expected_edge_bps: Decimal,
        value: Decimal,
        instrument_class: InstrumentClass,
        margin: Decimal = D("2.0"),
        shares: Decimal | None = None,
        spread_bps: Decimal | None = None,
    ) -> tuple[bool, str]:
        """Would this trade's expected edge survive its own costs?

        `margin` is how many times the cost the edge must exceed. The default
        of 2.0 is deliberately demanding, because the published edge is
        already the optimistic number: across 97 predictors, returns fell 26%
        out-of-sample and 58% after publication. An edge that only just
        clears its costs in a backtest will not clear them live.
        """
        breakdown = self.round_trip(value, instrument_class, shares, spread_bps)
        required = breakdown.bps * margin
        passed = expected_edge_bps >= required

        if passed:
            reason = (
                f"edge {expected_edge_bps:.1f} bps clears {required:.1f} bps "
                f"({margin}x the {breakdown.bps:.1f} bps round trip)"
            )
        else:
            shortfall = required - expected_edge_bps
            reason = (
                f"edge {expected_edge_bps:.1f} bps is {shortfall:.1f} bps short "
                f"of the {required:.1f} bps required "
                f"({margin}x the {breakdown.bps:.1f} bps round trip)"
            )
        return passed, reason

    # ------------------------------------------------------------------
    # Strategy-level
    # ------------------------------------------------------------------

    def annual_drag_bps(
        self,
        monthly_turnover: Decimal,
        instrument_class: InstrumentClass,
        typical_trade_value: Decimal = D("2000"),
        spread_bps: Decimal | None = None,
    ) -> Decimal:
        """Annual cost drag in bps for a strategy at a given turnover.

        `monthly_turnover` is one-sided, as a fraction -- so 0.0196 for gross
        profitability, 0.345 for standard monthly-rebalanced momentum. Those
        are Novy-Marx & Velikov's measured figures.

        drag = 12 x monthly turnover x round-trip cost
        """
        if monthly_turnover < 0:
            raise ValueError("turnover cannot be negative")
        rt = self.round_trip(
            typical_trade_value, instrument_class, spread_bps=spread_bps
        )
        return D("12") * monthly_turnover * rt.bps
