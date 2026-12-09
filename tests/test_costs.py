"""Tests for the transaction cost model.

The headline figures are checked by hand against the research: a UK
main-market round trip should land near 60 bps with stamp duty dominating,
and the US equivalent near 3 bps.
"""

from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.costs import CostModel, InstrumentClass  # noqa: E402

D = Decimal


@pytest.fixture
def model() -> CostModel:
    return CostModel()


# ---------------------------------------------------------------------------
# The headline numbers
# ---------------------------------------------------------------------------


def test_uk_main_market_round_trip_is_dominated_by_stamp_duty(model):
    """£2,000 in an LSE main-market share.

    commission  2 x max(2000 x 0.0005, 1.00) = 2 x 1.00 = £2.00
    stamp duty  2000 x 0.005                             = £10.00
    levy        nil, below the £10,000 threshold
    spread      2 x (2000 x 8/10000)                     = £3.20
                                                           -------
                                                           £15.20  = 76 bps
    """
    c = model.round_trip(D("2000"), InstrumentClass.UK_MAIN)

    assert c.commission == D("2.00")
    assert c.stamp_duty == D("10.00")
    assert c.levy == D("0")
    assert c.spread == D("3.20")
    assert c.total == D("15.20")
    assert c.bps == pytest.approx(D("76"), abs=D("0.1"))
    # Stamp duty and levy are the majority of the cost.
    assert c.tax_share > D("0.6")


def test_us_equity_round_trip_is_an_order_of_magnitude_cheaper(model):
    """The same £2,000 in a US stock: no stamp duty, tighter spread."""
    uk = model.round_trip(D("2000"), InstrumentClass.UK_MAIN)
    us = model.round_trip(D("2000"), InstrumentClass.US_EQUITY, shares=D("40"))

    assert us.stamp_duty == D("0")
    assert us.bps < uk.bps / 10
    assert us.bps < D("15")


def test_uk_etf_escapes_stamp_duty_and_is_the_real_cost_escape_hatch(model):
    """LSE-listed UCITS ETFs are SDRT-exempt *and* liquid.

    AIM is also SDRT-exempt but its spreads more than undo the saving --
    the next test shows that.
    """
    main = model.round_trip(D("5000"), InstrumentClass.UK_MAIN)
    etf = model.round_trip(D("5000"), InstrumentClass.UK_ETF)

    assert etf.stamp_duty == D("0")
    assert etf.bps < main.bps / 3


def test_aim_saves_stamp_duty_and_loses_far_more_on_spread(model):
    """The correction from the signal brief, as an executable assertion.

    AIM saves 50 bps of stamp duty against a spread that on typical names
    runs into the hundreds of basis points.
    """
    main = model.round_trip(D("2000"), InstrumentClass.UK_MAIN)
    aim = model.round_trip(D("2000"), InstrumentClass.UK_GROWTH)

    assert aim.stamp_duty == D("0")
    assert aim.bps > main.bps, "AIM should be more expensive despite the exemption"

    saved = main.stamp_duty - aim.stamp_duty
    lost = aim.spread - main.spread
    assert lost > saved


def test_new_uk_listings_get_the_three_year_relief(model):
    c = model.round_trip(D("2000"), InstrumentClass.UK_NEW_LISTING)
    assert c.stamp_duty == D("0")


# ---------------------------------------------------------------------------
# Fee mechanics
# ---------------------------------------------------------------------------


def test_uk_commission_floor_binds_on_small_trades(model):
    small = model.commission(D("500"), InstrumentClass.UK_MAIN)
    assert small == D("1.00")  # floor, not 0.05% of 500 = 0.25

    large = model.commission(D("10000"), InstrumentClass.UK_MAIN)
    assert large == D("5.00")  # 0.05%


def test_ptm_levy_applies_only_above_the_threshold(model):
    assert model.levy(D("9999"), InstrumentClass.UK_MAIN) == D("0")
    assert model.levy(D("10001"), InstrumentClass.UK_MAIN) == D("1.50")
    assert model.levy(D("50000"), InstrumentClass.US_EQUITY) == D("0")


def test_us_commission_is_capped_at_one_percent(model):
    """A large share count in a penny stock hits the cap, not the per-share rate."""
    value = D("100")
    uncapped = D("10000") * model.us_commission_per_share  # 10,000 shares
    charged = model.commission(value, InstrumentClass.US_EQUITY, shares=D("10000"))

    assert uncapped > value * D("0.01")
    assert charged == value * D("0.01")


def test_stamp_duty_is_charged_on_purchases_only(model):
    buy = model.stamp_duty(D("1000"), InstrumentClass.UK_MAIN, is_purchase=True)
    sell = model.stamp_duty(D("1000"), InstrumentClass.UK_MAIN, is_purchase=False)
    assert buy == D("5.00")
    assert sell == D("0")


def test_crypto_taker_fees_dwarf_equity_commission(model):
    c = model.round_trip(D("2000"), InstrumentClass.CRYPTO)
    # 0.80% each way plus spread -- comfortably over 160 bps.
    assert c.bps > D("160")


def test_spread_can_be_overridden_per_instrument(model):
    default = model.round_trip(D("2000"), InstrumentClass.UK_MAIN)
    tight = model.round_trip(D("2000"), InstrumentClass.UK_MAIN, spread_bps=D("2"))
    assert tight.bps < default.bps


def test_negative_value_is_rejected(model):
    with pytest.raises(ValueError):
        model.round_trip(D("-100"), InstrumentClass.UK_MAIN)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def test_hurdle_rejects_an_edge_that_only_just_covers_costs(model):
    """A 2x margin is required, because the published edge is the optimistic one."""
    cost = model.round_trip(D("2000"), InstrumentClass.UK_MAIN).bps

    passed, reason = model.clears_hurdle(
        cost + D("1"), D("2000"), InstrumentClass.UK_MAIN
    )
    assert passed is False
    assert "short of" in reason


def test_hurdle_accepts_a_comfortable_edge(model):
    cost = model.round_trip(D("2000"), InstrumentClass.UK_MAIN).bps
    passed, reason = model.clears_hurdle(
        cost * 3, D("2000"), InstrumentClass.UK_MAIN
    )
    assert passed is True
    assert "clears" in reason


def test_the_same_edge_passes_in_us_and_fails_in_uk(model):
    """Instrument choice, not signal quality, decides marginal cases."""
    edge = D("40")  # 40 bps

    uk_pass, _ = model.clears_hurdle(edge, D("2000"), InstrumentClass.UK_MAIN)
    us_pass, _ = model.clears_hurdle(
        edge, D("2000"), InstrumentClass.US_EQUITY, shares=D("40")
    )
    assert uk_pass is False
    assert us_pass is True


# ---------------------------------------------------------------------------
# Strategy-level drag, matching the published turnover figures
# ---------------------------------------------------------------------------


def test_quality_turnover_is_affordable_and_momentum_is_not(model):
    """Novy-Marx & Velikov's measured monthly one-sided turnover.

    Gross profitability turns over 1.96% a month; momentum 34.5%. Against a
    realistic 1-3% post-decay gross premium, the first is comfortable and the
    second is most of the edge.
    """
    quality = model.annual_drag_bps(D("0.0196"), InstrumentClass.UK_MAIN)
    momentum = model.annual_drag_bps(D("0.345"), InstrumentClass.UK_MAIN)

    assert quality < D("30")        # under 0.30% a year
    assert momentum > D("250")      # over 2.5% a year
    assert momentum > quality * 15


def test_short_term_reversal_is_excluded_on_cost_not_on_evidence(model):
    """~91% monthly turnover. The evidence is good; the arithmetic is fatal."""
    drag = model.annual_drag_bps(D("0.909"), InstrumentClass.UK_MAIN)
    assert drag > D("700")  # over 7% a year, against a 1-3% premium


def test_switching_to_etfs_rescues_a_mid_turnover_strategy(model):
    """The escape hatch, quantified."""
    shares = model.annual_drag_bps(D("0.10"), InstrumentClass.UK_MAIN)
    etfs = model.annual_drag_bps(D("0.10"), InstrumentClass.UK_ETF)
    assert etfs < shares / 3


def test_negative_turnover_is_rejected(model):
    with pytest.raises(ValueError):
        model.annual_drag_bps(D("-0.1"), InstrumentClass.UK_MAIN)


# ---------------------------------------------------------------------------
# Venue presets
# ---------------------------------------------------------------------------


def test_revolut_x_is_an_order_of_magnitude_cheaper_than_kraken():
    """0.09% taker against 0.80% -- this changes what crypto strategies survive."""
    kraken = CostModel.kraken().round_trip(D("2000"), InstrumentClass.CRYPTO)
    revolut = CostModel.revolut_x().round_trip(D("2000"), InstrumentClass.CRYPTO)

    assert revolut.bps < kraken.bps / 4
    assert revolut.stamp_duty == D("0")


def test_weekly_crypto_momentum_clears_the_hurdle_on_revolut_x_but_not_kraken():
    """Published edge for 2-4 week crypto momentum is ~2.1% a week, post-2020.

    Compared per round trip against the 2x hurdle, which is the gate the
    risk layer actually applies:

        Kraken     0.80% taker x2 + 20bp spread = 180 bps  -> needs 360 bps
        Revolut X  0.09% taker x2 + 20bp spread =  38 bps  -> needs  76 bps

    A 210 bps weekly edge clears the second and misses the first.

    Caveat the test cannot express: the published 2.1% is a long-short
    figure, and the research puts most of the alpha in the short leg on
    small coins. Revolut X is spot-only and long-only, so the realistic
    capture is a fraction of this. The 2x hurdle absorbs some of that; do
    not read a pass here as a green light.
    """
    weekly_edge_bps = D("210")

    kraken_pass, _ = CostModel.kraken().clears_hurdle(
        weekly_edge_bps, D("2000"), InstrumentClass.CRYPTO
    )
    revolut_pass, _ = CostModel.revolut_x().clears_hurdle(
        weekly_edge_bps, D("2000"), InstrumentClass.CRYPTO
    )

    assert kraken_pass is False
    assert revolut_pass is True


def test_us_commission_without_a_share_count_uses_the_floor_not_the_cap(model):
    """Regression: returning the cap here overstated US costs ~18x.

    On any ordinary trade the per-share charge is pennies and the £0.28
    minimum binds. Charging 1% instead made US equities look dearer than UK
    ones, which inverts the single most important cost fact in the system.
    """
    charged = model.commission(D("500"), InstrumentClass.US_EQUITY)
    assert charged == D("0.28")
    assert charged < D("500") * D("0.01")


def test_us_stays_cheaper_than_uk_however_the_share_count_is_supplied(model):
    for shares in (None, D("5"), D("20")):
        uk = model.round_trip(D("2000"), InstrumentClass.UK_MAIN, spread_bps=D("1"))
        us = model.round_trip(D("2000"), InstrumentClass.US_EQUITY,
                              shares=shares, spread_bps=D("1"))
        assert us.bps < uk.bps, f"US must be cheaper (shares={shares})"
