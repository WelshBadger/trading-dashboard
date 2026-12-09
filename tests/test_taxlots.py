"""Tests for the UK CGT share-matching engine.

Every expected figure below is derived by hand in the docstring or comments,
so a failure tells you which rule broke rather than just that a number moved.
"""

from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.taxlots import (  # noqa: E402
    MatchRule,
    Side,
    Trade,
    match_disposals,
)

D = Decimal


def buy(day: date, asset: str, qty, price, fees="0") -> Trade:
    return Trade(day, asset, Side.BUY, D(str(qty)), D(str(price)), D(str(fees)))


def sell(day: date, asset: str, qty, price, fees="0") -> Trade:
    return Trade(day, asset, Side.SELL, D(str(qty)), D(str(price)), D(str(fees)))


def approx(value: Decimal, expected: str, tol="0.005") -> bool:
    return abs(value - D(expected)) < D(tol)


# ---------------------------------------------------------------------------
# Rule 3: the section 104 pool
# ---------------------------------------------------------------------------


def test_pool_averages_cost_across_acquisitions():
    """Buy 1000 @ £1 (+£10), buy 500 @ £2 (+£10), sell 700 @ £3 (-£10).

    Pool      = 1500 units, cost £1010 + £1010 = £2020
    Cost of 700 = 2020 x 700/1500        = £942.6667
    Proceeds    = 700 x 3 - 10           = £2090
    Gain                                 = £1147.3333
    Pool after  = 800 units, cost £1077.3333
    """
    trades = [
        buy(date(2026, 1, 5), "VOD.L", 1000, "1.00", "10"),
        buy(date(2026, 2, 5), "VOD.L", 500, "2.00", "10"),
        sell(date(2026, 3, 5), "VOD.L", 700, "3.00", "10"),
    ]
    r = match_disposals(trades)

    assert len(r.disposals) == 1
    d = r.disposals[0]
    assert d.rules_used == [MatchRule.POOL]
    assert approx(d.proceeds, "2090")
    assert approx(d.cost, "942.6667")
    assert d.rounded_gain() == D("1147.33")

    pool = r.pools["VOD.L"]
    assert pool.quantity == D("800")
    assert approx(pool.cost, "1077.3333")
    assert not r.warnings


def test_pool_fully_emptied_leaves_no_residual_cost():
    trades = [
        buy(date(2026, 1, 5), "X", 300, "1.00"),
        buy(date(2026, 1, 9), "X", 700, "3.00"),
        sell(date(2026, 6, 1), "X", 1000, "2.50"),
    ]
    r = match_disposals(trades)
    pool = r.pools["X"]
    assert pool.quantity == D("0")
    assert pool.cost == D("0")
    # Cost 300 + 2100 = 2400; proceeds 2500; gain 100.
    assert r.disposals[0].rounded_gain() == D("100.00")


# ---------------------------------------------------------------------------
# Rule 1: the same-day rule, s.105(1)
# ---------------------------------------------------------------------------


def test_same_day_acquisition_matches_before_the_pool():
    """A day-10 sell matches the day-10 buy, not the cheaper day-1 pool.

    Same-day: cost £1000, proceeds £1200, gain £200.
    The day-1 holding is untouched.
    """
    trades = [
        buy(date(2026, 1, 1), "AAPL", 100, "5.00"),
        buy(date(2026, 1, 10), "AAPL", 100, "10.00"),
        sell(date(2026, 1, 10), "AAPL", 100, "12.00"),
    ]
    r = match_disposals(trades)
    d = r.disposals[0]

    assert d.rules_used == [MatchRule.SAME_DAY]
    assert d.rounded_gain() == D("200.00")

    pool = r.pools["AAPL"]
    assert pool.quantity == D("100")
    assert approx(pool.cost, "500")


def test_same_day_aggregates_multiple_trades_into_one():
    """s.105(1): all acquisitions on a day are a single acquisition.

    Two buys of 50 @ £8 and 50 @ £12 aggregate to 100 at £1000 total.
    Selling 100 @ £11 gives proceeds £1100 and a gain of £100 -- not two
    separate matches at different prices.
    """
    day = date(2026, 5, 20)
    trades = [
        buy(day, "Y", 50, "8.00"),
        buy(day, "Y", 50, "12.00"),
        sell(day, "Y", 100, "11.00"),
    ]
    r = match_disposals(trades)
    d = r.disposals[0]

    assert len(d.allocations) == 1
    assert d.allocations[0].rule is MatchRule.SAME_DAY
    assert d.rounded_gain() == D("100.00")


def test_same_day_partial_spills_into_pool():
    """Sell 150 with only 100 bought that day: 100 same-day, 50 from pool.

    Total proceeds  = 150 x 12 = £1800.
    Pool before     = 200 @ £2 = £400, average £2.

    Same-day slice: 100 units, cost £1000, proceeds 1800 x 100/150 = £1200,
                    gain £200.
    Pool slice:      50 units, cost   £100, proceeds 1800 x  50/150 =  £600,
                    gain £500.
    Net gain £700.
    """
    trades = [
        buy(date(2026, 1, 1), "Z", 200, "2.00"),
        buy(date(2026, 3, 1), "Z", 100, "10.00"),
        sell(date(2026, 3, 1), "Z", 150, "12.00"),
    ]
    r = match_disposals(trades)
    d = r.disposals[0]

    assert d.rules_used == [MatchRule.SAME_DAY, MatchRule.POOL]
    assert d.rounded_gain() == D("700.00")
    assert r.pools["Z"].quantity == D("150")


# ---------------------------------------------------------------------------
# Rule 2: the 30-day rule, s.106A -- the one that bites automated systems
# ---------------------------------------------------------------------------


def test_thirty_day_rule_blocks_the_loss_a_broker_would_report():
    """The headline case for any system that re-enters the same name.

    Buy 1000 @ £1 on day 1.  Sell 1000 @ £0.50 on day 50.  Buy 1000 @ £0.60
    on day 60 -- inside the 30-day window.

    A broker reports a realised loss of £500 on the day-50 sale.
    HMRC matches that disposal to the day-60 repurchase instead:
        cost £600, proceeds £500  ->  allowable loss of only £100.
    The original £1000 holding stays in the pool untouched.
    """
    trades = [
        buy(date(2026, 1, 1), "LLOY.L", 1000, "1.00"),
        sell(date(2026, 2, 19), "LLOY.L", 1000, "0.50"),
        buy(date(2026, 3, 1), "LLOY.L", 1000, "0.60"),
    ]
    r = match_disposals(trades)
    d = r.disposals[0]

    assert d.rules_used == [MatchRule.THIRTY_DAY]
    assert d.rounded_gain() == D("-100.00")  # not -500
    assert d.allocations[0].acquired_on == date(2026, 3, 1)

    pool = r.pools["LLOY.L"]
    assert pool.quantity == D("1000")
    assert approx(pool.cost, "1000")


def test_thirty_day_partial_match_splits_across_rules():
    """Sell 1000, repurchase only 400 within the window.

    30-day slice: 400 units, cost £240, proceeds 500 x 0.4 = £200, loss £40.
    Pool slice:   600 units, cost £600, proceeds £300,        loss £300.
    Total loss £340.  Pool after: 400 units at £400.
    """
    trades = [
        buy(date(2026, 1, 1), "A", 1000, "1.00"),
        sell(date(2026, 2, 19), "A", 1000, "0.50"),
        buy(date(2026, 3, 1), "A", 400, "0.60"),
    ]
    r = match_disposals(trades)
    d = r.disposals[0]

    assert d.rules_used == [MatchRule.THIRTY_DAY, MatchRule.POOL]
    assert d.rounded_gain() == D("-340.00")
    assert r.pools["A"].quantity == D("400")
    assert approx(r.pools["A"].cost, "400")


def test_thirty_day_window_boundary_is_inclusive_at_30_and_excludes_31():
    disposal_day = date(2026, 3, 1)

    inside = match_disposals(
        [
            buy(date(2026, 1, 1), "B", 100, "1.00"),
            sell(disposal_day, "B", 100, "2.00"),
            buy(date(2026, 3, 31), "B", 100, "1.50"),  # day +30
        ]
    )
    assert inside.disposals[0].rules_used == [MatchRule.THIRTY_DAY]

    outside = match_disposals(
        [
            buy(date(2026, 1, 1), "B", 100, "1.00"),
            sell(disposal_day, "B", 100, "2.00"),
            buy(date(2026, 4, 1), "B", 100, "1.50"),  # day +31
        ]
    )
    assert outside.disposals[0].rules_used == [MatchRule.POOL]


def test_same_day_takes_priority_over_thirty_day():
    """Both rules could apply; s.105 must win, and only the excess goes to s.106A."""
    trades = [
        buy(date(2026, 3, 10), "C", 100, "10.00"),   # same day as the sell
        sell(date(2026, 3, 10), "C", 150, "12.00"),
        buy(date(2026, 3, 20), "C", 50, "11.00"),    # inside the 30-day window
    ]
    r = match_disposals(trades)
    d = r.disposals[0]

    assert d.rules_used == [MatchRule.SAME_DAY, MatchRule.THIRTY_DAY]
    assert d.allocations[0].quantity == D("100")
    assert d.allocations[1].quantity == D("50")
    assert r.pools["C"].quantity == D("0")


def test_thirty_day_matches_earliest_acquisition_first():
    trades = [
        buy(date(2026, 1, 1), "E", 500, "1.00"),
        sell(date(2026, 2, 1), "E", 500, "2.00"),
        buy(date(2026, 2, 5), "E", 200, "1.80"),
        buy(date(2026, 2, 20), "E", 500, "1.90"),
    ]
    r = match_disposals(trades)
    d = r.disposals[0]

    thirty = [a for a in d.allocations if a.rule is MatchRule.THIRTY_DAY]
    assert [a.acquired_on for a in thirty] == [date(2026, 2, 5), date(2026, 2, 20)]
    assert thirty[0].quantity == D("200")
    assert thirty[1].quantity == D("300")


def test_one_acquisition_is_not_double_counted_by_two_disposals():
    """Two disposals compete for the same later purchase; the earlier wins."""
    trades = [
        buy(date(2026, 1, 1), "F", 200, "1.00"),
        sell(date(2026, 2, 1), "F", 100, "2.00"),
        sell(date(2026, 2, 10), "F", 100, "2.00"),
        buy(date(2026, 2, 15), "F", 100, "1.50"),
    ]
    r = match_disposals(trades)
    first, second = r.disposals

    assert first.rules_used == [MatchRule.THIRTY_DAY]
    assert second.rules_used == [MatchRule.POOL]
    assert r.pools["F"].quantity == D("100")


# ---------------------------------------------------------------------------
# Crypto: identical rules, one pool per token (CRYPTO22200)
# ---------------------------------------------------------------------------


def test_each_token_gets_its_own_pool():
    trades = [
        buy(date(2026, 1, 1), "BTC", "0.5", "30000"),
        buy(date(2026, 1, 1), "ETH", "10", "2000"),
        sell(date(2026, 6, 1), "BTC", "0.25", "40000"),
    ]
    r = match_disposals(trades)

    assert set(r.pools) == {"BTC", "ETH"}
    assert r.pools["BTC"].quantity == D("0.25")
    assert r.pools["ETH"].quantity == D("10")
    # Cost 0.25 x 30000 = 7500; proceeds 0.25 x 40000 = 10000; gain 2500.
    assert r.disposals[0].rounded_gain() == D("2500.00")


def test_fractional_quantities_survive_pool_arithmetic():
    trades = [
        buy(date(2026, 1, 1), "BTC", "0.13579", "25000"),
        buy(date(2026, 2, 1), "BTC", "0.24680", "31000"),
        sell(date(2026, 7, 1), "BTC", "0.30000", "45000"),
    ]
    r = match_disposals(trades)
    pool = r.pools["BTC"]

    assert approx(pool.quantity, "0.08259", tol="0.0000001")
    assert pool.cost > 0
    assert r.disposals[0].gain != 0


# ---------------------------------------------------------------------------
# Tax-year reporting
# ---------------------------------------------------------------------------


def test_tax_year_boundary_falls_on_5_and_6_april():
    trades = [
        buy(date(2025, 1, 1), "G", 200, "1.00"),
        sell(date(2026, 4, 5), "G", 100, "2.00"),   # 2025/26
        sell(date(2026, 4, 6), "G", 100, "2.00"),   # 2026/27
    ]
    r = match_disposals(trades)

    assert r.gains_for_tax_year(2025) == D("100")
    assert r.gains_for_tax_year(2026) == D("100")


def test_proceeds_trigger_is_reported_independently_of_gains():
    """Self Assessment is required if proceeds exceed £50,000, even with no gain."""
    trades = [
        buy(date(2026, 5, 1), "H", 10_000, "6.00"),
        sell(date(2026, 9, 1), "H", 10_000, "6.00"),  # £60,000 proceeds, nil gain
    ]
    r = match_disposals(trades)

    assert r.gains_for_tax_year(2026) == D("0")
    assert r.proceeds_for_tax_year(2026) == D("60000")


# ---------------------------------------------------------------------------
# Data integrity
# ---------------------------------------------------------------------------


def test_disposal_exceeding_holdings_warns_rather_than_crashing():
    trades = [
        buy(date(2026, 1, 1), "I", 100, "1.00"),
        sell(date(2026, 6, 1), "I", 150, "2.00"),
    ]
    r = match_disposals(trades)

    assert r.warnings
    assert "exceeds holdings" in r.warnings[0]
    assert MatchRule.UNMATCHED in r.disposals[0].rules_used


def test_rejects_nonsense_trades():
    with pytest.raises(ValueError):
        Trade(date(2026, 1, 1), "J", Side.BUY, D("0"), D("1"))
    with pytest.raises(ValueError):
        Trade(date(2026, 1, 1), "J", Side.BUY, D("1"), D("-1"))
    with pytest.raises(ValueError):
        Trade(date(2026, 1, 1), "J", Side.BUY, D("1"), D("1"), D("-1"))


def test_empty_input_is_handled():
    r = match_disposals([])
    assert r.disposals == []
    assert r.pools == {}


# ---------------------------------------------------------------------------
# The reason this module exists
# ---------------------------------------------------------------------------


def test_broker_pnl_and_hmrc_gain_diverge_for_a_repeatedly_traded_name():
    """A system re-entering the same name every few weeks over one tax year.

    On an average-cost basis a broker reports a realised loss on the middle
    round trip. HMRC matches nearly every disposal to the next repurchase,
    which defers those losses into later base cost instead.

    The point of the test is not the exact figure -- it is that the two
    numbers are not the same, and that almost nothing settles into the pool.
    """
    trades = [
        buy(date(2026, 5, 1), "BP.L", 1000, "4.00", "21"),   # incl. 0.5% SDRT
        sell(date(2026, 5, 20), "BP.L", 1000, "3.80", "1"),
        buy(date(2026, 6, 2), "BP.L", 1000, "3.90", "20.5"),
        sell(date(2026, 6, 25), "BP.L", 1000, "4.20", "1"),
        buy(date(2026, 7, 8), "BP.L", 1000, "4.10", "21.5"),
        sell(date(2026, 8, 1), "BP.L", 1000, "4.05", "1"),
    ]
    r = match_disposals(trades)

    assert len(r.disposals) == 3
    # The first two disposals are captured by the 30-day rule.
    assert r.disposals[0].rules_used == [MatchRule.THIRTY_DAY]
    assert r.disposals[1].rules_used == [MatchRule.THIRTY_DAY]
    # Only the last disposal reaches the pool, because nothing follows it.
    assert r.disposals[2].rules_used == [MatchRule.POOL]

    # Everything is closed out, so the pool is empty at year end.
    assert r.pools["BP.L"].quantity == D("0")

    # Total economic result, which HMRC and the broker DO agree on overall:
    # sum of proceeds minus sum of costs across all six trades.
    total_cost = D("4021") + D("3920.5") + D("4121.5")
    total_proceeds = D("3799") + D("4199") + D("4049")
    assert approx(r.total_gain(), str(total_proceeds - total_cost))

    # ...but it arrives in a different order and a different tax year than
    # the broker's statement implies. That is the whole problem.
    assert r.disposals[0].gain != D("-222")  # broker's view of trade 1
