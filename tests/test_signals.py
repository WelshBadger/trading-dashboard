"""Tests for the price history store and the signal engine.

The load-bearing test is `test_engine_refuses_to_advise_without_enough_history`.
An engine that produces confident recommendations from four days of data is
worse than no engine, because it looks authoritative while being noise.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.history import PriceHistory  # noqa: E402
from engine.signals import (  # noqa: E402
    Action,
    Direction,
    SignalEngine,
    MIN_DAYS_FOR_MOMENTUM,
)

D = Decimal


@pytest.fixture
def db(tmp_path) -> PriceHistory:
    return PriceHistory(tmp_path / "test.db")


def seed(history: PriceHistory, pair: str, days: int, start: float,
         end: float, spread_bps: float = 10.0, every_hours: int = 6) -> None:
    """Write a straight-line price path ending now."""
    import sqlite3
    now = datetime.now(timezone.utc)
    points = max(2, int(days * 24 / every_hours))
    rows = []
    for i in range(points + 1):
        frac = i / points
        mid = start + (end - start) * frac
        half = mid * spread_bps / 20000
        ts = (now - timedelta(days=days) + timedelta(hours=every_hours * i))
        rows.append((pair, ts.isoformat(timespec="seconds"),
                     mid - half, mid + half, 1000.0))
    with sqlite3.connect(history.path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO observations (pair, ts, bid, ask, volume_24h) "
            "VALUES (?, ?, ?, ?, ?)", rows)


# ---------------------------------------------------------------------------
# History store
# ---------------------------------------------------------------------------


def test_empty_history_reports_nothing(db):
    c = db.coverage()
    assert c["observations"] == 0
    assert c["days"] == 0.0
    assert db.pairs() == []


def test_recording_and_reading_back(db):
    db.record([("BTC/GBP", D("50000"), D("50100"), 1e6)])
    latest = db.latest("BTC/GBP")

    assert latest is not None
    assert latest.bid == D("50000")
    assert latest.ask == D("50100")
    assert latest.mid == D("50050")
    assert db.pairs() == ["BTC/GBP"]


def test_bid_and_ask_are_stored_separately(db):
    """Collapsing to a mid would let a backtest trade at the midpoint."""
    db.record([("BTC/GBP", D("100"), D("110"), None)])
    c = db.latest("BTC/GBP")
    assert c.bid != c.ask
    assert c.mid == D("105")


def test_duplicate_timestamps_are_ignored_not_duplicated(db):
    db.record([("BTC/GBP", D("1"), D("2"), None)])
    db.record([("BTC/GBP", D("3"), D("4"), None)])   # same second
    assert db.coverage()["observations"] == 1


def test_price_at_or_before_finds_the_right_point(db):
    seed(db, "BTC/GBP", days=30, start=100, end=200)
    now = datetime.now(timezone.utc)

    recent = db.price_at_or_before("BTC/GBP", now)
    old = db.price_at_or_before("BTC/GBP", now - timedelta(days=25))

    assert recent is not None and old is not None
    assert old.mid < recent.mid          # price was rising
    assert old.ts <= now - timedelta(days=25)


def test_price_before_any_observation_is_none(db):
    seed(db, "BTC/GBP", days=5, start=100, end=110)
    assert db.price_at_or_before(
        "BTC/GBP", datetime.now(timezone.utc) - timedelta(days=90)) is None


def test_days_of_history_is_measured_not_guessed(db):
    seed(db, "BTC/GBP", days=20, start=100, end=100)
    assert 19.5 < db.days_of("BTC/GBP") < 20.5
    assert db.days_of("NOPE/GBP") == 0.0


def test_pruning_drops_only_old_rows(db):
    seed(db, "BTC/GBP", days=40, start=100, end=100, every_hours=24)
    before = db.coverage()["observations"]
    db.prune(keep_days=20)
    after = db.coverage()["observations"]
    assert 0 < after < before


# ---------------------------------------------------------------------------
# The engine refuses to guess
# ---------------------------------------------------------------------------


def test_engine_refuses_to_advise_without_enough_history(db):
    """Four days of data must not produce a recommendation."""
    seed(db, "BTC/GBP", days=4, start=50000, end=60000)   # a big move
    engine = SignalEngine(db)

    v = engine.assess("BTC/GBP", D("59950"), D("60050"))

    assert v.action is Action.NEED_DATA
    assert not v.actionable
    assert "of 14 days" in v.reason
    assert v.days_needed == pytest.approx(10, abs=0.6)


def test_no_history_at_all_says_so(db):
    engine = SignalEngine(db)
    v = engine.assess("BTC/GBP", D("50000"), D("50100"))
    assert v.action is Action.NEED_DATA
    assert v.days_of_history == 0.0


def test_days_needed_falls_as_history_accumulates(db):
    seed(db, "A/GBP", days=3, start=100, end=100)
    seed(db, "B/GBP", days=11, start=100, end=100)
    engine = SignalEngine(db)

    a = engine.assess("A/GBP", D("99"), D("101"))
    b = engine.assess("B/GBP", D("99"), D("101"))

    assert a.days_needed > b.days_needed
    assert b.action is Action.NEED_DATA


# ---------------------------------------------------------------------------
# The cost gate
# ---------------------------------------------------------------------------


def test_a_small_move_is_rejected_as_not_worth_the_costs(db):
    """Enough history, real momentum, but the move does not pay for itself."""
    seed(db, "BTC/GBP", days=40, start=50000, end=50050)   # +10bp over 40 days
    engine = SignalEngine(db)

    v = engine.assess("BTC/GBP", D("50025"), D("50075"))

    assert v.action is Action.NO_TRADE
    assert not v.actionable
    assert "would not have paid for itself" in v.reason
    assert v.signals and v.signals[0].direction is Direction.UP


def test_a_large_upward_move_becomes_a_buy(db):
    seed(db, "BTC/GBP", days=40, start=40000, end=56000)   # +40% move
    engine = SignalEngine(db)

    v = engine.assess("BTC/GBP", D("55990"), D("56010"))

    assert v.action is Action.BUY
    assert v.actionable
    assert v.signals[0].direction is Direction.UP
    assert v.signals[0].magnitude_bps > v.hurdle_bps


def test_a_large_downward_move_becomes_a_sell(db):
    seed(db, "BTC/GBP", days=40, start=56000, end=40000)
    engine = SignalEngine(db)

    v = engine.assess("BTC/GBP", D("39990"), D("40010"))

    assert v.action is Action.SELL
    assert v.signals[0].direction is Direction.DOWN


def test_a_wide_spread_raises_the_hurdle_and_kills_the_trade(db):
    """The same move, two pairs. Liquidity decides, not the signal."""
    seed(db, "TIGHT/GBP", days=40, start=100, end=103)   # +3%
    seed(db, "WIDE/GBP", days=40, start=100, end=103)    # identical move
    engine = SignalEngine(db)

    tight = engine.assess("TIGHT/GBP", D("102.99"), D("103.01"))    # ~2bp spread
    wide = engine.assess("WIDE/GBP", D("100.5"), D("105.5"))        # ~485bp spread

    assert wide.hurdle_bps > tight.hurdle_bps * 10
    assert tight.action is Action.BUY
    assert wide.action is Action.NO_TRADE


# ---------------------------------------------------------------------------
# The measured hit rate is a fact, not a forecast
# ---------------------------------------------------------------------------


def test_hit_rate_is_measured_from_recorded_windows(db):
    seed(db, "BTC/GBP", days=60, start=40000, end=56000)
    engine = SignalEngine(db)

    v = engine.assess("BTC/GBP", D("55990"), D("56010"))

    assert v.hit_rate is not None
    assert 0.0 <= v.hit_rate <= 1.0
    assert v.samples > 0


def test_hit_rate_is_none_when_there_is_nothing_to_measure(db):
    engine = SignalEngine(db)
    rate, samples = engine._hit_rate("NOTHING/GBP", D("50"))
    assert rate is None
    assert samples == 0


def test_a_flat_market_almost_never_clears_the_hurdle(db):
    """A pair that barely moves should show a low measured hit rate."""
    seed(db, "FLAT/GBP", days=60, start=100, end=100.05)
    engine = SignalEngine(db)
    rate, samples = engine._hit_rate("FLAT/GBP", D("100"))   # 100bp hurdle

    assert samples > 0
    assert rate == pytest.approx(0.0, abs=0.05)


# ---------------------------------------------------------------------------
# Ranking and summary
# ---------------------------------------------------------------------------


def test_actionable_pairs_sort_above_the_rest(db):
    seed(db, "MOVER/GBP", days=40, start=100, end=140)
    seed(db, "STILL/GBP", days=40, start=100, end=100.1)
    seed(db, "NEW/GBP", days=2, start=100, end=150)
    engine = SignalEngine(db)

    verdicts = engine.assess_all({
        "STILL/GBP": (D("100.09"), D("100.11")),
        "NEW/GBP": (D("149.9"), D("150.1")),
        "MOVER/GBP": (D("139.9"), D("140.1")),
    })

    assert [v.pair for v in verdicts][0] == "MOVER/GBP"
    assert verdicts[0].action is Action.BUY
    assert verdicts[-1].action is Action.NEED_DATA


def test_summary_counts_what_is_actually_actionable(db):
    seed(db, "MOVER/GBP", days=40, start=100, end=140)
    seed(db, "STILL/GBP", days=40, start=100, end=100.1)
    seed(db, "NEW/GBP", days=1, start=100, end=100)
    engine = SignalEngine(db)

    verdicts = engine.assess_all({
        "MOVER/GBP": (D("139.9"), D("140.1")),
        "STILL/GBP": (D("100.09"), D("100.11")),
        "NEW/GBP": (D("99.9"), D("100.1")),
    })
    s = engine.summary(verdicts)

    assert s["assessed"] == 3
    assert s["actionable"] == 1
    assert s["collecting"] == 1
    assert s["min_days"] == MIN_DAYS_FOR_MOMENTUM


def test_verdicts_serialise_for_the_dashboard(db):
    seed(db, "BTC/GBP", days=40, start=100, end=140)
    engine = SignalEngine(db)
    payload = engine.assess("BTC/GBP", D("139.9"), D("140.1")).to_dict()

    assert payload["action"] == "BUY"
    assert isinstance(payload["cost_bps"], float)
    assert payload["signals"][0]["direction"] == "UP"
    import json
    json.dumps(payload)   # must be JSON-safe


# ---------------------------------------------------------------------------
# The honesty property
# ---------------------------------------------------------------------------


def test_most_pairs_in_a_quiet_market_produce_no_trade(db):
    """The default output must be 'nothing', not a recommendation."""
    for i in range(10):
        seed(db, f"P{i}/GBP", days=40, start=100, end=100 + i * 0.05)
    engine = SignalEngine(db)

    verdicts = engine.assess_all({
        f"P{i}/GBP": (D(str(100 + i * 0.05 - 0.02)), D(str(100 + i * 0.05 + 0.02)))
        for i in range(10)
    })

    actionable = [v for v in verdicts if v.actionable]
    assert len(actionable) == 0, "a quiet market must produce no recommendations"


# ---------------------------------------------------------------------------
# Asset class, not just crypto
# ---------------------------------------------------------------------------


def test_the_same_move_is_tradeable_in_a_us_share_and_not_a_uk_one(db):
    """Stamp duty, not signal quality, decides this one.

    Identical 1.5% moves, identical tight spreads. The UK main-market share
    pays 50bp of stamp duty before anything else happens; the US share pays
    none. That difference alone flips the verdict.
    """
    from engine.costs import InstrumentClass

    seed(db, "SHEL.L", days=40, start=100, end=101.5)
    seed(db, "AAPL", days=40, start=100, end=101.5)
    engine = SignalEngine(db)

    uk = engine.assess("SHEL.L", D("101.49"), D("101.51"),
                       InstrumentClass.UK_MAIN, trade_value=D("2000"))
    us = engine.assess("AAPL", D("101.49"), D("101.51"),
                       InstrumentClass.US_EQUITY, trade_value=D("2000"))

    # The gap should be roughly the 50bp of stamp duty, and nothing else of
    # substance: same spread, same trade size, same move.
    assert (uk.cost_bps - us.cost_bps) > D("45")
    assert us.action is Action.BUY
    assert uk.action is Action.NO_TRADE


def test_an_lse_etf_is_far_cheaper_than_an_lse_share(db):
    """UCITS ETFs are stamp-duty exempt AND liquid — the real escape hatch."""
    from engine.costs import InstrumentClass

    seed(db, "ISF.L", days=40, start=100, end=101.5)
    seed(db, "SHEL.L", days=40, start=100, end=101.5)
    engine = SignalEngine(db)

    etf = engine.assess("ISF.L", D("101.49"), D("101.51"),
                        InstrumentClass.UK_ETF, trade_value=D("2000"))
    share = engine.assess("SHEL.L", D("101.49"), D("101.51"),
                          InstrumentClass.UK_MAIN, trade_value=D("2000"))

    # ~12bp against ~62bp. The whole difference is stamp duty.
    assert etf.cost_bps < share.cost_bps / 4
    assert etf.action is Action.BUY
    assert share.action is Action.NO_TRADE


def test_assess_all_costs_each_instrument_as_what_it_is(db):
    from engine.instruments import Universe

    for sym in ("AAPL", "SHEL.L", "ISF.L", "BTC/GBP"):
        seed(db, sym, days=40, start=100, end=102)

    universe = Universe()
    lookup = {i.symbol: i for i in universe}
    engine = SignalEngine(db)

    verdicts = engine.assess_all(
        {s: (D("101.99"), D("102.01")) for s in ("AAPL", "SHEL.L", "ISF.L", "BTC/GBP")},
        instruments=lookup,
        trade_value=D("2000"),
    )
    by_symbol = {v.pair: v for v in verdicts}

    assert by_symbol["SHEL.L"].instrument_class == "uk_main"
    assert by_symbol["AAPL"].instrument_class == "us_equity"
    assert by_symbol["ISF.L"].instrument_class == "uk_etf"
    assert by_symbol["BTC/GBP"].instrument_class == "crypto"
    # Stamp duty makes the UK share the most expensive of the four, and the
    # US share the cheapest. Getting this ordering backwards is exactly the
    # bug the fixed commission fallback was causing.
    assert by_symbol["SHEL.L"].cost_bps == max(v.cost_bps for v in verdicts)
    assert by_symbol["AAPL"].cost_bps == min(v.cost_bps for v in verdicts)
    assert (by_symbol["ISF.L"].cost_bps
            < by_symbol["SHEL.L"].cost_bps)


# ---------------------------------------------------------------------------
# The universe
# ---------------------------------------------------------------------------


def test_default_universe_spans_all_four_asset_classes():
    from engine.instruments import Universe

    counts = Universe().classes()
    assert counts.get("uk_main", 0) > 0
    assert counts.get("uk_etf", 0) > 0
    assert counts.get("us_equity", 0) > 0
    assert counts.get("crypto", 0) > 0


def test_universe_round_trips_through_a_file(tmp_path):
    from engine.instruments import Universe

    path = tmp_path / "universe.json"
    original = Universe()
    original.save(path)
    reloaded = Universe.load(path)

    assert len(reloaded) == len(original)
    assert {i.symbol for i in reloaded} == {i.symbol for i in original}


def test_missing_universe_file_is_created_from_the_default(tmp_path):
    from engine.instruments import Universe

    path = tmp_path / "new.json"
    assert not path.exists()
    universe = Universe.load(path)
    assert path.exists()
    assert len(universe) > 0


def test_a_corrupt_universe_file_falls_back_rather_than_crashing(tmp_path):
    from engine.instruments import Universe

    path = tmp_path / "bad.json"
    path.write_text("{ this is not json")
    universe = Universe.load(path)
    assert len(universe) > 0          # fell back to the default
    assert path.read_text().startswith("{ this")   # did not clobber the file


def test_instrument_base_is_what_you_end_up_holding():
    from engine.instruments import Universe

    universe = Universe()
    assert universe.get("BTC/GBP").base == "BTC"
    assert universe.get("AAPL").base == "AAPL"
    assert universe.get("SHEL.L").base == "SHEL.L"


def test_disabled_instruments_are_excluded():
    from engine.costs import InstrumentClass
    from engine.instruments import Instrument, Universe

    universe = Universe([
        Instrument("ON", "On", InstrumentClass.US_EQUITY, "yahoo"),
        Instrument("OFF", "Off", InstrumentClass.US_EQUITY, "yahoo", enabled=False),
    ])
    assert [i.symbol for i in universe.active()] == ["ON"]
