"""Tests for the broker layer.

The load-bearing tests here are the ones that check paper trading does not
flatter itself: fills cross the spread, fees are charged, and you cannot
spend money you do not have. A paper broker that fills at the mid for free
invents an edge that will not survive contact with a real venue.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.broker import (  # noqa: E402
    Broker,
    InsufficientFunds,
    LiveTradingNotArmed,
    OrderSide,
    OrderStatus,
    OrderType,
    PaperBroker,
    Quote,
    TradingMode,
)
from engine.costs import CostModel, InstrumentClass  # noqa: E402
from engine.revolut_x import RateLimiter, RevolutXBroker, RevolutXClient  # noqa: E402
from engine.taxlots import match_disposals  # noqa: E402

D = Decimal


class FakePrices:
    """A price source you can move by hand."""

    def __init__(self, bid="50000", ask="50100"):
        self.bid = D(bid)
        self.ask = D(ask)
        self.calls = 0

    def set(self, bid, ask):
        self.bid, self.ask = D(str(bid)), D(str(ask))

    def get_quote(self, pair: str) -> Quote:
        self.calls += 1
        return Quote(pair, self.bid, self.ask, datetime.now(timezone.utc))


@pytest.fixture
def prices() -> FakePrices:
    return FakePrices()


@pytest.fixture
def broker(prices) -> PaperBroker:
    return PaperBroker(prices, {"GBP": D("10000")}, cost_model=CostModel.revolut_x())


# ---------------------------------------------------------------------------
# Paper fills must not flatter themselves
# ---------------------------------------------------------------------------


def test_market_buy_pays_the_ask_not_the_mid(broker, prices):
    """Filling at the mid is the single most common backtest lie."""
    prices.set(50000, 50100)
    broker.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))

    fill = broker.get_fills()[0]
    assert fill.price > D("50100"), "should be at or worse than the ask"
    assert fill.price > D("50050"), "must not fill at the mid"


def test_market_sell_receives_the_bid_not_the_mid(broker, prices):
    broker._credit("BTC", D("1"))
    prices.set(50000, 50100)
    broker.place_order("BTC-GBP", OrderSide.SELL, D("0.1"))

    fill = broker.get_fills()[0]
    assert fill.price < D("50000")
    assert fill.price < D("50050")


def test_a_round_trip_loses_money_on_an_unchanged_market(broker, prices):
    """Buy and immediately sell with no price move: you must be down.

    Anything else means the spread or the fees are missing.
    """
    prices.set(50000, 50100)
    start = broker.get_balances()["GBP"].total

    broker.place_order("BTC-GBP", OrderSide.BUY, D("0.05"))
    broker.place_order("BTC-GBP", OrderSide.SELL, D("0.05"))

    end = broker.get_balances()["GBP"].total
    assert end < start
    assert broker.total_fees() > 0


def test_taker_fees_are_charged_at_the_venue_rate(broker, prices):
    prices.set(50000, 50100)
    broker.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))

    fill = broker.get_fills()[0]
    expected = fill.gross * CostModel.revolut_x().crypto_taker_rate
    assert fill.fee == pytest.approx(expected)
    assert fill.is_maker is False


def test_kraken_fees_are_far_heavier_than_revolut_x(prices):
    """Same trade, two venues -- the arithmetic that made Revolut X worth using."""
    rev = PaperBroker(prices, {"GBP": D("10000")}, cost_model=CostModel.revolut_x())
    kra = PaperBroker(prices, {"GBP": D("10000")}, cost_model=CostModel.kraken())

    rev.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))
    kra.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))

    assert kra.total_fees() > rev.total_fees() * 5


# ---------------------------------------------------------------------------
# Balances behave like an exchange
# ---------------------------------------------------------------------------


def test_cannot_buy_more_than_the_balance_allows(broker, prices):
    prices.set(50000, 50100)
    with pytest.raises(InsufficientFunds):
        broker.place_order("BTC-GBP", OrderSide.BUY, D("10"))  # ~£500k
    assert broker.get_fills() == []


def test_cannot_sell_what_you_do_not_hold(broker):
    with pytest.raises(InsufficientFunds):
        broker.place_order("BTC-GBP", OrderSide.SELL, D("1"))


def test_buying_credits_the_base_and_debits_the_quote(broker, prices):
    prices.set(50000, 50100)
    broker.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))

    balances = broker.get_balances()
    assert balances["BTC"].total == D("0.1")
    assert balances["GBP"].total < D("10000")


def test_open_limit_orders_reserve_balance(broker, prices):
    prices.set(50000, 50100)
    broker.place_order(
        "BTC-GBP", OrderSide.BUY, D("0.1"), OrderType.LIMIT, D("45000")
    )

    gbp = broker.get_balances()["GBP"]
    assert gbp.reserved > 0
    assert gbp.available < gbp.total
    assert len(broker.get_open_orders()) == 1


def test_cancelling_releases_the_reservation(broker, prices):
    prices.set(50000, 50100)
    order = broker.place_order(
        "BTC-GBP", OrderSide.BUY, D("0.1"), OrderType.LIMIT, D("45000")
    )
    before = broker.get_balances()["GBP"].available

    broker.cancel_order(order.id)

    assert broker.get_balances()["GBP"].available > before
    assert broker.get_open_orders() == []
    assert broker._orders[order.id].status is OrderStatus.CANCELLED


# ---------------------------------------------------------------------------
# Limit orders
# ---------------------------------------------------------------------------


def test_limit_order_does_not_fill_until_the_market_crosses(broker, prices):
    prices.set(50000, 50100)
    broker.place_order(
        "BTC-GBP", OrderSide.BUY, D("0.1"), OrderType.LIMIT, D("45000")
    )

    assert broker.poll() == []
    prices.set(44900, 44950)
    fills = broker.poll()

    assert len(fills) == 1
    assert fills[0].price == D("45000")
    assert broker.get_open_orders() == []


def test_resting_orders_earn_the_maker_rate(broker, prices):
    """On Revolut X the maker rate is zero, so limit orders are genuinely free."""
    prices.set(50000, 50100)
    broker.place_order(
        "BTC-GBP", OrderSide.BUY, D("0.1"), OrderType.LIMIT, D("45000")
    )
    prices.set(44900, 44950)
    fill = broker.poll()[0]

    assert fill.is_maker is True
    assert fill.fee == D("0")


def test_limit_orders_require_a_price(broker):
    with pytest.raises(ValueError):
        broker.place_order("BTC-GBP", OrderSide.BUY, D("0.1"), OrderType.LIMIT)


def test_rejects_nonpositive_quantity(broker):
    with pytest.raises(ValueError):
        broker.place_order("BTC-GBP", OrderSide.BUY, D("0"))


def test_empty_symbol_is_rejected(broker):
    with pytest.raises(ValueError):
        broker.place_order("   ", OrderSide.BUY, D("0.1"))


def test_a_bare_ticker_settles_in_gbp(broker):
    """Contract change, deliberate.

    A symbol with no separator used to raise, because the broker began life
    crypto-only and assumed every symbol was BASE/QUOTE. That assumption made
    every share and ETF untradeable -- clicking MSFT in the dashboard died
    with "cannot parse pair 'MSFT'" -- even though the cost model, the tax
    engine and the signal engine all handled equities already.

    A bare ticker is now read as base=ticker, quote=GBP, which is also the
    shape HMRC wants: a disposal of MSFT, valued in pounds.
    """
    assert broker._split("MSFT") == ("MSFT", "GBP")
    # A hyphenated share ticker is the trap: BRK-B must not become BRK/B.
    # That is why the dashboard resolves symbols through the universe rather
    # than by looking for a separator.
    assert broker._split("BTC-GBP") == ("BTC", "GBP")


# ---------------------------------------------------------------------------
# Equities cost what equities cost
# ---------------------------------------------------------------------------


def _fixed_price_source(symbol: str, bid: str, ask: str):
    class Source:
        def get_quote(self, pair):
            return Quote(pair=symbol, bid=D(bid), ask=D(ask),
                         timestamp=datetime.now(timezone.utc))
    return Source()


def test_buying_a_uk_share_pays_stamp_duty():
    """0.5% SDRT is the largest single cost in the system. It must be charged.

    The paper broker used to apply the crypto taker rate to everything, so a
    UK share purchase would have been charged 0.09% instead of 0.59% -- a
    six-fold understatement of the cost that decides whether UK shares are
    worth trading at all.
    """
    src = _fixed_price_source("HSBA.L", "10.00", "10.00")
    b = PaperBroker(src, {"GBP": D("100000")}, cost_model=CostModel())

    b.place_order("HSBA.L", OrderSide.BUY, D("1000"),
                  instrument_class=InstrumentClass.UK_MAIN)
    fill = b.get_fills()[-1]

    stamp = fill.gross * D("0.005")
    assert fill.fee > stamp, "fee must include stamp duty plus commission"
    # And nothing like the crypto rate, which would be 0.09%.
    assert fill.fee > fill.gross * D("0.004")


def test_selling_a_uk_share_pays_no_stamp_duty():
    """SDRT is charged on purchases only.

    Sized at ~£1,000 deliberately, to sit below the £10,000 PTM levy
    threshold on both legs. At £10,000 the buy attracts the £1.50 levy and
    the sell doesn't, so the difference between the two fees stops being
    stamp duty alone -- which is a real property of the cost model, and was
    my error in an earlier version of this test rather than the engine's.
    """
    src = _fixed_price_source("HSBA.L", "10.00", "10.00")
    b = PaperBroker(src, {"GBP": D("100000")}, cost_model=CostModel())

    b.place_order("HSBA.L", OrderSide.BUY, D("100"),
                  instrument_class=InstrumentClass.UK_MAIN)
    buy_fee = b.get_fills()[-1].fee
    b.place_order("HSBA.L", OrderSide.SELL, D("100"),
                  instrument_class=InstrumentClass.UK_MAIN)
    sell = b.get_fills()[-1]

    assert sell.fee < buy_fee
    assert buy_fee - sell.fee == pytest.approx(sell.gross * D("0.005"), rel=D("0.01"))


def test_the_ptm_levy_shows_up_on_a_large_uk_purchase():
    """Above £10,000 the levy applies, and only to the buy."""
    src = _fixed_price_source("HSBA.L", "10.00", "10.00")
    b = PaperBroker(src, {"GBP": D("100000")}, cost_model=CostModel())

    b.place_order("HSBA.L", OrderSide.BUY, D("1000"),
                  instrument_class=InstrumentClass.UK_MAIN)
    buy = b.get_fills()[-1]

    stamp = buy.gross * D("0.005")
    commission = buy.gross * D("0.0005")
    assert buy.fee == pytest.approx(stamp + commission + D("1.50"), rel=D("0.01"))


def test_a_us_share_is_much_cheaper_than_a_uk_one():
    """The ordering that drives every instrument choice in the system."""
    src = _fixed_price_source("X", "100.00", "100.00")
    fees = {}
    for cls in (InstrumentClass.US_EQUITY, InstrumentClass.UK_ETF,
                InstrumentClass.UK_MAIN):
        b = PaperBroker(src, {"GBP": D("100000")}, cost_model=CostModel())
        b.place_order("X", OrderSide.BUY, D("20"), instrument_class=cls)
        fees[cls] = b.get_fills()[-1].fee

    assert fees[InstrumentClass.US_EQUITY] < fees[InstrumentClass.UK_ETF]
    assert fees[InstrumentClass.UK_ETF] < fees[InstrumentClass.UK_MAIN]


def test_equity_fills_still_reach_the_tax_engine_under_the_right_asset():
    src = _fixed_price_source("MSFT", "400.00", "400.00")
    b = PaperBroker(src, {"GBP": D("100000")}, cost_model=CostModel())
    b.place_order("MSFT", OrderSide.BUY, D("10"),
                  instrument_class=InstrumentClass.US_EQUITY)

    trades = b.tax_trades()
    assert [t.asset for t in trades] == ["MSFT"]


# ---------------------------------------------------------------------------
# The loop closes: paper fills produce a real tax position
# ---------------------------------------------------------------------------


def test_paper_fills_feed_the_tax_engine(broker, prices):
    """A paper run should yield an HMRC-basis gain without any manual re-entry."""
    prices.set(50000, 50100)
    broker.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))    # ~£5,011
    prices.set(60000, 60100)
    broker.place_order("BTC-GBP", OrderSide.SELL, D("0.05"))

    trades = broker.tax_trades()
    assert len(trades) == 2
    assert {t.asset for t in trades} == {"BTC"}

    result = match_disposals(trades)
    assert len(result.disposals) == 1
    assert result.disposals[0].gain > 0          # bought at 50k, sold at 60k
    assert result.pools["BTC"].quantity == D("0.05")


def test_equity_marks_the_book_to_market(broker, prices):
    prices.set(50000, 50100)
    broker.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))

    at_cost = broker.equity("GBP")
    prices.set(60000, 60100)
    after_rally = broker.equity("GBP")

    assert after_rally > at_cost


# ---------------------------------------------------------------------------
# Live trading is deliberately awkward to reach
# ---------------------------------------------------------------------------


def test_live_mode_refuses_to_construct_without_explicit_confirmation():
    client = RevolutXClient(api_key="k", private_key_pem=_test_key())
    with pytest.raises(LiveTradingNotArmed):
        RevolutXBroker(client, mode=TradingMode.LIVE)


def test_paper_mode_broker_refuses_to_place_orders():
    client = RevolutXClient()
    broker = RevolutXBroker(client, mode=TradingMode.PAPER)
    with pytest.raises(LiveTradingNotArmed):
        broker.place_order("BTC-GBP", OrderSide.BUY, D("0.1"))


def test_live_mode_requires_credentials():
    client = RevolutXClient()  # no key
    with pytest.raises(RuntimeError):
        RevolutXBroker(client, mode=TradingMode.LIVE, confirm_live_trading=True)


def test_both_implementations_satisfy_the_same_interface(prices):
    paper = PaperBroker(prices, {"GBP": D("100")})
    live = RevolutXBroker(RevolutXClient(), mode=TradingMode.PAPER)

    assert isinstance(paper, Broker)
    assert isinstance(live, Broker)
    for method in (
        "get_quote", "get_balances", "place_order",
        "cancel_order", "get_open_orders", "get_fills",
    ):
        assert callable(getattr(paper, method))
        assert callable(getattr(live, method))


# ---------------------------------------------------------------------------
# Client mechanics
# ---------------------------------------------------------------------------


def _test_key() -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return Ed25519PrivateKey.generate().private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def test_signing_produces_a_verifiable_signature():
    import base64

    pem = _test_key()
    client = RevolutXClient(api_key="key", private_key_pem=pem)
    sig = client._sign(1_700_000_000_000, "GET", "/1.0/balances", "")

    from cryptography.hazmat.primitives import serialization

    private = serialization.load_pem_private_key(pem, password=None)
    message = client._canonical_request(
        1_700_000_000_000, "GET", "/1.0/balances", ""
    ).encode()
    private.public_key().verify(base64.b64decode(sig), message)  # raises if bad


def test_client_without_a_key_cannot_authenticate():
    client = RevolutXClient()
    assert client.can_authenticate is False
    with pytest.raises(RuntimeError):
        client._sign(1, "GET", "/x", "")


def test_non_ed25519_keys_are_rejected():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    rsa_pem = rsa.generate_private_key(
        public_exponent=65537, key_size=2048
    ).private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    with pytest.raises(ValueError):
        RevolutXClient(api_key="k", private_key_pem=rsa_pem)


def test_rate_limiter_throttles_sustained_bursts():
    import time

    limiter = RateLimiter(rate_per_second=20.0, burst=2)
    start = time.monotonic()
    for _ in range(6):
        limiter.acquire()
    elapsed = time.monotonic() - start

    # Two free from the burst, four more at 20/sec = at least ~0.2s.
    assert elapsed >= 0.15


def test_rate_limiter_rejects_a_nonsense_rate():
    with pytest.raises(ValueError):
        RateLimiter(rate_per_second=0)


# ---------------------------------------------------------------------------
# Pair spelling and the whole-universe ticker cache
# (confirmed against the live API 16 Sep 2026)
# ---------------------------------------------------------------------------


def test_normalise_pair_accepts_either_spelling():
    from engine.revolut_x import normalise_pair

    for given in ("BTC-GBP", "BTC/GBP", "btc_gbp", "  btc-gbp  "):
        assert normalise_pair(given) == "BTC/GBP"


def test_normalise_pair_rejects_a_pair_with_no_separator():
    from engine.revolut_x import normalise_pair

    with pytest.raises(ValueError):
        normalise_pair("BTCGBP")


class FakeTransport(RevolutXClient):
    """A client whose HTTP layer returns a canned tickers payload.

    The shape mirrors what the live endpoint actually returned when probed:
    a `data` list of rows, symbols slash-separated.
    """

    def __init__(self):
        super().__init__()
        self.requests = 0

    def _request(self, method, path, params=None, body=None,
                 authenticated=False, cost=1.0):
        self.requests += 1
        return {
            "data": [
                {"symbol": "T/USD", "bid": "0.0043041", "ask": "0.0043662"},
                {"symbol": "BTC/GBP", "bid": "50000", "ask": "50100"},
                {"symbol": "ETH/GBP", "bid": "2400", "ask": "2404"},
            ]
        }


def test_get_quote_reads_from_the_whole_universe_response():
    client = FakeTransport()
    quote = client.get_quote("BTC-GBP")       # hyphen in, slash on the wire

    assert quote.bid == D("50000")
    assert quote.ask == D("50100")


def test_one_request_serves_many_pairs():
    """The symbol filter is ignored server-side, so all pairs arrive together.

    Polling fifty pairs must not cost fifty calls -- there is no WebSocket
    and Revolut suspends keys for excessive request volumes.
    """
    client = FakeTransport()
    client.get_quote("BTC-GBP")
    client.get_quote("ETH-GBP")
    client.get_quote("T-USD")

    assert client.requests == 1


def test_cache_expires_so_quotes_do_not_go_stale():
    client = FakeTransport()
    client.get_quote("BTC-GBP")
    client.get_all_tickers(max_age_seconds=0)   # force a refresh
    assert client.requests == 2


def test_unknown_pair_says_what_is_available():
    from engine.revolut_x import RevolutXError

    client = FakeTransport()
    with pytest.raises(RevolutXError) as exc:
        client.get_quote("DOGE-GBP")

    assert "DOGE/GBP" in str(exc.value)
    assert "BTC/GBP" in str(exc.value)          # names some real pairs


def test_paper_broker_works_with_slash_pairs(prices):
    broker = PaperBroker(prices, {"GBP": D("10000")})
    broker.place_order("BTC/GBP", OrderSide.BUY, D("0.05"))

    assert broker.get_balances()["BTC"].total == D("0.05")
