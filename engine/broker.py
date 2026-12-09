"""
Broker interface, and a paper implementation that tells the truth.

The design rule from the brief: **one interface, two implementations.**
`PaperBroker` simulates fills with modelled slippage and full cost
accounting; the live broker places real orders. Identical calling code, so
the thing you validate is the thing you eventually run.

What makes paper trading lie
----------------------------
Most paper implementations fill at the mid price and charge nothing. Both
are wrong in the same direction, and together they manufacture an edge that
does not exist. This one:

* fills market buys at the **ask** and market sells at the **bid**, so you
  pay the spread the way you would live;
* charges the venue's real fee schedule through `CostModel`, taker rates on
  marketable orders and maker rates on resting ones;
* refuses orders that exceed available balance, and reserves balance
  against open limit orders the way an exchange does;
* records every fill, so a paper run produces a real tax position through
  `engine.taxlots`.

Going live is deliberately awkward
----------------------------------
Mode is explicit, and a live broker will not place an order unless you
passed `confirm_live_trading=True` when you built it. That flag exists to
be typed on purpose. It should never be set from a config file that a
deploy could flip.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Protocol

from engine.costs import CostModel, InstrumentClass
from engine.taxlots import Side as TaxSide
from engine.taxlots import Trade

__all__ = [
    "OrderSide",
    "OrderType",
    "OrderStatus",
    "TradingMode",
    "Quote",
    "Order",
    "Fill",
    "Balance",
    "PriceSource",
    "Broker",
    "PaperBroker",
    "InsufficientFunds",
    "LiveTradingNotArmed",
]

D = Decimal


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(str, Enum):
    OPEN = "OPEN"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class TradingMode(str, Enum):
    PAPER = "PAPER"
    LIVE = "LIVE"


class InsufficientFunds(Exception):
    """Order rejected: not enough available balance."""


class LiveTradingNotArmed(Exception):
    """A live broker was asked to trade without explicit confirmation."""


@dataclass(frozen=True, slots=True)
class Quote:
    pair: str
    bid: Decimal
    ask: Decimal
    timestamp: datetime

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self) -> Decimal:
        if self.mid == 0:
            return D("0")
        return ((self.ask - self.bid) / self.mid) * D("10000")


@dataclass(frozen=True, slots=True)
class Balance:
    currency: str
    available: Decimal
    reserved: Decimal = D("0")

    @property
    def total(self) -> Decimal:
        return self.available + self.reserved


@dataclass(frozen=True, slots=True)
class Fill:
    order_id: str
    pair: str
    side: OrderSide
    quantity: Decimal
    price: Decimal
    fee: Decimal
    timestamp: datetime
    is_maker: bool = False

    @property
    def gross(self) -> Decimal:
        return self.quantity * self.price

    def to_trade(self, asset: str | None = None) -> Trade:
        """Convert to a `taxlots.Trade`, so a paper run yields a tax position.

        `asset` defaults to the base currency of the pair -- BTC for
        BTC-GBP. Prices must already be in GBP for the tax engine to be
        meaningful; see the note in `engine.taxlots`.
        """
        base = asset or self.pair.split("-")[0].split("/")[0]
        return Trade(
            date=self.timestamp.date(),
            asset=base.upper(),
            side=TaxSide.BUY if self.side is OrderSide.BUY else TaxSide.SELL,
            quantity=self.quantity,
            price=self.price,
            fees=self.fee,
            ref=self.order_id,
        )


@dataclass(slots=True)
class Order:
    id: str
    pair: str
    side: OrderSide
    type: OrderType
    quantity: Decimal
    limit_price: Decimal | None = None
    status: OrderStatus = OrderStatus.OPEN
    filled_quantity: Decimal = D("0")
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    reject_reason: str | None = None

    @property
    def remaining(self) -> Decimal:
        return self.quantity - self.filled_quantity

    @property
    def is_open(self) -> bool:
        return self.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)


class PriceSource(Protocol):
    """Anything that can quote a pair. `RevolutXClient` satisfies this."""

    def get_quote(self, pair: str) -> Quote: ...


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------


class Broker(ABC):
    """What the rest of the system is allowed to know about execution."""

    mode: TradingMode

    @abstractmethod
    def get_quote(self, pair: str) -> Quote: ...

    @abstractmethod
    def get_balances(self) -> dict[str, Balance]: ...

    @abstractmethod
    def place_order(
        self,
        pair: str,
        side: OrderSide,
        quantity: Decimal,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Decimal | None = None,
        instrument_class: InstrumentClass | None = None,
    ) -> Order: ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> Order: ...

    @abstractmethod
    def get_open_orders(self) -> list[Order]: ...

    @abstractmethod
    def get_fills(self) -> list[Fill]: ...

    def tax_trades(self, asset_map: dict[str, str] | None = None) -> list[Trade]:
        """Every fill so far, as tax-engine trades."""
        mapping = asset_map or {}
        return [f.to_trade(mapping.get(f.pair)) for f in self.get_fills()]


# ---------------------------------------------------------------------------
# Paper
# ---------------------------------------------------------------------------


class PaperBroker(Broker):
    """Simulated execution against real quotes.

    Give it a `PriceSource` pointed at a live venue and it behaves like a
    conservative version of that venue: you cross the spread, you pay the
    fees, and you cannot spend money you do not have.
    """

    mode = TradingMode.PAPER

    def __init__(
        self,
        price_source: PriceSource,
        opening_balances: dict[str, Decimal] | None = None,
        cost_model: CostModel | None = None,
        instrument_class: InstrumentClass = InstrumentClass.CRYPTO,
        extra_slippage_bps: Decimal = D("2"),
    ) -> None:
        self.prices = price_source
        self.costs = cost_model or CostModel.revolut_x()
        self.instrument_class = instrument_class
        # Real fills are slightly worse than the top of book: the quote moves
        # between decision and arrival, and size walks the book. Two basis
        # points is a deliberately mild assumption -- raise it, never lower it.
        self.extra_slippage_bps = extra_slippage_bps

        self._balances: dict[str, Decimal] = {
            k.upper(): D(str(v)) for k, v in (opening_balances or {}).items()
        }
        self._reserved: dict[str, Decimal] = {}
        self._orders: dict[str, Order] = {}
        self._fills: list[Fill] = []
        self._ids = itertools.count(1)

    # -- helpers -------------------------------------------------------

    #: What a bare symbol is assumed to settle in. Crypto is quoted as a pair
    #: ("BTC/GBP"); a share or ETF is just a ticker ("MSFT", "ISF.L") and is
    #: bought with money, so the settlement currency is implied.
    settlement_currency: str = "GBP"

    def _split(self, pair: str) -> tuple[str, str]:
        for sep in ("-", "/", "_"):
            if sep in pair:
                base, quote = pair.split(sep, 1)
                return base.upper(), quote.upper()
        symbol = pair.strip().upper()
        if not symbol:
            raise ValueError("empty symbol")
        # A plain ticker. Treated as base=ticker, quote=settlement currency,
        # which is also what HMRC wants: the disposal is of MSFT, valued in
        # pounds. Rejecting these is what stopped shares being tradeable at
        # all, even though every other layer already handled them.
        return symbol, self.settlement_currency

    def _fee(
        self,
        notional: Decimal,
        is_maker: bool,
        instrument_class: InstrumentClass | None = None,
        is_purchase: bool = True,
        shares: Decimal | None = None,
    ) -> Decimal:
        """What the venue charges. Crypto and equities are charged differently.

        Crypto is a flat maker/taker percentage. A share or ETF pays broker
        commission, and a UK main-market purchase also pays 0.5% stamp duty
        and possibly the PTM levy -- which is the single largest cost in the
        whole system and must not be quietly skipped just because the paper
        broker began life crypto-only.
        """
        cls = instrument_class or self.instrument_class
        if cls is InstrumentClass.CRYPTO:
            rate = (
                self.costs.crypto_maker_rate if is_maker
                else self.costs.crypto_taker_rate
            )
            return notional * rate

        fee = self.costs.commission(notional, cls, shares=shares)
        fee += self.costs.stamp_duty(notional, cls, is_purchase=is_purchase)
        fee += self.costs.levy(notional, cls)
        return fee

    def _available(self, currency: str) -> Decimal:
        return self._balances.get(currency.upper(), D("0")) - self._reserved.get(
            currency.upper(), D("0")
        )

    def _credit(self, currency: str, amount: Decimal) -> None:
        c = currency.upper()
        self._balances[c] = self._balances.get(c, D("0")) + amount

    def _reserve(self, currency: str, amount: Decimal) -> None:
        c = currency.upper()
        self._reserved[c] = self._reserved.get(c, D("0")) + amount

    def _release(self, currency: str, amount: Decimal) -> None:
        c = currency.upper()
        self._reserved[c] = max(D("0"), self._reserved.get(c, D("0")) - amount)

    # -- Broker --------------------------------------------------------

    def get_quote(self, pair: str) -> Quote:
        return self.prices.get_quote(pair)

    def get_balances(self) -> dict[str, Balance]:
        currencies = set(self._balances) | set(self._reserved)
        return {
            c: Balance(
                currency=c,
                available=self._available(c),
                reserved=self._reserved.get(c, D("0")),
            )
            for c in sorted(currencies)
        }

    def place_order(
        self,
        pair: str,
        side: OrderSide,
        quantity: Decimal,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Decimal | None = None,
        instrument_class: InstrumentClass | None = None,
    ) -> Order:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if order_type is OrderType.LIMIT and limit_price is None:
            raise ValueError("limit orders need a limit_price")
        cls = instrument_class or self.instrument_class

        base, quote_ccy = self._split(pair)
        order = Order(
            id=f"paper-{next(self._ids)}",
            pair=pair,
            side=side,
            type=order_type,
            quantity=quantity,
            limit_price=limit_price,
        )
        self._orders[order.id] = order

        if order_type is OrderType.MARKET:
            self._fill_market(order, base, quote_ccy, cls)
        else:
            self._rest_limit(order, base, quote_ccy, cls)
        return order

    def _fill_market(self, order: Order, base: str, quote_ccy: str,
                     cls: InstrumentClass | None = None) -> None:
        q = self.get_quote(order.pair)
        slip = self.extra_slippage_bps / D("10000")

        # Cross the spread, then add slippage in the direction that hurts.
        price = q.ask * (1 + slip) if order.side is OrderSide.BUY else q.bid * (1 - slip)
        notional = order.quantity * price
        fee = self._fee(
            notional, is_maker=False, instrument_class=cls,
            is_purchase=order.side is OrderSide.BUY, shares=order.quantity,
        )

        if order.side is OrderSide.BUY:
            needed = notional + fee
            if self._available(quote_ccy) < needed:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"need {needed:.2f} {quote_ccy}, have "
                    f"{self._available(quote_ccy):.2f}"
                )
                raise InsufficientFunds(order.reject_reason)
            self._credit(quote_ccy, -needed)
            self._credit(base, order.quantity)
        else:
            if self._available(base) < order.quantity:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"need {order.quantity} {base}, have {self._available(base)}"
                )
                raise InsufficientFunds(order.reject_reason)
            self._credit(base, -order.quantity)
            self._credit(quote_ccy, notional - fee)

        order.filled_quantity = order.quantity
        order.status = OrderStatus.FILLED
        self._fills.append(
            Fill(
                order_id=order.id,
                pair=order.pair,
                side=order.side,
                quantity=order.quantity,
                price=price,
                fee=fee,
                timestamp=datetime.now(timezone.utc),
                is_maker=False,
            )
        )

    def _rest_limit(self, order: Order, base: str, quote_ccy: str,
                    cls: InstrumentClass | None = None) -> None:
        assert order.limit_price is not None
        if order.side is OrderSide.BUY:
            notional = order.quantity * order.limit_price
            needed = notional + self._fee(
                notional, is_maker=True, instrument_class=cls,
                is_purchase=True, shares=order.quantity)
            if self._available(quote_ccy) < needed:
                order.status = OrderStatus.REJECTED
                order.reject_reason = f"insufficient {quote_ccy} to reserve"
                raise InsufficientFunds(order.reject_reason)
            self._reserve(quote_ccy, needed)
        else:
            if self._available(base) < order.quantity:
                order.status = OrderStatus.REJECTED
                order.reject_reason = f"insufficient {base} to reserve"
                raise InsufficientFunds(order.reject_reason)
            self._reserve(base, order.quantity)

    def poll(self) -> list[Fill]:
        """Fill any resting limit orders the market has crossed.

        Call this on each tick. Resting orders earn the maker fee, which on
        Revolut X is zero -- so limit orders are genuinely cheaper there, not
        just marginally so.
        """
        new_fills: list[Fill] = []
        for order in list(self._orders.values()):
            if not order.is_open or order.type is not OrderType.LIMIT:
                continue
            assert order.limit_price is not None

            q = self.get_quote(order.pair)
            base, quote_ccy = self._split(order.pair)

            crossed = (
                order.side is OrderSide.BUY and q.ask <= order.limit_price
            ) or (order.side is OrderSide.SELL and q.bid >= order.limit_price)
            if not crossed:
                continue

            price = order.limit_price
            notional = order.remaining * price
            fee = self._fee(notional, is_maker=True)

            if order.side is OrderSide.BUY:
                self._release(quote_ccy, notional + fee)
                self._credit(quote_ccy, -(notional + fee))
                self._credit(base, order.remaining)
            else:
                self._release(base, order.remaining)
                self._credit(base, -order.remaining)
                self._credit(quote_ccy, notional - fee)

            fill = Fill(
                order_id=order.id,
                pair=order.pair,
                side=order.side,
                quantity=order.remaining,
                price=price,
                fee=fee,
                timestamp=datetime.now(timezone.utc),
                is_maker=True,
            )
            order.filled_quantity = order.quantity
            order.status = OrderStatus.FILLED
            self._fills.append(fill)
            new_fills.append(fill)
        return new_fills

    def cancel_order(self, order_id: str) -> Order:
        order = self._orders.get(order_id)
        if order is None:
            raise KeyError(f"unknown order {order_id!r}")
        if not order.is_open:
            return order

        if order.type is OrderType.LIMIT and order.limit_price is not None:
            base, quote_ccy = self._split(order.pair)
            if order.side is OrderSide.BUY:
                notional = order.remaining * order.limit_price
                self._release(quote_ccy, notional + self._fee(notional, True))
            else:
                self._release(base, order.remaining)

        order.status = OrderStatus.CANCELLED
        return order

    def get_open_orders(self) -> list[Order]:
        return [o for o in self._orders.values() if o.is_open]

    def get_fills(self) -> list[Fill]:
        return list(self._fills)

    # -- reporting -----------------------------------------------------

    def equity(self, valuation_currency: str = "GBP") -> Decimal:
        """Mark the book to market in one currency."""
        total = D("0")
        for currency, balance in self.get_balances().items():
            if balance.total == 0:
                continue
            if currency == valuation_currency.upper():
                total += balance.total
                continue
            try:
                q = self.get_quote(f"{currency}-{valuation_currency.upper()}")
            except Exception:
                continue  # unpriceable holding; excluded rather than guessed
            total += balance.total * q.bid
        return total

    def total_fees(self) -> Decimal:
        return sum((f.fee for f in self._fills), D("0"))
