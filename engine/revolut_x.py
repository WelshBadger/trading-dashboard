"""
Revolut X REST client and broker adapter.

Revolut X is the one venue you already hold an account on, its terms
explicitly permit automated and AI-driven trading, and its fee schedule is
0% maker / 0.09% taker flat -- roughly nine times cheaper on the taker side
than Kraken's base tier. That combination makes it the sensible place to
get the pipeline running end to end while the IBKR account is outstanding.

What it is not: it is crypto spot only. No equities, no ETFs, no shorting,
no leverage. And Revolut X sits under an FCA money-laundering registration
rather than investment authorisation, so there is **no FSCS protection** on
anything held there.

=========================================================================
STATE OF VERIFICATION -- probed against the live API 16 Sep 2026
=========================================================================
RESOLVED. The public market-data path is `/1.0/public/tickers` (plural).
It returns **every** pair in one response under a `data` key; the `symbol`
query parameter is ignored. That is convenient rather than annoying: with
no WebSocket in the documented retail API, one call now serves the whole
universe instead of one call per pair.

RESOLVED. Symbols are **slash-separated** -- `BTC/GBP`, not `BTC-GBP`.
`normalise_pair` accepts either spelling from callers and sends the venue
what it wants.

STILL OPEN. The exact canonical string that gets signed. Every
authenticated path returned 401 when probed without credentials, which
tells us nothing either way. `_canonical_request` implements the common
convention (timestamp + method + path + body). If a real key comes back
401, that function is the one-line fix.

STILL OPEN. The order book paths all returned 401 unauthenticated, so
they may need a key or may be spelled differently. Not fatal -- the ticker
carries bid and ask, which is all `PaperBroker` needs.

Docs: https://developer.revolut.com/docs/x-api/revolut-x-crypto-exchange-rest-api
=========================================================================
"""

from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from engine.broker import (
    Balance,
    Broker,
    Fill,
    LiveTradingNotArmed,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Quote,
    TradingMode,
)

__all__ = [
    "normalise_pair",
    "RevolutXClient",
    "RevolutXBroker",
    "RevolutXError",
    "RateLimiter",
    "BASE_URL",
]

D = Decimal

BASE_URL = "https://revx.revolut.com/api"

# --- VERIFY these paths against the live reference ------------------------
PATH_BALANCES = "/1.0/balances"
PATH_ORDERS = "/1.0/orders"
PATH_ORDERS_ACTIVE = "/1.0/orders/active"
PATH_ORDERS_HISTORICAL = "/1.0/orders/historical"
PATH_TICKERS = "/1.0/public/tickers"      # confirmed live, returns all pairs
PATH_ORDERBOOK = "/1.0/public/orderbook"  # VERIFY -- 401 unauthenticated
PATH_CANDLES = "/1.0/public/candles"      # VERIFY -- not yet probed

HEADER_API_KEY = "X-API-Key"        # VERIFY
HEADER_TIMESTAMP = "X-Timestamp"    # VERIFY
HEADER_SIGNATURE = "X-Signature"    # VERIFY
# -------------------------------------------------------------------------


def normalise_pair(pair: str) -> str:
    """Accept BTC-GBP, BTC/GBP or btc_gbp; return the venue spelling BTC/GBP."""
    cleaned = pair.strip().upper()
    for sep in ("-", "_"):
        cleaned = cleaned.replace(sep, "/")
    if "/" not in cleaned:
        raise ValueError(
            f"cannot parse pair {pair!r}; expected e.g. 'BTC/GBP' or 'BTC-GBP'"
        )
    base, _, quote = cleaned.partition("/")
    return f"{base}/{quote}"


class RevolutXError(Exception):
    """An error returned by the Revolut X API."""

    def __init__(self, status: int, body: str, url: str = "") -> None:
        self.status = status
        self.body = body
        self.url = url
        super().__init__(f"HTTP {status} from {url}: {body[:400]}")


class RateLimiter:
    """Token bucket, because Revolut can suspend keys for over-polling.

    Their terms reserve the right to cut API access on detecting "excessive
    request volumes, looping behaviors, or any activity that threatens
    stability". There is also no WebSocket in the documented retail API, so
    anything live is polled -- which makes a limiter load-bearing rather
    than decorative. The defaults here are deliberately conservative.
    """

    def __init__(self, rate_per_second: float = 1.0, burst: int = 5) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate must be positive")
        self.rate = rate_per_second
        self.burst = float(burst)
        self._tokens = float(burst)
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> None:
        """Block until `tokens` are available."""
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(
                    self.burst, self._tokens + (now - self._last) * self.rate
                )
                self._last = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                deficit = tokens - self._tokens
                wait = deficit / self.rate
            time.sleep(min(wait, 5.0))


class RevolutXClient:
    """Thin REST client. Public endpoints work without credentials.

    Construct without a key for market data only -- which is all
    `PaperBroker` needs::

        client = RevolutXClient()
        client.get_quote("BTC-GBP")
    """

    def __init__(
        self,
        api_key: str | None = None,
        private_key_pem: bytes | str | None = None,
        base_url: str = BASE_URL,
        timeout: float = 15.0,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.limiter = limiter or RateLimiter()
        self._signer = None
        self._ticker_cache: dict[str, dict] = {}
        self._ticker_cache_at = 0.0

        if private_key_pem is not None:
            self._signer = self._load_key(private_key_pem)

    # -- auth ----------------------------------------------------------

    @staticmethod
    def _load_key(pem: bytes | str):
        try:
            from cryptography.hazmat.primitives import serialization
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Signing requires the 'cryptography' package: pip install cryptography"
            ) from exc

        data = pem.encode() if isinstance(pem, str) else pem
        key = serialization.load_pem_private_key(data, password=None)
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("Revolut X requires an Ed25519 private key")
        return key

    @staticmethod
    def _canonical_request(timestamp_ms: int, method: str, path: str, body: str) -> str:
        """The string that gets signed.

        VERIFY against the docs -- see the module docstring. If signatures
        come back rejected, change this and nothing else.
        """
        return f"{timestamp_ms}{method.upper()}{path}{body}"

    def _sign(self, timestamp_ms: int, method: str, path: str, body: str) -> str:
        if self._signer is None:
            raise RuntimeError(
                "No private key loaded; this client can only reach public endpoints"
            )
        message = self._canonical_request(timestamp_ms, method, path, body).encode()
        return base64.b64encode(self._signer.sign(message)).decode()

    @property
    def can_authenticate(self) -> bool:
        return self.api_key is not None and self._signer is not None

    # -- transport -----------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        authenticated: bool = False,
        cost: float = 1.0,
    ) -> Any:
        self.limiter.acquire(cost)

        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        full_path = f"{path}{query}"
        url = f"{self.base_url}{full_path}"
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""

        headers = {"Accept": "application/json", "User-Agent": "trading-engine/0.1"}
        if payload:
            headers["Content-Type"] = "application/json"

        if authenticated:
            if not self.can_authenticate:
                raise RuntimeError(
                    "This endpoint needs credentials. Construct RevolutXClient "
                    "with api_key and private_key_pem."
                )
            ts = int(time.time() * 1000)
            headers[HEADER_API_KEY] = self.api_key  # type: ignore[assignment]
            headers[HEADER_TIMESTAMP] = str(ts)
            headers[HEADER_SIGNATURE] = self._sign(ts, method, full_path, payload)

        req = urllib.request.Request(
            url, data=payload.encode() if payload else None,
            headers=headers, method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode()
        except urllib.error.HTTPError as exc:
            raise RevolutXError(exc.code, exc.read().decode(errors="replace"), url)
        except urllib.error.URLError as exc:
            raise RevolutXError(0, f"network error: {exc.reason}", url)

        return json.loads(raw) if raw.strip() else None

    # -- public market data --------------------------------------------

    def get_all_tickers(self, max_age_seconds: float = 2.0) -> dict[str, dict]:
        """Every pair the venue quotes, keyed by symbol.

        One request covers the whole universe, so this is cached briefly and
        `get_quote` reads from it. Polling fifty pairs costs one call rather
        than fifty -- which matters, because there is no WebSocket and
        Revolut suspends keys for excessive request volumes.
        """
        now = time.monotonic()
        if self._ticker_cache and (now - self._ticker_cache_at) < max_age_seconds:
            return self._ticker_cache

        payload = self._request("GET", PATH_TICKERS)
        rows = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise RevolutXError(0, f"unexpected tickers payload: {type(rows)}")

        self._ticker_cache = {
            str(r["symbol"]).upper(): r for r in rows if r.get("symbol")
        }
        self._ticker_cache_at = now
        return self._ticker_cache

    def get_quote(self, pair: str) -> Quote:
        """Top of book for one pair. Satisfies the `PriceSource` protocol."""
        symbol = normalise_pair(pair)
        tickers = self.get_all_tickers()
        row = tickers.get(symbol)
        if row is None:
            available = ", ".join(sorted(tickers)[:8])
            raise RevolutXError(
                404,
                f"{symbol} not quoted by Revolut X. "
                f"{len(tickers)} pairs available, e.g. {available}",
            )
        return Quote(
            pair=pair,
            bid=D(str(row["bid"])),
            ask=D(str(row["ask"])),
            timestamp=datetime.now(timezone.utc),
        )

    def get_order_book(self, pair: str, depth: int = 10) -> dict[str, Any]:
        return self._request(
            "GET", PATH_ORDERBOOK,
            params={"symbol": normalise_pair(pair), "depth": depth},
        )

    def get_candles(
        self, pair: str, interval: str = "1h", limit: int = 100
    ) -> list[dict[str, Any]]:
        # Candle requests cost tokens in proportion to the count returned.
        return self._request(
            "GET", PATH_CANDLES,
            params={
                "symbol": normalise_pair(pair), "interval": interval, "limit": limit,
            },
            cost=min(5.0, max(1.0, limit / 100)),
        )

    # -- authenticated --------------------------------------------------

    def get_balances(self) -> list[dict[str, Any]]:
        return self._request("GET", PATH_BALANCES, authenticated=True)

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", PATH_ORDERS, body=payload, authenticated=True)

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        return self._request(
            "DELETE", f"{PATH_ORDERS}/{order_id}", authenticated=True
        )

    def get_active_orders(self) -> list[dict[str, Any]]:
        return self._request("GET", PATH_ORDERS_ACTIVE, authenticated=True)

    def get_historical_orders(self) -> list[dict[str, Any]]:
        return self._request("GET", PATH_ORDERS_HISTORICAL, authenticated=True)


# ---------------------------------------------------------------------------
# Broker adapter
# ---------------------------------------------------------------------------


_STATUS_MAP = {
    "NEW": OrderStatus.OPEN,
    "OPEN": OrderStatus.OPEN,
    "ACTIVE": OrderStatus.OPEN,
    "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
    "FILLED": OrderStatus.FILLED,
    "CANCELLED": OrderStatus.CANCELLED,
    "CANCELED": OrderStatus.CANCELLED,
    "REJECTED": OrderStatus.REJECTED,
    "EXPIRED": OrderStatus.CANCELLED,
}


class RevolutXBroker(Broker):
    """Live execution on Revolut X.

    Placing an order requires **both** `mode=TradingMode.LIVE` and
    `confirm_live_trading=True`. The second flag exists to be typed
    deliberately by a person; it should never come from a config file or an
    environment variable that a deploy could flip.

    Constructed in PAPER mode this object still reads balances and orders,
    which is useful for reconciliation, but refuses to place anything.
    """

    def __init__(
        self,
        client: RevolutXClient,
        mode: TradingMode = TradingMode.PAPER,
        confirm_live_trading: bool = False,
    ) -> None:
        self.client = client
        self.mode = mode
        self._armed = bool(confirm_live_trading)

        if mode is TradingMode.LIVE and not self._armed:
            raise LiveTradingNotArmed(
                "Refusing to build a LIVE broker without confirm_live_trading=True. "
                "This is real money on a venue with no FSCS protection."
            )
        if mode is TradingMode.LIVE and not client.can_authenticate:
            raise RuntimeError("LIVE mode needs an api_key and private_key_pem")

    # -- guard ---------------------------------------------------------

    def _require_live(self) -> None:
        if self.mode is not TradingMode.LIVE or not self._armed:
            raise LiveTradingNotArmed(
                "This broker is not armed for live trading. Use PaperBroker to "
                "simulate, or construct RevolutXBroker with mode=TradingMode.LIVE "
                "and confirm_live_trading=True."
            )

    # -- Broker --------------------------------------------------------

    def get_quote(self, pair: str) -> Quote:
        return self.client.get_quote(pair)

    def get_balances(self) -> dict[str, Balance]:
        out: dict[str, Balance] = {}
        for row in self.client.get_balances() or []:
            currency = str(row.get("currency", row.get("asset", ""))).upper()
            if not currency:
                continue
            out[currency] = Balance(
                currency=currency,
                available=D(str(row.get("available", "0"))),
                reserved=D(str(row.get("reserved", "0"))),
            )
        return out

    def place_order(
        self,
        pair: str,
        side: OrderSide,
        quantity: Decimal,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Decimal | None = None,
    ) -> Order:
        self._require_live()
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if order_type is OrderType.LIMIT and limit_price is None:
            raise ValueError("limit orders need a limit_price")

        payload: dict[str, Any] = {
            "symbol": normalise_pair(pair),
            "side": side.value,
            "type": order_type.value,
            "quantity": str(quantity),
        }
        if limit_price is not None:
            payload["price"] = str(limit_price)

        return self._to_order(self.client.place_order(payload), pair, side, quantity)

    def cancel_order(self, order_id: str) -> Order:
        self._require_live()
        raw = self.client.cancel_order(order_id)
        return self._to_order(raw or {"id": order_id, "status": "CANCELLED"})

    def get_open_orders(self) -> list[Order]:
        return [self._to_order(r) for r in (self.client.get_active_orders() or [])]

    def get_fills(self) -> list[Fill]:
        fills: list[Fill] = []
        for row in self.client.get_historical_orders() or []:
            filled = D(str(row.get("filled_quantity", row.get("quantity", "0"))))
            if filled <= 0:
                continue
            fills.append(
                Fill(
                    order_id=str(row.get("id", row.get("venue_order_id", ""))),
                    pair=str(row.get("symbol", "")),
                    side=OrderSide(str(row.get("side", "BUY")).upper()),
                    quantity=filled,
                    price=D(str(row.get("average_price", row.get("price", "0")))),
                    fee=D(str(row.get("fee", "0"))),
                    timestamp=_parse_time(row.get("updated_at") or row.get("created_at")),
                )
            )
        return fills

    # -- mapping -------------------------------------------------------

    @staticmethod
    def _to_order(
        raw: dict[str, Any],
        pair: str = "",
        side: OrderSide | None = None,
        quantity: Decimal | None = None,
    ) -> Order:
        raw = raw or {}
        status_raw = str(raw.get("status", "OPEN")).upper()
        return Order(
            id=str(raw.get("id", raw.get("venue_order_id", ""))),
            pair=str(raw.get("symbol", pair)),
            side=OrderSide(str(raw.get("side", side.value if side else "BUY")).upper()),
            type=OrderType(str(raw.get("type", "MARKET")).upper()),
            quantity=D(str(raw.get("quantity", quantity if quantity is not None else 0))),
            limit_price=(D(str(raw["price"])) if raw.get("price") else None),
            status=_STATUS_MAP.get(status_raw, OrderStatus.OPEN),
            filled_quantity=D(str(raw.get("filled_quantity", "0"))),
        )


def _parse_time(value: Any) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, (int, float)):
        # Milliseconds if it looks too large to be seconds.
        seconds = value / 1000 if value > 1e11 else value
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)
