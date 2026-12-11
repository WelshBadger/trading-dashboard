#!/usr/bin/env python3
"""
The dashboard. Run it, and a page opens in your browser.

    python dashboard.py
    python dashboard.py --port 8080
    python dashboard.py --no-browser

What it shows
-------------
Live Revolut X prices, what each pair costs to trade, your paper portfolio,
and the HMRC view of every trade you've made. Everything updates itself.

Why it runs locally rather than on a website: your keys, your trade history
and your tax position are all on this machine, and there is no good reason
to push any of that to a server nobody else is using. When there is
something worth hosting, the same engine gets a hosted front end.

Nothing here can place a real order. The buy and sell buttons drive
`PaperBroker`, which has no connection to the live order endpoint.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

#: Where mutable data lives. Beside the code when running on your own machine,
#: but a hosted deploy replaces the whole filesystem on every push, so there it
#: must point at a mounted disk or the recorded price history is silently lost
#: each time -- the exact failure that leaves the signal engine permanently
#: stuck at "collecting data".
DATA_DIR = Path(os.environ.get("DASHBOARD_DATA_DIR") or ROOT)
DATA_DIR.mkdir(parents=True, exist_ok=True)

from engine.broker import InsufficientFunds, OrderSide, PaperBroker, Quote
from engine.costs import CostModel, InstrumentClass
from engine.history import PriceHistory
from engine.instruments import Universe
from engine.revolut_x import RevolutXClient, RevolutXError, normalise_pair
from engine.signals import SignalEngine
from engine.taxlots import Side, Trade, match_disposals

D = Decimal
STATE_FILE = DATA_DIR / "paper_state.json"
SPREADS_FILE = DATA_DIR / "spread_samples.csv"
PAGE = ROOT / "dashboard.html"

FEE_BPS = D("18")       # 0.09% taker, both sides
SLIPPAGE_BPS = D("4")   # the model's 2bp each way


#: The sign-in page. Deliberately self-contained -- no external fonts, no
#: scripts, nothing that can fail to load and leave you staring at a box that
#: won't submit. `autocomplete="current-password"` so password managers and
#: iOS offer to fill and save it, which the browser's own dialog never did.
LOGIN_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#0E1216">
<title>Sign in — Trading Dashboard</title>
<style>
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:flex;align-items:center;
  justify-content:center;padding:24px;background:#F1F3F5;color:#131820;
  font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,sans-serif}
@media (prefers-color-scheme:dark){
  body{background:#0E1216;color:#DFE5EA}
  .card{background:#161C22;border-color:#2A333C}
  input{background:#0E1216;color:#DFE5EA;border-color:#3A454F}
  .hint{color:#8493A1}
}
.card{width:100%;max-width:380px;background:#FBFCFD;border:1px solid #D4DBE1;
  border-radius:10px;padding:28px 26px}
h1{font-size:20px;margin:0 0 4px;letter-spacing:-.01em}
.sub{font-size:13.5px;color:#697787;margin:0 0 22px}
label{display:block;font-size:12px;letter-spacing:.08em;text-transform:uppercase;
  color:#697787;margin-bottom:7px}
input{width:100%;font-size:17px;padding:12px 13px;border:1px solid #BFC9D2;
  border-radius:6px;background:#fff}
input:focus{outline:2px solid #1D5C6B;outline-offset:1px;border-color:#1D5C6B}
button{width:100%;margin-top:14px;font-size:16px;font-weight:600;padding:12px;
  border:0;border-radius:6px;background:#1D5C6B;color:#fff;cursor:pointer}
button:hover{filter:brightness(1.1)}
.err{margin:0 0 18px;padding:11px 13px;border-radius:6px;background:#F3E1DF;
  color:#A8322C;font-size:14px}
@media (prefers-color-scheme:dark){.err{background:#3A1F1D;color:#E0766F}}
.hint{margin:0 0 18px;font-size:13.5px;color:#697787}
.foot{margin:18px 0 0;font-size:12.5px;color:#8493A1;text-align:center}
</style></head>
<body>
  <form class="card" method="post" action="/login">
    <h1>Trading Dashboard</h1>
    <p class="sub">Paper money only</p>
    <!--NOTE-->
    <label for="password">Password</label>
    <input id="password" name="password" type="password"
           autocomplete="current-password" autofocus
           autocapitalize="off" autocorrect="off" spellcheck="false">
    <button type="submit">Sign in</button>
    <p class="foot">Stays signed in on this device for 90 days.</p>
  </form>
</body></html>
"""


# ---------------------------------------------------------------------------
# Paper portfolio that survives a restart
# ---------------------------------------------------------------------------


class AnyInstrumentPrices:
    """Quotes whatever kind of thing you ask for.

    Crypto comes live from Revolut X. Shares and ETFs come from the most
    recent recorded observation, because there is no live equity feed here --
    the recorder writes one every 15 minutes and that is the best available
    truth. A quote older than `max_age` is refused rather than served stale,
    since filling against a price from this morning is exactly the kind of
    quiet lie the paper broker exists to avoid.
    """

    max_age = timedelta(hours=2)

    def __init__(self, client: RevolutXClient, universe: Universe,
                 history: PriceHistory) -> None:
        self.client = client
        self.universe = universe
        self.history = history

    def instrument_class(self, symbol: str) -> InstrumentClass:
        for inst in self.universe:
            if inst.symbol.upper() == symbol.upper():
                return inst.instrument_class
        return InstrumentClass.CRYPTO

    def allows_fractional(self, symbol: str) -> bool:
        """Can this be bought by monetary amount rather than whole units?

        Crypto always can. For shares and ETFs it is a fact about the venue,
        not about the asset: Revolut, Trading 212 and eToro all sell part
        shares of LSE-listed stock by money amount, while Saxo sells none and
        IBKR excludes ISAs. So it lives on the Instrument, defaulting to
        allowed, rather than being assumed either way here.
        """
        for inst in self.universe:
            if inst.symbol.upper() == symbol.upper():
                return bool(getattr(inst, "fractional", True))
        return True

    def canonical(self, symbol: str) -> str:
        """The symbol as the rest of the system spells it.

        Only crypto gets run through `normalise_pair`. Doing it to every
        symbol is what produced "cannot parse pair 'MSFT'" -- and deciding by
        whether the string contains a separator would have been worse still,
        because `BRK-B` is a share ticker with a hyphen in it and would have
        been mangled into `BRK/B`. The universe knows what each thing is, so
        ask it rather than guessing from the spelling.
        """
        symbol = symbol.strip()
        for inst in self.universe:
            if inst.symbol.upper() == symbol.upper():
                return inst.symbol
        return normalise_pair(symbol)

    def get_quote(self, pair: str) -> Quote:
        if self.instrument_class(pair) is InstrumentClass.CRYPTO:
            return self.client.get_quote(pair)

        latest = self.history.latest(pair)
        if latest is None:
            raise ValueError(
                f"No recorded price for {pair} yet. It is recorded every 15 "
                f"minutes — try again shortly."
            )
        age = datetime.now(timezone.utc) - latest.ts
        if age > self.max_age:
            raise ValueError(
                f"The last recorded price for {pair} is {age.total_seconds() / 3600:.1f} "
                f"hours old, which is too stale to trade against. Markets may be "
                f"closed, or the price feed may be down."
            )
        return Quote(pair=pair, bid=latest.bid, ask=latest.ask, timestamp=latest.ts)


class Portfolio:
    """A PaperBroker whose balances and fills persist to disk."""

    def __init__(self, client: RevolutXClient, universe: Universe,
                 history: PriceHistory) -> None:
        self.client = client
        self.prices = AnyInstrumentPrices(client, universe, history)
        self.lock = threading.Lock()
        self.broker = PaperBroker(
            self.prices, self._load_balances(), cost_model=CostModel.revolut_x()
        )
        self._restore_fills()

    # -- persistence ---------------------------------------------------

    def _load_balances(self) -> dict[str, Decimal]:
        if not STATE_FILE.exists():
            return {"GBP": D("1000")}
        try:
            saved = json.loads(STATE_FILE.read_text())
            return {k: D(str(v)) for k, v in saved.get("balances", {}).items()}
        except (json.JSONDecodeError, ValueError):
            return {"GBP": D("1000")}

    def _restore_fills(self) -> None:
        if not STATE_FILE.exists():
            return
        try:
            saved = json.loads(STATE_FILE.read_text())
        except json.JSONDecodeError:
            return
        # Fills are kept for the tax view; balances are already restored, so
        # replaying them would double-count. Store them alongside instead.
        self.history = saved.get("fills", [])

    def save(self) -> None:
        payload = {
            "balances": {
                c: str(b.total) for c, b in self.broker.get_balances().items()
            },
            "fills": self.history + [
                {
                    "order_id": f.order_id,
                    "pair": f.pair,
                    "side": f.side.value,
                    "quantity": str(f.quantity),
                    "price": str(f.price),
                    "fee": str(f.fee),
                    "timestamp": f.timestamp.isoformat(),
                }
                for f in self.broker.get_fills()
            ],
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        STATE_FILE.write_text(json.dumps(payload, indent=2))

    history: list = []

    # -- actions -------------------------------------------------------

    def trade(self, pair: str, side: str, notional: Decimal) -> dict:
        with self.lock:
            try:
                pair = self.prices.canonical(pair)
                cls = self.prices.instrument_class(pair)
                quote = self.broker.get_quote(pair)
            except ValueError as exc:
                # A missing or stale price, or an unrecognised symbol. These
                # are ordinary answers, not faults, so they get a plain
                # message rather than a raw "ValueError:" in the red box.
                return {"ok": False, "error": str(exc)}
            except RevolutXError as exc:
                return {"ok": False, "error": f"Revolut X unreachable: {exc}"}
            price = quote.ask if side.upper() == "BUY" else quote.bid
            if price <= 0:
                return {"ok": False, "error": f"No usable price for {pair}."}
            quantity = (notional / price).quantize(D("0.00000001"))
            # Most platforms a UK investor would use sell part-shares by
            # monetary amount, so fractional is the default. Whole units are
            # only forced where the instrument says so.
            if not self.prices.allows_fractional(pair):
                quantity = quantity.to_integral_value(rounding=ROUND_DOWN)
                if quantity <= 0:
                    return {
                        "ok": False,
                        "error": (
                            f"£{notional:,.2f} isn't enough for one whole share of "
                            f"{pair} at £{price:,.2f}, and this one is marked as "
                            f"whole-units-only. You'd need at least £{price:,.2f}."
                        ),
                    }
            if quantity <= 0:
                return {"ok": False, "error": "Amount too small to trade."}
            try:
                self.broker.place_order(
                    pair, OrderSide.BUY if side.upper() == "BUY" else OrderSide.SELL,
                    quantity, instrument_class=cls,
                )
            except InsufficientFunds as exc:
                return {"ok": False, "error": str(exc)}
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            self.save()
            fill = self.broker.get_fills()[-1]
            return {
                "ok": True,
                "side": side.upper(),
                "pair": pair,
                "quantity": str(fill.quantity),
                "price": float(fill.price),
                "fee": float(fill.fee),
            }

    def reset(self, balance: Decimal) -> None:
        with self.lock:
            self.history = []
            self.broker = PaperBroker(
                self.client, {"GBP": balance}, cost_model=CostModel.revolut_x()
            )
            self.save()

    # -- views ---------------------------------------------------------

    def all_fills(self) -> list[dict]:
        rows = list(self.history)
        for f in self.broker.get_fills():
            rows.append({
                "order_id": f.order_id, "pair": f.pair, "side": f.side.value,
                "quantity": str(f.quantity), "price": str(f.price),
                "fee": str(f.fee), "timestamp": f.timestamp.isoformat(),
            })
        return rows

    def snapshot(self) -> dict:
        with self.lock:
            balances = self.broker.get_balances()
            holdings = []
            equity = D("0")

            for currency, bal in sorted(balances.items()):
                if bal.total == 0:
                    continue
                if currency == "GBP":
                    value = bal.total
                    price = None
                else:
                    try:
                        price = self.broker.get_quote(f"{currency}/GBP").bid
                        value = bal.total * price
                    except Exception:
                        price, value = None, D("0")
                equity += value
                holdings.append({
                    "currency": currency,
                    "quantity": float(bal.total),
                    "price": float(price) if price is not None else None,
                    "value": float(value),
                })

            fills = self.all_fills()
            fees = sum(D(str(f["fee"])) for f in fills)
            return {
                "equity": float(equity),
                "holdings": holdings,
                "trade_count": len(fills),
                "total_fees": float(fees),
                "fills": list(reversed(fills))[:40],
            }

    def tax_view(self) -> dict:
        trades = []
        for f in self.all_fills():
            base = f["pair"].replace("-", "/").split("/")[0].upper()
            trades.append(Trade(
                date=datetime.fromisoformat(f["timestamp"]).date(),
                asset=base,
                side=Side.BUY if f["side"] == "BUY" else Side.SELL,
                quantity=D(str(f["quantity"])),
                price=D(str(f["price"])),
                fees=D(str(f["fee"])),
            ))
        if not trades:
            return {"disposals": [], "gain": 0.0, "proceeds": 0.0, "pools": []}

        result = match_disposals(trades)
        return {
            "gain": float(result.total_gain()),
            "proceeds": float(result.total_proceeds()),
            "disposals": [
                {
                    "date": d.date.isoformat(),
                    "asset": d.asset,
                    "quantity": float(d.quantity),
                    "proceeds": float(d.proceeds),
                    "cost": float(d.cost),
                    "gain": float(d.gain),
                    "rules": [r.value for r in d.rules_used],
                }
                for d in reversed(result.disposals)
            ][:25],
            "pools": [
                {
                    "asset": a, "quantity": float(p.quantity),
                    "cost": float(p.cost), "average": float(p.average_cost),
                }
                for a, p in sorted(result.pools.items()) if p.quantity > 0
            ],
            "warnings": result.warnings,
        }


# ---------------------------------------------------------------------------
# The recorder — runs itself, so there is nothing else to start
# ---------------------------------------------------------------------------


class Recorder(threading.Thread):
    """Writes prices to the history database while the dashboard is open.

    Signals need weeks of past prices. Rather than making that a separate
    thing to remember to run, it happens here: open the dashboard and it
    quietly collects. Close it and it stops, which is why the status panel
    shows how much has been gathered.
    """

    def __init__(self, universe: Universe, client: RevolutXClient,
                 history: PriceHistory, every_minutes: float = 15.0) -> None:
        super().__init__(daemon=True, name="recorder")
        self.universe = universe
        self.client = client
        self.history = history
        self.every = every_minutes * 60
        self.last_sweep: str | None = None
        self.last_count = 0
        self.sweeps = 0
        self.last_error: str | None = None
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def sweep_once(self) -> int:
        rows: list[tuple] = []

        # Crypto: one call covers every pair.
        crypto = [i.symbol for i in self.universe.by_source("revolutx")]
        if crypto:
            try:
                tickers = self.client.get_all_tickers(max_age_seconds=0)
                for sym in crypto:
                    row = tickers.get(sym.upper().replace("-", "/"))
                    if not row:
                        continue
                    try:
                        rows.append((sym, D(str(row["bid"])), D(str(row["ask"])),
                                     float(row.get("quote_volume_24h") or 0)))
                    except (KeyError, TypeError, ValueError):
                        continue
            except RevolutXError as exc:
                self.last_error = f"Revolut X: {exc}"

        # Shares and ETFs, if yfinance is available.
        equities = [i.symbol for i in self.universe.by_source("yahoo")]
        if equities:
            try:
                import yfinance as yf
                data = yf.Tickers(" ".join(equities))
                for sym in equities:
                    try:
                        info = data.tickers[sym].fast_info
                        price = info.get("lastPrice") or info.get("last_price")
                        if not price or price <= 0:
                            continue
                        px = D(str(price))
                        # Yahoo gives a last print, not a two-sided quote.
                        # Assume a spread rather than pretending we could
                        # trade at the last price.
                        half = px * D("0.0005")
                        rows.append((sym, px - half, px + half,
                                     float(info.get("lastVolume") or 0)))
                    except Exception:  # noqa: BLE001
                        continue
            except ImportError:
                pass
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"Yahoo: {type(exc).__name__}"

        if not rows:
            return 0
        written = self.history.record(rows)
        self.last_sweep = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.last_count = len(rows)
        self.sweeps += 1
        return written

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sweep_once()
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.every)

    def status(self) -> dict:
        cov = self.history.coverage()
        yf_available = True
        try:
            import yfinance  # noqa: F401
        except ImportError:
            yf_available = False
        return {
            "sweeps": self.sweeps,
            "last_sweep": self.last_sweep,
            "last_count": self.last_count,
            "last_error": self.last_error,
            "observations": cov["observations"],
            "days": round(cov["days"], 3),
            "pairs": cov["pairs"],
            "days_needed": max(0.0, round(14 - cov["days"], 2)),
            "equities_available": yf_available,
            "equities_watched": len(self.universe.by_source("yahoo")),
        }


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------


def market_view(client: RevolutXClient, universe: Universe,
                history: PriceHistory, trade_value: Decimal = D("500")) -> dict:
    """Every instrument being watched, whatever asset class it is.

    Crypto quotes come live from Revolut X. Shares and ETFs come from the
    most recent recorded price, since Yahoo is polled by the recorder rather
    than on every page refresh.
    """
    engine = SignalEngine(history)
    rows = []
    total_quoted = 0

    live: dict[str, tuple[Decimal, Decimal, dict]] = {}
    try:
        tickers = client.get_all_tickers(max_age_seconds=3.0)
        total_quoted = len(tickers)
        for inst in universe.by_source("revolutx"):
            row = tickers.get(inst.symbol.upper().replace("-", "/"))
            if row:
                try:
                    live[inst.symbol] = (D(str(row["bid"])), D(str(row["ask"])), row)
                except (KeyError, TypeError, ValueError):
                    continue
    except RevolutXError:
        pass

    for inst in universe.active():
        extra: dict = {}
        if inst.symbol in live:
            bid, ask, extra = live[inst.symbol]
            stale = False
        else:
            latest = history.latest(inst.symbol)
            if latest is None:
                continue
            bid, ask, stale = latest.bid, latest.ask, True

        if bid <= 0 or ask <= 0:
            continue
        mid = (bid + ask) / 2
        spread = (ask - bid) / mid * D("10000")
        round_trip = engine._round_trip_bps(
            bid, ask, inst.instrument_class, trade_value)

        rows.append({
            "symbol": inst.symbol,
            "name": inst.name,
            "instrument_class": inst.instrument_class.value,
            "bid": float(bid),
            "ask": float(ask),
            "stale": stale,
            "spread_bps": float(spread),
            "round_trip_bps": float(round_trip),
            "edge_needed_bps": float(round_trip * 2),
            # `price_change_24h` is an ABSOLUTE move in the quote currency, not a
            # percentage. Rendering it with a % sign showed BTC at "+504.04%"
            # on a day it moved 0.89%. Convert here, against the price 24h ago
            # (today's price minus the move), and name the field for its unit
            # so the mistake can't be made again downstream.
            "change_24h_pct": _pct_change(mid, _num(extra.get("price_change_24h"))),
            "volume_24h": _num(extra.get("quote_volume_24h")
                               or extra.get("volume_24h")),
        })

    rows.sort(key=lambda r: r["round_trip_bps"])
    return {
        "pairs": rows,
        "total_quoted": max(total_quoted, len(rows)),
        "watched": len(universe.active()),
        "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _num(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pct_change(price_now, absolute_move: float | None) -> float | None:
    """Turn an absolute 24h price move into a percentage.

    The exchange reports `price_change_24h` as a move in the quote currency,
    so BTC coming off a good day reads as `504.04` -- which is 0.89%, not
    504%. The base is the price 24 hours AGO, which is today's price minus
    the move; dividing by today's price instead quietly understates every
    rise and overstates every fall.
    """
    if absolute_move is None:
        return None
    try:
        prior = float(price_now) - absolute_move
    except (TypeError, ValueError):
        return None
    if prior <= 0:
        return None
    return absolute_move / prior * 100


def signals_view(universe: Universe, history: PriceHistory,
                 client: RevolutXClient, trade_value: Decimal) -> dict:
    """What, if anything, is worth trading — across every asset class."""
    engine = SignalEngine(history)
    lookup = {i.symbol: i for i in universe}

    quotes: dict[str, tuple[Decimal, Decimal]] = {}
    live_crypto: dict[str, tuple[Decimal, Decimal]] = {}
    try:
        tickers = client.get_all_tickers(max_age_seconds=5.0)
        for inst in universe.by_source("revolutx"):
            row = tickers.get(inst.symbol.upper().replace("-", "/"))
            if row:
                live_crypto[inst.symbol] = (D(str(row["bid"])), D(str(row["ask"])))
    except Exception:  # noqa: BLE001 — fall back to recorded prices
        pass

    for inst in universe.active():
        if inst.symbol in live_crypto:
            quotes[inst.symbol] = live_crypto[inst.symbol]
            continue
        latest = history.latest(inst.symbol)
        if latest:
            quotes[inst.symbol] = (latest.bid, latest.ask)

    if not quotes:
        return {"verdicts": [], "summary": {
            "actionable": 0, "assessed": 0, "collecting": 0,
            "history_days": 0, "observations": 0, "min_days": 14,
            "momentum_days": 21,
        }}

    verdicts = engine.assess_all(quotes, lookup, trade_value=trade_value)
    rows = []
    for v in verdicts:
        row = v.to_dict()
        inst = lookup.get(v.pair)
        row["name"] = inst.name if inst else v.pair
        rows.append(row)
    return {"verdicts": rows, "summary": engine.summary(verdicts)}


def spread_history() -> dict:
    """Summary of whatever measure_spreads.py has collected."""
    if not SPREADS_FILE.exists():
        return {"available": False}

    import csv
    import statistics

    by_symbol: dict[str, list[float]] = {}
    stamps: list[str] = []
    with SPREADS_FILE.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                by_symbol.setdefault(row["symbol"], []).append(
                    float(row["spread_bps"])
                )
                stamps.append(row["timestamp"])
            except (KeyError, ValueError):
                continue

    if not by_symbol:
        return {"available": False}

    def pct(values, p):
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int(round((len(ordered) - 1) * p)))]

    rows = [
        {
            "symbol": sym,
            "n": len(vals),
            "median": statistics.median(vals),
            "p90": pct(vals, 0.90),
            "worst": max(vals),
        }
        for sym, vals in by_symbol.items()
    ]
    rows.sort(key=lambda r: r["p90"])

    span = ""
    if len(stamps) > 1:
        try:
            first = datetime.fromisoformat(min(stamps))
            last = datetime.fromisoformat(max(stamps))
            hours = (last - first).total_seconds() / 3600
            span = (f"{hours * 60:.0f} minutes" if hours < 1
                    else f"{hours:.1f} hours" if hours < 48
                    else f"{hours / 24:.1f} days")
        except ValueError:
            pass

    return {
        "available": True,
        "rows": rows,
        "observations": sum(len(v) for v in by_symbol.values()),
        "span": span,
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    portfolio: Portfolio
    client: RevolutXClient
    universe: Universe
    history: PriceHistory
    recorder: "Recorder"

    #: The password every request must present, or None when running privately
    #: on this machine. `require_password()` is what decides which, and it
    #: refuses to leave this None on a public interface.
    password: str | None = None

    def log_message(self, *args) -> None:  # quieter console
        pass

    # -- authentication -------------------------------------------------
    #
    # A login PAGE with a session cookie, not HTTP Basic.
    #
    # Basic auth was the first attempt and it was the wrong choice for
    # something opened on a phone. The browser's own grey password box gives
    # no error when the password is wrong -- it just re-prompts or shows the
    # bare 401 body -- it caches a rejection for the whole origin so later
    # correct attempts are refused without even asking, it fights password
    # managers, and there is no way to log out. Hours were lost to a login
    # that was working perfectly and simply could not say so.
    #
    # This version: a real page, a real error message, and a signed cookie so
    # it asks once. Basic auth is still ACCEPTED (not offered) because curl
    # and scripted checks are much easier with it, and it costs nothing.

    #: How long a session lasts. Long, because this is a single-user private
    #: dashboard and being logged out on a phone is the thing we're fixing.
    SESSION_DAYS = 90
    COOKIE = "dash_session"

    def _session_secret(self) -> bytes:
        """Key for signing cookies, derived from the password.

        Derived rather than random so it survives a restart -- a random
        per-process key would log you out every deploy. Changing the password
        changes the key, which invalidates every existing session. That is
        the behaviour you want from a password change.
        """
        return hashlib.sha256(
            b"dashboard-session-v1:" + (self.password or "").encode("utf-8")
        ).digest()

    def _make_cookie(self) -> str:
        expires = int(time.time()) + self.SESSION_DAYS * 86400
        payload = str(expires).encode()
        sig = hmac.new(self._session_secret(), payload, hashlib.sha256).hexdigest()
        return f"{expires}.{sig}"

    def _cookie_valid(self, value: str) -> bool:
        expires, _, sig = value.partition(".")
        if not expires.isdigit() or not sig:
            return False
        expected = hmac.new(
            self._session_secret(), expires.encode(), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return False
        return int(expires) > time.time()

    def _authorised(self) -> bool:
        if self.password is None:
            return True

        # A valid session cookie.
        raw = self.headers.get("Cookie", "")
        for part in raw.split(";"):
            name, _, value = part.strip().partition("=")
            if name == self.COOKIE and value and self._cookie_valid(value):
                return True

        # Or HTTP Basic, still accepted for scripts and curl.
        header = self.headers.get("Authorization", "")
        if header.startswith("Basic "):
            try:
                decoded = base64.b64decode(header[6:], validate=True).decode(
                    "utf-8", errors="replace"
                )
            except ValueError:
                return False
            _, _, supplied = decoded.partition(":")
            # compare_digest, not ==, so a wrong password can't be guessed
            # one character at a time by timing the reply.
            return hmac.compare_digest(supplied, self.password)

        return False

    def _login_page(self, error: str = "") -> None:
        note = (
            f'<p class="err">{error}</p>' if error else
            '<p class="hint">This dashboard is private. It shows paper-money '
            'positions only.</p>'
        )
        body = LOGIN_HTML.replace("<!--NOTE-->", note).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # The real handlers are `_do_GET` / `_do_POST`. These two wrappers are
    # the only entry points the HTTP server knows about, so every route --
    # including any added later -- is behind the check by construction.
    def do_GET(self) -> None:
        path = urlparse(self.path).path

        # The host's health check runs unauthenticated. If it got a 401 it
        # would read the service as unhealthy and restart it forever, so this
        # one path is open -- and it deliberately returns nothing but "ok".
        if path == "/healthz":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/logout":
            self.send_response(303)
            self.send_header("Location", "/login")
            self.send_header(
                "Set-Cookie",
                f"{self.COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax",
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if path == "/login":
            if self._authorised():
                return self._redirect("/")
            return self._login_page()

        if not self._authorised():
            # A page gets sent to the login screen; an API call gets a 401,
            # because redirecting fetch() to HTML would just confuse it.
            if path.startswith("/api/"):
                return self._send({"error": "not signed in"}, 401)
            return self._redirect("/login")
        self._do_GET()

    def _redirect(self, where: str, cookie: str | None = None) -> None:
        self.send_response(303)
        self.send_header("Location", where)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        path = urlparse(self.path).path

        if path == "/login":
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(min(length, 4096)).decode(
                "utf-8", errors="replace"
            )
            supplied = parse_qs(raw).get("password", [""])[0]
            if self.password and hmac.compare_digest(supplied, self.password):
                secure = "" if self.headers.get("Host", "").startswith(
                    ("localhost", "127.0.0.1")) else " Secure;"
                return self._redirect(
                    "/",
                    f"{self.COOKIE}={self._make_cookie()}; Path=/; "
                    f"Max-Age={self.SESSION_DAYS * 86400}; HttpOnly;"
                    f"{secure} SameSite=Lax",
                )
            # Deliberately slow, and deliberately explicit. The whole point
            # of this rewrite is that a wrong password SAYS SO.
            time.sleep(0.5)
            return self._login_page("That password isn't right. Try again.")

        if not self._authorised():
            return self._send({"error": "not signed in"}, 401)
        self._do_POST()

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _do_GET(self) -> None:
        route = urlparse(self.path)
        try:
            if route.path in ("/", "/index.html"):
                html = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif route.path == "/api/market":
                self._send(market_view(
                    self.client, self.universe, self.history))
            elif route.path == "/api/portfolio":
                self._send(self.portfolio.snapshot())
            elif route.path == "/api/tax":
                self._send(self.portfolio.tax_view())
            elif route.path == "/api/signals":
                size = D(parse_qs(route.query).get("size", ["500"])[0])
                self._send(signals_view(
                    self.universe, self.history, self.client, size))
            elif route.path == "/api/status":
                self._send(self.recorder.status())
            elif route.path == "/api/spreads":
                self._send(spread_history())
            else:
                self._send({"error": "not found"}, 404)
        except RevolutXError as exc:
            self._send({"error": f"Revolut X unreachable: {exc}"}, 503)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _do_POST(self) -> None:
        route = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode() if length else ""
        try:
            body = json.loads(raw) if raw.strip().startswith("{") else dict(
                (k, v[0]) for k, v in parse_qs(raw).items()
            )
        except json.JSONDecodeError:
            body = {}

        try:
            if route.path == "/api/trade":
                pair = str(body.get("pair", "BTC/GBP")).strip()
                side = str(body.get("side", "BUY"))
                notional = D(str(body.get("notional", "100")))
                if notional <= 0:
                    self._send({"ok": False, "error": "Amount must be positive."})
                    return
                self._send(self.portfolio.trade(pair, side, notional))
            elif route.path == "/api/reset":
                self.portfolio.reset(D(str(body.get("balance", "1000"))))
                self._send({"ok": True})
            else:
                self._send({"error": "not found"}, 404)
        except RevolutXError as exc:
            self._send({"ok": False, "error": f"Revolut X unreachable: {exc}"})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def local_ip() -> str | None:
    """This machine's address on the home network.

    Opens a UDP socket towards a public address without sending anything,
    purely to discover which local interface would be used. No traffic
    leaves the machine.
    """
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.4)
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except Exception:  # noqa: BLE001
        return None


#: Where Tailscale keeps its command-line tool, per platform. Checked in order.
_TAILSCALE_PATHS = (
    "tailscale",                                            # already on PATH
    r"C:\Program Files\Tailscale\tailscale.exe",            # Windows default
    r"C:\Program Files (x86)\Tailscale\tailscale.exe",
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",  # macOS
    "/usr/bin/tailscale",
)


def tailscale_address() -> str | None:
    """The name this machine answers to over Tailscale, if it's running.

    Prefers the MagicDNS name (`gaming-pc.tailnet-name.ts.net`) because it's
    readable and stable; falls back to the 100.x address. Returns None when
    Tailscale isn't installed or isn't logged in, which is not an error —
    it just means we've nothing extra to offer.
    """
    import json
    import subprocess

    for exe in _TAILSCALE_PATHS:
        try:
            out = subprocess.run(
                [exe, "status", "--json"],
                capture_output=True, text=True, timeout=4,
                # Stops a console window flashing up on Windows.
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if out.returncode != 0 or not out.stdout.strip():
            continue
        try:
            status = json.loads(out.stdout)
        except json.JSONDecodeError:
            continue

        # BackendState is "Running" only when logged in and connected.
        if status.get("BackendState") != "Running":
            return None
        self_node = status.get("Self") or {}
        name = (self_node.get("DNSName") or "").rstrip(".")
        if name:
            return name
        for addr in self_node.get("TailscaleIPs") or []:
            if ":" not in addr:      # IPv4 only — easier to type
                return addr
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Local trading dashboard.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--network", action="store_true",
        help="also allow phones and tablets on your home wifi to open it",
    )
    args = parser.parse_args()

    if not PAGE.exists():
        print(f"\n  Missing {PAGE.name}. It should sit next to this script.\n")
        return 1

    # --- who is allowed in -------------------------------------------
    #
    # Hosted mode is detected by PORT, which Render, Railway, Fly and most
    # other hosts set. In that mode a password is mandatory and the process
    # refuses to start without one. That refusal is the entire safety
    # property: it makes "accidentally published an open dashboard holding
    # my positions" impossible rather than merely unlikely.
    hosted = bool(os.environ.get("PORT"))
    # .strip() because a password typed into a hosting provider's web form
    # very easily picks up a trailing space or newline, and the resulting
    # "wrong password" is impossible to see.
    password = (os.environ.get("DASHBOARD_PASSWORD") or "").strip() or None

    if hosted and not password:
        print("\n  REFUSING TO START.\n")
        print("  This looks like a hosted environment (PORT is set), which means")
        print("  the dashboard would be reachable from the internet. It holds your")
        print("  positions and has buttons that place paper trades, so it will not")
        print("  run in the open without a password.\n")
        print("  Set an environment variable named DASHBOARD_PASSWORD and redeploy.\n")
        return 1

    if password and len(password) < 12:
        print("\n  REFUSING TO START: DASHBOARD_PASSWORD is shorter than 12")
        print("  characters. A short password on a public address is guessed, not")
        print("  cracked. Use a long random one -- a password manager will make it.\n")
        return 1

    if args.network and not password:
        print("\n  NOTE: no DASHBOARD_PASSWORD set, so anyone on your network can")
        print("  open this. Fine on home wifi or Tailscale; never port-forward it.\n")

    Handler.password = password

    client = RevolutXClient()
    universe = Universe.load()
    history = PriceHistory()
    recorder = Recorder(universe, client, history)

    Handler.client = client
    Handler.universe = universe
    Handler.history = history
    Handler.recorder = recorder
    Handler.portfolio = Portfolio(client, universe, history)

    # Take one reading immediately so the page has something on first load.
    threading.Thread(target=recorder.sweep_once, daemon=True).start()
    recorder.start()

    # A host hands us the port to listen on and expects 0.0.0.0.
    if hosted:
        args.port = int(os.environ["PORT"])
        args.network = True
        args.no_browser = True

    host = "0.0.0.0" if args.network else "127.0.0.1"
    url = f"http://127.0.0.1:{args.port}/"
    wifi_url = tailnet_url = None
    if args.network and not hosted:
        ip = local_ip()
        wifi_url = f"http://{ip}:{args.port}/" if ip else None
        name = tailscale_address()
        tailnet_url = f"http://{name}:{args.port}/" if name else None

    print("=" * 66)
    print("  TRADING DASHBOARD")
    print("=" * 66)
    counts = universe.classes()
    if hosted:
        print(f"\n  Hosted mode: listening on port {args.port}.")
        print(f"  Open the public URL your host shows and sign in with the")
        print(f"  password in DASHBOARD_PASSWORD.")
    else:
        print(f"\n  On this computer:   {url}")
    if args.network and not hosted:
        if tailnet_url:
            print(f"  On your phone:      {tailnet_url}")
            if wifi_url:
                print(f"  On your home wifi:  {wifi_url}")
            print(f"\n  Tailscale is running, so the phone address works anywhere —")
            print(f"  home, work, abroad — as long as this window stays open and")
            print(f"  Tailscale is on. Save it to your phone's home screen once and")
            print(f"  you never have to type it again.")
        elif wifi_url:
            print(f"  On your phone:      {wifi_url}")
            print(f"\n  Type that into your phone's browser. Both devices must be on")
            print(f"  the same wifi, and this window has to stay open.")
            print(f"  Windows may ask to allow Python through the firewall — say yes")
            print(f"  for Private networks only.")
            print(f"\n  To reach it away from home too, install Tailscale on this PC")
            print(f"  and on your phone, then run this command again.")
        else:
            print(f"  Could not work out this machine's network address.")
            print(f"  Run 'ipconfig' and use the IPv4 address it shows.")
    print(f"\n  Watching {len(universe.active())} instruments: " +
          ", ".join(f"{n} {c.replace('_', ' ')}" for c, n in sorted(counts.items())))
    print(f"  Recording prices every 15 minutes while this is open.")
    try:
        import yfinance  # noqa: F401
    except ImportError:
        n = len(universe.by_source("yahoo"))
        if n:
            print(f"\n  NOTE: {n} shares and ETFs need yfinance, which is not")
            print(f"  installed. Run:  pip install yfinance")
            print(f"  Crypto works without it.")
    print(f"\n  Paper money only — nothing here can place a real order.")
    print(f"  Press Ctrl+C to stop.\n")

    try:
        server = ThreadingHTTPServer((host, args.port), Handler)
    except OSError as exc:
        print(f"  Could not start on port {args.port}: {exc}")
        print(f"  Something else may be using it. Try --port 8080\n")
        return 1

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.\n")
    finally:
        recorder.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
