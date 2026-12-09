#!/usr/bin/env python3
"""
Record prices, and show what the signal engine makes of them.

    python record.py --show        what the engine thinks right now
    python record.py --once        take one reading and stop
    python record.py               keep recording (leave it running)
    python record.py --hours 8     record for eight hours then stop

Signals need the past, and you have none yet. This writes prices down so
that in two weeks there is something to compute momentum from. Leave it
running whenever the machine is on; it is a few kilobytes an hour.

Crypto comes from Revolut X. Shares and ETFs come from Yahoo Finance via
the `yfinance` package, which is free and unofficial -- it works by calling
endpoints behind Yahoo's website rather than a licensed feed. Fine for a
private tool on your own machine; not something to publish or rely on
commercially. Install it with `pip install yfinance`. Without it, crypto
still records normally.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from engine.costs import InstrumentClass
from engine.history import PriceHistory
from engine.instruments import Universe
from engine.revolut_x import RevolutXClient, RevolutXError
from engine.signals import Action, SignalEngine

D = Decimal
RULE = "-" * 74


def fetch_crypto(client: RevolutXClient, symbols: list[str]) -> list[tuple]:
    rows = []
    try:
        tickers = client.get_all_tickers(max_age_seconds=0)
    except RevolutXError as exc:
        print(f"  Revolut X unreachable: {exc}")
        return rows
    for sym in symbols:
        row = tickers.get(sym.upper().replace("-", "/"))
        if not row:
            continue
        try:
            rows.append((sym, D(str(row["bid"])), D(str(row["ask"])),
                         float(row.get("quote_volume_24h") or 0)))
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def fetch_equities(symbols: list[str]) -> list[tuple]:
    """Shares and ETFs via yfinance. Returns [] if it isn't installed."""
    if not symbols:
        return []
    try:
        import yfinance as yf
    except ImportError:
        return []

    rows = []
    try:
        data = yf.Tickers(" ".join(symbols))
        for sym in symbols:
            try:
                info = data.tickers[sym].fast_info
                price = info.get("lastPrice") or info.get("last_price")
                if not price or price <= 0:
                    continue
                # Yahoo's free feed gives a last price, not a two-sided quote.
                # Assume a modest spread rather than pretending we can trade
                # at the last print — trading at the mid is the classic lie.
                half = Decimal(str(price)) * D("0.0005")
                px = Decimal(str(price))
                rows.append((sym, px - half, px + half,
                             float(info.get("lastVolume") or 0)))
            except Exception:  # noqa: BLE001 — one bad ticker must not stop the sweep
                continue
    except Exception as exc:  # noqa: BLE001
        print(f"  Yahoo fetch failed: {type(exc).__name__}: {exc}")
    return rows


def sweep(universe: Universe, client: RevolutXClient, history: PriceHistory) -> int:
    crypto = [i.symbol for i in universe.by_source("revolutx")]
    equities = [i.symbol for i in universe.by_source("yahoo")]

    rows = fetch_crypto(client, crypto) + fetch_equities(equities)
    if not rows:
        return 0
    return history.record([(s, b, a, v) for s, b, a, v in rows])


def show(universe: Universe, client: RevolutXClient, history: PriceHistory,
         trade_value: Decimal) -> None:
    engine = SignalEngine(history)
    lookup = {i.symbol: i for i in universe}

    quotes: dict[str, tuple[Decimal, Decimal]] = {}
    for inst in universe.active():
        latest = history.latest(inst.symbol)
        if latest:
            quotes[inst.symbol] = (latest.bid, latest.ask)

    if not quotes:
        print("\n  Nothing recorded yet. Run 'python record.py --once' first.\n")
        return

    verdicts = engine.assess_all(quotes, lookup, trade_value=trade_value)
    summary = engine.summary(verdicts)

    print(f"\n  Position size assumed: £{trade_value:,.0f}")
    print(f"  {RULE}")
    print(f"  {'INSTRUMENT':<12}{'CLASS':<11}{'COST':>9}{'HURDLE':>9}"
          f"{'MOVE':>9}   VERDICT")
    print(f"  {RULE}")
    for v in verdicts:
        move = (f"{float(v.signals[0].magnitude_bps):>7.0f}bp"
                if v.signals else f"{'—':>9}")
        print(f"  {v.pair:<12}{v.instrument_class:<11}"
              f"{float(v.cost_bps):>7.1f}bp{float(v.hurdle_bps):>7.1f}bp"
              f"{move}   {v.action.value}")
    print(f"  {RULE}")

    actionable = [v for v in verdicts if v.actionable]
    if actionable:
        print("\n  WORTH LOOKING AT")
        for v in actionable:
            print(f"    {v.action.value} {v.pair} — {v.reason}")
    else:
        print("\n  Nothing clears its costs right now. That is the normal answer,")
        print("  and a system that always finds something to suggest is broken.")

    if summary["collecting"]:
        need = max((v.days_needed for v in verdicts), default=0)
        print(f"\n  {summary['collecting']} instrument(s) still collecting data — "
              f"about {need:.0f} more days.")
        print(f"  {summary['observations']:,} observations over "
              f"{summary['history_days']:.1f} days so far.")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true",
                        help="print what the engine thinks and exit")
    parser.add_argument("--once", action="store_true",
                        help="take one reading and exit")
    parser.add_argument("--every", type=float, default=15.0,
                        help="minutes between readings (default 15)")
    parser.add_argument("--hours", type=float,
                        help="stop after this many hours")
    parser.add_argument("--size", type=str, default="500",
                        help="position size in GBP for the cost hurdle")
    args = parser.parse_args()

    universe = Universe.load()
    history = PriceHistory()
    client = RevolutXClient()

    print("=" * 76)
    print("  PRICE RECORDER")
    print("=" * 76)

    if args.show:
        show(universe, client, history, D(args.size))
        return 0

    counts = universe.classes()
    print(f"\n  Watching {len(universe.active())} instruments: " +
          ", ".join(f"{n} {c.replace('_', ' ')}" for c, n in sorted(counts.items())))

    try:
        import yfinance  # noqa: F401
    except ImportError:
        equities = len(universe.by_source("yahoo"))
        if equities:
            print(f"\n  yfinance is not installed, so {equities} shares and ETFs")
            print(f"  will be skipped. Install it with:  pip install yfinance")
            print(f"  Crypto will record normally.")

    if args.once:
        n = sweep(universe, client, history)
        print(f"\n  Recorded {n} observations.")
        cov = history.coverage()
        print(f"  Total: {cov['observations']:,} over {cov['days']:.2f} days.\n")
        return 0

    deadline = time.monotonic() + args.hours * 3600 if args.hours else None
    print(f"\n  Reading every {args.every:.0f} minutes. Ctrl+C to stop —")
    print(f"  everything recorded so far is already saved.\n")

    sweeps = 0
    try:
        while deadline is None or time.monotonic() < deadline:
            n = sweep(universe, client, history)
            sweeps += 1
            cov = history.coverage()
            stamp = datetime.now(timezone.utc).strftime("%H:%M")
            print(f"  {stamp}  +{n:>3} observations   "
                  f"{cov['observations']:,} total over {cov['days']:.2f} days")
            time.sleep(args.every * 60)
    except KeyboardInterrupt:
        print("\n  Stopped.")

    cov = history.coverage()
    print(f"\n  {sweeps} sweeps. {cov['observations']:,} observations "
          f"over {cov['days']:.2f} days.")
    if cov["days"] < 14:
        print(f"  Need about {14 - cov['days']:.0f} more days before momentum "
              f"means anything.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
