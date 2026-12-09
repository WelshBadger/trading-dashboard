#!/usr/bin/env python3
"""
Measure real spreads on Revolut X, so the cost model runs on facts.

    python measure_spreads.py                 sample for 10 minutes
    python measure_spreads.py --minutes 60    sample for an hour
    python measure_spreads.py --report        read back everything collected
    python measure_spreads.py --pair BTC/GBP  watch one pair

Why bother
----------
The spread is a cost you pay on every single trade, and it decides which
strategies are worth running at all. The defaults in `engine/costs.py` were
my estimates, and the first live look showed BTC/GBP at 1.3 bp against my
guess of 10 bp -- wrong by nearly eight times, in the direction that makes
you reject strategies that would have worked.

One snapshot is not enough, though. **Spreads widen when markets move**,
which is exactly when a strategy wants to trade. A median measured over a
calm afternoon flatters you. So this samples repeatedly, keeps every
observation in a CSV that grows across runs, and reports the bad end of the
distribution as well as the middle.

Read the 90th percentile, not the median. That is closer to what you will
actually pay when a signal fires.

Nothing here needs credentials. The ticker endpoint is public and one
request covers every pair.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from engine.revolut_x import RevolutXClient, RevolutXError, normalise_pair

D = Decimal
SAMPLES = ROOT / "spread_samples.csv"
RULE = "-" * 72


def spread_bps(bid: Decimal, ask: Decimal) -> Decimal | None:
    if bid <= 0 or ask <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2
    return (ask - bid) / mid * D("10000")


def collect(client: RevolutXClient, quote_ccy: str, only: str | None) -> list[dict]:
    """One sweep of every pair we care about."""
    tickers = client.get_all_tickers(max_age_seconds=0)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []

    for symbol, row in tickers.items():
        if only and symbol != only:
            continue
        if not only and not symbol.endswith(f"/{quote_ccy}"):
            continue
        try:
            bid, ask = D(str(row["bid"])), D(str(row["ask"]))
        except (KeyError, TypeError, ValueError):
            continue
        bps = spread_bps(bid, ask)
        if bps is None:
            continue
        rows.append({
            "timestamp": stamp,
            "symbol": symbol,
            "bid": str(bid),
            "ask": str(ask),
            "spread_bps": f"{bps:.3f}",
            "volume_24h": str(row.get("quote_volume_24h", row.get("volume_24h", ""))),
        })
    return rows


def append(rows: list[dict]) -> None:
    new = not SAMPLES.exists()
    with SAMPLES.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["timestamp", "symbol", "bid", "ask",
                            "spread_bps", "volume_24h"]
        )
        if new:
            writer.writeheader()
        writer.writerows(rows)


def load() -> dict[str, list[float]]:
    if not SAMPLES.exists():
        return {}
    by_symbol: dict[str, list[float]] = {}
    with SAMPLES.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                by_symbol.setdefault(row["symbol"], []).append(
                    float(row["spread_bps"])
                )
            except (KeyError, ValueError):
                continue
    return by_symbol


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * pct)))
    return ordered[idx]


def report() -> None:
    data = load()
    if not data:
        print("\n  No samples yet. Run without --report first.\n")
        return

    total = sum(len(v) for v in data.values())
    print(f"\n  {total:,} observations across {len(data)} pairs")
    print(f"  File: {SAMPLES.name}")
    print(f"\n  {RULE}")
    print(f"  {'PAIR':<14}{'N':>6}{'MEDIAN':>10}{'p90':>10}{'WORST':>10}"
          f"{'EDGE NEEDED':>14}")
    print(f"  {RULE}")

    # Rank by the p90, because that is what you will actually pay.
    ranked = sorted(data.items(), key=lambda kv: percentile(kv[1], 0.90))

    FEE_BPS = 18.0        # 0.09% taker, both sides
    SLIPPAGE_BPS = 4.0    # 2 bp each way, the model's assumption

    for symbol, values in ranked:
        med = statistics.median(values)
        p90 = percentile(values, 0.90)
        worst = max(values)
        # A round trip crosses the spread twice, plus fees and slippage.
        round_trip = p90 * 2 + FEE_BPS + SLIPPAGE_BPS
        needed = round_trip * 2   # the 2x hurdle from CostModel.clears_hurdle
        print(f"  {symbol:<14}{len(values):>6}{med:>9.1f}b{p90:>9.1f}b"
              f"{worst:>9.1f}b{needed:>13.0f}b")

    print(f"  {RULE}")
    print("  EDGE NEEDED is what a signal must beat on every round trip to be")
    print("  worth trading: 2 x (p90 spread crossed twice + 18bp fees + 4bp")
    print("  slippage). The 2x margin is there because published edges decay")
    print("  roughly 58% after everyone else finds them too.")

    if len(data) > 1:
        cheap = ranked[0]
        dear = ranked[-1]
        ratio = percentile(dear[1], 0.90) / max(percentile(cheap[1], 0.90), 0.01)
        print(f"\n  {dear[0]} costs about {ratio:.0f}x more to trade than "
              f"{cheap[0]}.")
        print("  Liquidity, not signal quality, will decide most marginal cases.")

    spans = _time_span()
    if spans:
        print(f"\n  Sampled over {spans}.")
        print("  Keep running this at different times of day. Spreads widen when")
        print("  markets move, which is exactly when a strategy wants to trade,")
        print("  so a calm-afternoon median will flatter you.")
    print()


def _time_span() -> str:
    if not SAMPLES.exists():
        return ""
    stamps = []
    with SAMPLES.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            stamps.append(row.get("timestamp", ""))
    stamps = [s for s in stamps if s]
    if len(stamps) < 2:
        return ""
    try:
        first = datetime.fromisoformat(min(stamps))
        last = datetime.fromisoformat(max(stamps))
    except ValueError:
        return ""
    hours = (last - first).total_seconds() / 3600
    if hours < 1:
        return f"{hours * 60:.0f} minutes"
    if hours < 48:
        return f"{hours:.1f} hours"
    return f"{hours / 24:.1f} days"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--every", type=float, default=20.0,
                        help="seconds between samples (default 20)")
    parser.add_argument("--quote", default="GBP",
                        help="quote currency to sample (default GBP)")
    parser.add_argument("--pair", help="watch a single pair instead")
    parser.add_argument("--report", action="store_true",
                        help="summarise what has been collected and exit")
    args = parser.parse_args()

    print("=" * 74)
    print("  SPREAD MEASUREMENT — Revolut X")
    print("=" * 74)

    if args.report:
        report()
        return 0

    only = normalise_pair(args.pair) if args.pair else None
    client = RevolutXClient()
    deadline = time.monotonic() + args.minutes * 60
    sweeps = 0

    target = only or f"every /{args.quote.upper()} pair"
    print(f"\n  Sampling {target} every {args.every:.0f}s "
          f"for {args.minutes:.0f} minutes.")
    print(f"  Appending to {SAMPLES.name}. Ctrl+C to stop early — anything")
    print(f"  collected so far is already saved.\n")

    try:
        while time.monotonic() < deadline:
            try:
                rows = collect(client, args.quote.upper(), only)
            except RevolutXError as exc:
                print(f"  sweep failed, will retry: {exc}")
                time.sleep(args.every)
                continue

            if not rows:
                print(f"  Nothing matched. Check the pair or quote currency.\n")
                return 1

            append(rows)
            sweeps += 1
            live = min(rows, key=lambda r: float(r["spread_bps"]))
            print(f"  sweep {sweeps:>3}   {len(rows)} pairs   "
                  f"tightest {live['symbol']} at {float(live['spread_bps']):.2f}bp")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(args.every, remaining))
    except KeyboardInterrupt:
        print("\n  Stopped early.")

    print(f"\n  {sweeps} sweeps saved.")
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
