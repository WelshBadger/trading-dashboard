#!/usr/bin/env python3
"""Compute a UK CGT position from a CSV of trades.

Usage:
    python cgt.py trades.csv
    python cgt.py trades.csv --year 2026        # tax year beginning 6 Apr 2026
    python cgt.py trades.csv --detail           # show every statutory match
    python cgt.py --template > trades.csv       # write a starter CSV

CSV columns (header row required, order does not matter):

    date        ISO date, e.g. 2026-05-01
    asset       Ticker or token, e.g. BP.L, AAPL, BTC
    side        BUY or SELL
    quantity    Units. Fractions allowed for crypto.
    price       Price per unit in GBP, excluding fees
    fees        Optional. Incidental costs in GBP: commission, plus stamp
                duty / SDRT on UK share purchases. Defaults to 0.
    ref         Optional. Your own reference, ignored by the calculation.

Everything must already be in GBP. Convert foreign-currency trades at the
rate on the transaction date before importing.

Not tax advice. Have the output checked before it goes on a return.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.taxlots import (  # noqa: E402
    PENNY,
    MatchRule,
    MatchResult,
    Side,
    Trade,
    match_disposals,
)

# 2026/27 figures. Update when HMRC changes them.
ANNUAL_EXEMPT_AMOUNT = Decimal("3000")
PROCEEDS_REPORTING_LIMIT = Decimal("50000")

TEMPLATE = """date,asset,side,quantity,price,fees,ref
2026-05-01,BP.L,BUY,1000,4.00,21.00,example UK buy incl 0.5% SDRT
2026-06-25,BP.L,SELL,1000,4.20,1.00,example UK sell
2026-05-14,BTC,BUY,0.25,52000.00,0,example crypto buy
2026-08-02,BTC,SELL,0.10,61000.00,0,example crypto sell
"""


def _money(value: Decimal) -> str:
    q = value.quantize(PENNY)
    sign = "-" if q < 0 else ""
    return f"{sign}£{abs(q):,.2f}"


def _qty(value: Decimal) -> str:
    s = f"{value.normalize():f}"
    return s


def load_trades(path: Path) -> list[Trade]:
    required = {"date", "asset", "side", "quantity", "price"}
    trades: list[Trade] = []

    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise SystemExit(f"{path}: no header row found.")

        headers = {h.strip().lower() for h in reader.fieldnames}
        missing = required - headers
        if missing:
            raise SystemExit(
                f"{path}: missing required column(s): {', '.join(sorted(missing))}"
            )

        for lineno, raw in enumerate(reader, start=2):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
            if not row.get("asset"):
                continue  # blank line

            try:
                trade_date = datetime.strptime(row["date"], "%Y-%m-%d").date()
            except ValueError:
                raise SystemExit(
                    f"{path}:{lineno}: date {row['date']!r} is not ISO format "
                    f"(expected e.g. 2026-05-01)."
                )

            side_raw = row["side"].upper()
            if side_raw not in ("BUY", "SELL"):
                raise SystemExit(
                    f"{path}:{lineno}: side must be BUY or SELL, got {row['side']!r}."
                )

            try:
                quantity = Decimal(row["quantity"])
                price = Decimal(row["price"])
                fees = Decimal(row["fees"]) if row.get("fees") else Decimal("0")
            except InvalidOperation as exc:
                raise SystemExit(f"{path}:{lineno}: could not read a number ({exc}).")

            try:
                trades.append(
                    Trade(
                        date=trade_date,
                        asset=row["asset"].upper(),
                        side=Side(side_raw),
                        quantity=quantity,
                        price=price,
                        fees=fees,
                        ref=row.get("ref") or None,
                    )
                )
            except ValueError as exc:
                raise SystemExit(f"{path}:{lineno}: {exc}")

    if not trades:
        raise SystemExit(f"{path}: no trades found.")
    return trades


def tax_year_of(d: date) -> int:
    """Return the calendar year in which the containing UK tax year begins."""
    return d.year if (d.month, d.day) >= (4, 6) else d.year - 1


def report(result: MatchResult, year: int | None, detail: bool) -> None:
    years = sorted({tax_year_of(d.date) for d in result.disposals})
    if year is not None:
        if year not in years:
            print(f"No disposals in the {year}/{str(year + 1)[-2:]} tax year.")
            return
        years = [year]

    for y in years:
        label = f"{y}/{str(y + 1)[-2:]}"
        disposals = [d for d in result.disposals if tax_year_of(d.date) == y]
        gains = result.gains_for_tax_year(y)
        proceeds = result.proceeds_for_tax_year(y)

        print()
        print(f"  TAX YEAR {label}".ljust(64, " "))
        print("  " + "-" * 62)

        chargeable = sum((d.gain for d in disposals if d.gain > 0), Decimal("0"))
        losses = sum((d.gain for d in disposals if d.gain < 0), Decimal("0"))

        rows = [
            ("Disposals", str(len(disposals))),
            ("Total proceeds", _money(proceeds)),
            ("Gains", _money(chargeable)),
            ("Losses", _money(losses)),
            ("Net gain", _money(gains)),
        ]
        for k, v in rows:
            print(f"  {k:<26}{v:>22}")

        print("  " + "-" * 62)
        taxable = gains - ANNUAL_EXEMPT_AMOUNT
        if gains <= 0:
            print(f"  {'Position':<26}{'Net loss to carry forward':>22}")
        elif taxable <= 0:
            print(f"  {'Annual exempt amount':<26}{_money(ANNUAL_EXEMPT_AMOUNT):>22}")
            print(f"  {'Taxable gain':<26}{_money(Decimal('0')):>22}")
        else:
            print(f"  {'Annual exempt amount':<26}{_money(ANNUAL_EXEMPT_AMOUNT):>22}")
            print(f"  {'Taxable gain':<26}{_money(taxable):>22}")
            print(f"  {'  at 18%':<26}{_money(taxable * Decimal('0.18')):>22}")
            print(f"  {'  at 24%':<26}{_money(taxable * Decimal('0.24')):>22}")
            print("  (which rate applies depends on your other taxable income)")

        flags = []
        if proceeds > PROCEEDS_REPORTING_LIMIT:
            flags.append(
                f"Proceeds exceed {_money(PROCEEDS_REPORTING_LIMIT)} — a Self "
                f"Assessment return is required even if no tax is due."
            )
        elif gains > ANNUAL_EXEMPT_AMOUNT:
            flags.append(
                "Gains exceed the annual exempt amount — a Self Assessment "
                "return is required."
            )
        for f in flags:
            print()
            print(f"  ! {f}")

        if detail:
            print()
            print("  MATCHES")
            for d in disposals:
                print(
                    f"    {d.date}  {d.asset:<10} {_qty(d.quantity):>14} units"
                    f"   proceeds {_money(d.proceeds):>14}"
                )
                for a in d.allocations:
                    src = f" from {a.acquired_on}" if a.acquired_on else ""
                    note = "  <-- nil cost" if a.rule is MatchRule.UNMATCHED else ""
                    print(
                        f"        {a.rule.value:<12}{_qty(a.quantity):>14} units"
                        f"   cost {_money(a.cost):>14}"
                        f"   gain {_money(a.gain):>14}{src}{note}"
                    )
                print(f"        {'':<12}{'':>14}       "
                      f"{'net':>19} {_money(d.gain):>14}")
                print()

    live = {a: p for a, p in result.pools.items() if p.quantity > 0}
    if live:
        print()
        print("  SECTION 104 POOLS CARRIED FORWARD".ljust(64))
        print("  " + "-" * 62)
        print(f"  {'Asset':<12}{'Quantity':>18}{'Pooled cost':>16}{'Avg cost':>16}")
        for asset in sorted(live):
            p = live[asset]
            print(
                f"  {asset:<12}{_qty(p.quantity):>18}"
                f"{_money(p.cost):>16}{_money(p.average_cost):>16}"
            )

    if result.warnings:
        print()
        print("  WARNINGS".ljust(64))
        print("  " + "-" * 62)
        for w in result.warnings:
            print(f"  ! {w}")

    print()
    print("  " + "-" * 62)
    print("  Statutory order applied: same-day (s.105) -> 30-day (s.106A) ->")
    print("  section 104 pool. These figures will not match your broker's")
    print("  realised P&L, and are not a substitute for professional advice.")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="UK capital gains calculator for shares and cryptoassets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("csv", nargs="?", type=Path, help="CSV of trades")
    parser.add_argument(
        "--year", type=int, metavar="YYYY",
        help="Only report the tax year beginning 6 April YYYY",
    )
    parser.add_argument(
        "--detail", action="store_true",
        help="Show every statutory match, not just the totals",
    )
    parser.add_argument(
        "--template", action="store_true",
        help="Print a starter CSV and exit",
    )
    args = parser.parse_args(argv)

    if args.template:
        sys.stdout.write(TEMPLATE)
        return 0

    if args.csv is None:
        parser.print_help()
        return 1
    if not args.csv.exists():
        raise SystemExit(f"{args.csv}: file not found.")

    trades = load_trades(args.csv)
    result = match_disposals(trades)

    print()
    print("=" * 66)
    print(f"  UK CAPITAL GAINS  —  {len(trades)} trades, "
          f"{len(result.pools)} asset(s)")
    print("=" * 66)
    report(result, args.year, args.detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
