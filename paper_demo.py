#!/usr/bin/env python3
"""
Paper trading against live Revolut X prices.

    python paper_demo.py                    BTC/GBP, £1,000 of pretend money
    python paper_demo.py --pair ETH/GBP
    python paper_demo.py --balance 5000
    python paper_demo.py --list             just show what's quoted in GBP

No credentials are used and none are read. The market-data endpoint this
reads is public, and PaperBroker has no code path to the order endpoint at
all -- it cannot place a real trade even if you asked it to.
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.broker import OrderSide, PaperBroker
from engine.costs import CostModel
from engine.revolut_x import RevolutXClient, RevolutXError
from engine.taxlots import match_disposals

D = Decimal
RULE = "-" * 64


def money(x: Decimal, ccy: str = "£") -> str:
    return f"{ccy}{x:,.2f}"


def list_gbp_pairs(client: RevolutXClient) -> None:
    tickers = client.get_all_tickers()
    gbp = sorted(s for s in tickers if s.endswith("/GBP"))

    print(f"\n  {len(tickers)} pairs quoted, {len(gbp)} of them in GBP.")
    print(f"  {RULE}")
    print(f"  {'PAIR':<14}{'BID':>16}{'ASK':>16}{'SPREAD':>10}")
    for symbol in gbp:
        row = tickers[symbol]
        bid, ask = D(str(row["bid"])), D(str(row["ask"]))
        mid = (bid + ask) / 2
        spread = ((ask - bid) / mid * D("10000")) if mid else D("0")
        print(f"  {symbol:<14}{bid:>16,.4f}{ask:>16,.4f}{spread:>9.1f}bp")

    print(f"\n  GBP-quoted pairs need no currency conversion, which keeps the")
    print(f"  tax engine honest -- every disposal has to be valued in GBP.\n")


def run_demo(client: RevolutXClient, pair: str, balance: Decimal) -> None:
    broker = PaperBroker(
        client, {"GBP": balance}, cost_model=CostModel.revolut_x()
    )

    quote = broker.get_quote(pair)
    print(f"\n  LIVE PRICE — {pair}")
    print(f"  {RULE}")
    print(f"  bid {quote.bid:,.2f}    ask {quote.ask:,.2f}    "
          f"spread {quote.spread_bps:.1f}bp")

    # Spend about a fifth of the balance, so the demo works at any size.
    size = (balance / 5 / quote.ask).quantize(D("0.00000001"))
    if size <= 0:
        print("\n  Balance too small to buy a meaningful amount.\n")
        return

    print(f"\n  PAPER ROUND TRIP — buying {size} then selling it straight back")
    print(f"  {RULE}")
    opening = broker.get_balances()["GBP"].total

    broker.place_order(pair, OrderSide.BUY, size)
    bought = broker.get_fills()[-1]
    print(f"  BUY   {size} @ {bought.price:>12,.2f}   fee {money(bought.fee)}")

    broker.place_order(pair, OrderSide.SELL, size)
    sold = broker.get_fills()[-1]
    print(f"  SELL  {size} @ {sold.price:>12,.2f}   fee {money(sold.fee)}")

    closing = broker.get_balances()["GBP"].total
    cost = opening - closing

    traded = bought.gross
    fees = broker.total_fees()
    friction = cost - fees

    print(f"\n  Opened with   {money(opening)}")
    print(f"  Closed with   {money(closing)}")
    print(f"\n  Traded {money(traded)} and it cost {money(cost)} to do it.")
    print(f"  {RULE}")
    print(f"  Fees                 {money(fees):>10}   "
          f"{fees / traded * 10000:>6.1f} bp")
    print(f"  Spread and slippage  {money(friction):>10}   "
          f"{friction / traded * 10000:>6.1f} bp")
    print(f"  Total round trip     {money(cost):>10}   "
          f"{cost / traded * 10000:>6.1f} bp")
    print(f"\n  Basis points against what you TRADED is the number that decides")
    print(f"  whether a strategy is worth running. A signal has to beat this")
    print(f"  every single time it fires, before it makes you anything.")

    print(f"\n  You are DOWN on an unchanged market. That is correct, and it is")
    print(f"  what most paper traders hide by filling at the mid for free.")

    result = match_disposals(broker.tax_trades())
    if result.disposals:
        d = result.disposals[0]
        print(f"\n  HMRC VIEW")
        print(f"  {RULE}")
        print(f"  {d.date}   disposed {d.quantity} {pair.split('/')[0]}")
        print(f"  Proceeds {money(d.proceeds)}   cost {money(d.cost)}   "
              f"result {money(d.gain)}")
        print(f"  Matched under: {', '.join(r.value for r in d.rules_used)}")

    print(f"\n  Nothing above touched a real account. No credentials were read.\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paper trade against live Revolut X prices."
    )
    parser.add_argument("--pair", default="BTC/GBP",
                        help="pair to trade (BTC/GBP or BTC-GBP both work)")
    parser.add_argument("--balance", type=str, default="1000",
                        help="starting pretend balance in GBP")
    parser.add_argument("--list", action="store_true",
                        help="list GBP pairs and exit")
    args = parser.parse_args()

    print("=" * 66)
    print("  PAPER TRADING — live prices, pretend money")
    print("=" * 66)

    client = RevolutXClient()

    try:
        if args.list:
            list_gbp_pairs(client)
        else:
            run_demo(client, args.pair, D(args.balance))
    except RevolutXError as exc:
        print(f"\n  Could not reach Revolut X: {exc}")
        print(f"  If you are on a VPN, try without it. Run")
        print(f"  'python setup_check.py --revolut --skip-tests' to diagnose.\n")
        return 1
    except KeyboardInterrupt:
        print("\n  Stopped.\n")
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
