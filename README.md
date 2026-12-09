# Trading system — engine

Phase 1/2 components. Five engine modules plus a local dashboard, 98 tests. Stdlib only except `cryptography`, needed solely to sign Revolut X requests.

| Module | Purpose |
|---|---|
| `engine/taxlots.py` | UK CGT share matching — same-day → 30-day → s.104 pool |
| `engine/costs.py` | Transaction cost model and the trade hurdle |
| `engine/evaluation.py` | Deflated Sharpe and a trial count you can't understate |
| `engine/broker.py` | Broker interface + paper execution that doesn't flatter itself |
| `engine/revolut_x.py` | Revolut X REST client and live broker adapter |
| `dashboard.py` + `.html` | Local web app — live prices, paper trading, tax view |
| `measure_spreads.py` | Samples real spreads so the cost model runs on facts |
| `paper_demo.py` | One-shot paper round trip in the terminal |

```bash
python dashboard.py            # <- the app. Opens in your browser.
python -m pytest tests/ -q     # 98 tests
python cgt.py --template > trades.csv
python cgt.py trades.csv --detail
```

---

## 1. Tax lots (`engine/taxlots.py`)

Computes the **HMRC-basis** capital gains position for shares and
cryptoassets, applying the statutory identification rules in order:

1. **Same-day rule** — TCGA 1992 s.105(1)
2. **30-day rule** — s.106A(5), "bed and breakfasting"
3. **Section 104 pool** — s.104, at pooled average cost

Cryptoassets follow the same rules with a separate pool per token
(CRYPTO22200). Every crypto-to-crypto swap is a disposal — record it as a
SELL of one token and a BUY of the other, both valued in GBP at the time.

**Why it exists.** Your broker reports realised P&L on a FIFO or
average-cost basis. HMRC does not, and for a system that re-enters the same
instrument the two diverge sharply. Sell at a loss, buy back within 30 days,
and the loss is matched to the repurchase rather than your pool — deferred
into new base cost, not available to offset gains. **A system that keeps
trading the same names cannot crystallise losses on them**, and the broker
statement won't tell you.

Built early on purpose: retrofitting this across thousands of historical
fills is painful, and it's the component most likely to be silently wrong.

### CSV format

| Column | Required | Notes |
|---|---|---|
| `date` | yes | ISO, e.g. `2026-05-01` |
| `asset` | yes | `BP.L`, `AAPL`, `BTC` |
| `side` | yes | `BUY` or `SELL` |
| `quantity` | yes | Fractions allowed |
| `price` | yes | Per unit, GBP, excluding fees |
| `fees` | no | Commission, plus SDRT on UK share purchases |
| `ref` | no | Your reference; ignored by the calculation |

Everything must already be in GBP. `fees` matters — incidental costs are
allowable under s.38, so omitting stamp duty overstates your gain.

---

## 2. Costs (`engine/costs.py`)

The dominant documented cause of retail losses is **cost × turnover**, not
stock selection. Barber & Odean found gross returns roughly *flat* across
every turnover level in 66,465 households — active traders weren't picking
worse stocks, they were paying to trade. So this belongs in the risk gate,
not in a report written afterwards.

```python
from decimal import Decimal as D
from engine.costs import CostModel, InstrumentClass

m = CostModel()
print(m.round_trip(D("2000"), InstrumentClass.UK_MAIN).explain())

passed, why = m.clears_hurdle(D("40"), D("2000"), InstrumentClass.UK_MAIN)
# (False, 'edge 40.0 bps is 112.0 bps short of the 152.0 bps required...')
```

`clears_hurdle` demands **2× the round-trip cost** by default, because the
published edge is already the optimistic number — across 97 predictors
returns fell 26% out-of-sample and 58% after publication.

### What the model says, £2,000 round trip

| Instrument | Cost | of which tax | Edge needed |
|---|---|---|---|
| UK main market | 76.0 bp | 66% | 152 bp |
| AIM / growth | 510.0 bp | 0% | 1,020 bp |
| **LSE UCITS ETF** | **20.0 bp** | 0% | **40 bp** |
| US equity | 6.8 bp | 0% | 14 bp |
| Crypto (Kraken base tier) | 180.0 bp | 0% | 360 bp |

AIM is SDRT-exempt and still five times more expensive than the main
market once spreads are counted — the exemption is a trap.
**LSE-listed UCITS ETFs are the real escape hatch**: exempt *and* liquid.

### Annual drag at published turnover figures

`annual_drag_bps` uses Novy-Marx & Velikov's measured monthly one-sided
turnover. Against a realistic 1–3% post-decay gross premium:

| Signal | Turnover/mo | Annual drag (UK main) | Verdict |
|---|---|---|---|
| Gross profitability | 1.96% | 18 bp | fine |
| Value (B/M) | 2.91% | 27 bp | fine |
| Asset growth | 6.37% | 58 bp | marginal |
| Momentum | 34.5% | 315 bp | **dead at these rates** |
| Short-term reversal | 90.9% | 829 bp | **dead** |

Momentum needs a 12-month hold, hysteresis banding, or a cheaper
instrument. This is the signal-brief conclusion as executable arithmetic.

---

## 3. Evaluation (`engine/evaluation.py`)

With five years of data, **45 configurations** are enough to manufacture an
in-sample Sharpe of 1.0 whose true out-of-sample value is zero. Because
financial series are serially correlated, the selected one tends to have a
*negative* out-of-sample Sharpe, not merely zero.

```python
from engine.evaluation import TrialLog

log = TrialLog("trials.json")          # persists across sessions
r = log.evaluate("momentum_12_1", returns, {"lookback": 12, "hold": 12})
r["deflated_sharpe"]   # probability it beats what selection alone gives
r["verdict"]
```

**Every call to `evaluate` increments the trial count**, including
configurations you discard in five seconds — and there is deliberately no
way to get a deflated Sharpe without recording a trial. The count is what
deflates the figure, and a count you can decline to increment isn't one.

The log persists to JSON by default and **accumulates across sessions**,
because the number that matters is how many configurations you have *ever*
tested, not how many in this script run.

### It works

200 strategies, all pure noise, zero true edge:

```
Best annualised Sharpe found:     2.004   <- looks tradeable
Expected from selection alone:    2.044
Deflated Sharpe (probability):    0.478
Verdict: worse than selection alone would produce
```

Also available: `probabilistic_sharpe_ratio` (corrects for track-record
length, skew and fat tails), `minimum_track_record_length` (how long before
a Sharpe is evidence of anything), and `excess_over_benchmark` (the
buy-and-hold comparison the brief requires to be permanently visible).

All stdlib — the normal CDF and its inverse are implemented here, so this
runs anywhere without numpy or scipy.

---

## 4. Execution (`engine/broker.py`, `engine/revolut_x.py`)

One interface, two implementations. `PaperBroker` simulates; `RevolutXBroker`
places real orders. Identical calling code, so what you validate is what you
eventually run.

```python
from engine.broker import PaperBroker, OrderSide
from engine.costs import CostModel
from engine.revolut_x import RevolutXClient

feed = RevolutXClient()                       # public data needs no key
broker = PaperBroker(feed, {"GBP": 5000}, cost_model=CostModel.revolut_x())
broker.place_order("BTC-GBP", OrderSide.BUY, Decimal("0.05"))
```

### What stops paper trading lying to you

Most paper brokers fill at the mid and charge nothing. Both errors point the
same way and together they invent an edge. This one:

- fills market buys at the **ask** and sells at the **bid**, plus 2 bps of
  slippage — a deliberately mild assumption you should raise, never lower
- charges the venue's real fees through `CostModel`: taker on marketable
  orders, maker on resting ones (zero on Revolut X, so limit orders are
  genuinely free there)
- rejects orders exceeding available balance, and reserves against open
  limit orders the way an exchange does
- records every fill, so **a paper run produces a real HMRC tax position**
  via `broker.tax_trades()` → `match_disposals()`

A round trip on an unchanged market must lose money. There's a test asserting
exactly that; if it ever passes, the spread or fees have gone missing.

### Going live is deliberately awkward

`RevolutXBroker` will not place an order unless you passed **both**
`mode=TradingMode.LIVE` and `confirm_live_trading=True`. That second flag
exists to be typed on purpose by a person — never set it from a config file
or environment variable a deploy could flip. Built in PAPER mode the live
broker still reads balances and orders, which is useful for reconciliation,
but refuses to place anything.

### Before it touches the live API

Three things need confirming against Revolut's reference, all flagged in the
module docstring:

1. **The canonical string that gets signed.** `_canonical_request` implements
   the common `timestamp + method + path + body` convention. If signatures
   come back rejected, change this and nothing else.
2. **The public market-data endpoint paths** — marked `VERIFY` at the top.
3. **The exact header names** — same.

Everything else (order model, balances, rate limiting, the adapter) is
independent of those and fully tested without the network.

The rate limiter is load-bearing rather than decorative: there is no
WebSocket in the documented retail API, so everything live is polled, and
Revolut reserves the right to suspend keys for "excessive request volumes"
or "looping behaviors". Defaults are conservative.

**No FSCS protection.** Revolut X operates under an FCA money-laundering
registration (FRN 900562), not investment authorisation.

---

## Tests

91 tests. Every expected figure is derived by hand in the test docstring, so
a failure identifies what broke rather than just that a number moved.

Two bugs were caught by the suite during development and fixed in the
engine: a floating-point hole in the zero-variance guard (fifty copies of
0.01 don't sum to exactly 0.5, so a constant series slipped through and
would have reported a near-infinite Sharpe), and an arithmetic error in a
same-day-rule expectation.

Two load-bearing tests. `test_pure_noise_does_not_survive_deflation` — if it
ever passes, the deflation is broken and everything downstream is worthless.
And `test_a_round_trip_loses_money_on_an_unchanged_market` — if that passes,
paper trading has stopped charging you for the spread.

## Known limits

- **Tax lots:** no corporate actions (splits, rights issues, takeovers all
  adjust the pool), no FX conversion, s.104 only, NFTs excluded. Rates
  hardcoded to 2026/27 — £3,000 AEA, 18%/24%.
- **Costs:** spread defaults are indicative starting assumptions. No free
  authoritative table of UK spreads by index band exists — measure your own
  universe and replace them. Trading service (SETS / SETSqx / SEAQ) predicts
  spread far better than market-cap band does.
- **Evaluation:** deflation assumes trials are roughly independent.
  Heavily-correlated variants of one idea inflate N without adding
  independent tests, which makes the deflation slightly conservative.
- **Execution:** paper fills assume your size doesn't move the book, which
  holds at small size in liquid pairs and not otherwise. Limit orders fill
  the moment the market crosses, with no queue position modelled — real
  resting orders sometimes don't fill at all. Partial fills aren't
  simulated. Revolut X is crypto spot only: no equities, no shorting.

## Status

Not tax or investment advice, and not reviewed by an accountant. The tax
matching should be checked by a chartered adviser before a return depends on
it — it is the single most likely source of an incorrect filing.
