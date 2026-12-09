"""
The instrument model: what can be traded, and what it costs to trade it.

The original brief covers UK shares, US shares, ETFs and crypto. Everything
downstream -- history, signals, costs, the tax engine -- works off this
registry rather than assuming any one asset class, so adding a market is a
line in a file rather than a change to the engine.

Each instrument carries the one fact that decides most marginal cases:
which `InstrumentClass` it belongs to, and therefore what a round trip
actually costs. The same signal on the same day is worth trading in a US
share and not worth trading in an LSE main-market share, because stamp duty
takes 50 basis points off the second one before anything else happens.

The default universe below is a starting point, not a recommendation. Edit
`universe.json` to change it; the file is created on first run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import Decimal
import os
from pathlib import Path

from engine.costs import InstrumentClass

__all__ = ["Instrument", "Universe", "DEFAULT_UNIVERSE", "UNIVERSE_FILE"]

D = Decimal
UNIVERSE_FILE = Path(os.environ.get("DASHBOARD_DATA_DIR")
                     or Path(__file__).resolve().parent.parent) / "universe.json"


@dataclass(frozen=True, slots=True)
class Instrument:
    symbol: str                 # how the data source names it
    name: str
    instrument_class: InstrumentClass
    source: str                 # "revolutx" or "yahoo"
    currency: str = "GBP"
    enabled: bool = True
    #: Whether this can be bought in part-units — "£50 of Apple" rather than
    #: a whole number of shares. Defaults to True because every retail
    #: platform a UK investor would actually use for this offers it:
    #: Revolut (from $1/EUR1), Trading 212, eToro (from $10), IBKR (from $1,
    #: once enabled). It is NOT universal, though -- Saxo has no fractional
    #: at all, Freetrade is US-only, and IBKR excludes ISAs and anything
    #: outside large-cap Europe -- so it stays a per-instrument fact rather
    #: than an assumption baked into the broker.
    fractional: bool = True

    @property
    def is_crypto(self) -> bool:
        return self.instrument_class is InstrumentClass.CRYPTO

    @property
    def base(self) -> str:
        """The thing you end up holding — BTC, BP.L, AAPL."""
        if self.is_crypto:
            return self.symbol.replace("-", "/").split("/")[0].upper()
        return self.symbol.upper()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["instrument_class"] = self.instrument_class.value
        return d

    @staticmethod
    def from_dict(d: dict) -> "Instrument":
        return Instrument(
            symbol=d["symbol"],
            name=d.get("name", d["symbol"]),
            instrument_class=InstrumentClass(d["instrument_class"]),
            source=d.get("source", "yahoo"),
            currency=d.get("currency", "GBP"),
            enabled=bool(d.get("enabled", True)),
            fractional=bool(d.get("fractional", True)),
        )


#: A starting universe spanning all four classes in the brief.
#:
#: The ETF weighting is deliberate. LSE-listed UCITS ETFs are exempt from
#: stamp duty *and* liquid, which makes them roughly four times cheaper to
#: trade than a main-market share. AIM is also exempt but its spreads more
#: than undo the saving, which is why none appear here.
DEFAULT_UNIVERSE: list[Instrument] = [
    # --- LSE-listed UCITS ETFs: the cheap way to hold equity exposure ---
    Instrument("VUSA.L", "Vanguard S&P 500", InstrumentClass.UK_ETF, "yahoo"),
    Instrument("VWRL.L", "Vanguard FTSE All-World", InstrumentClass.UK_ETF, "yahoo"),
    Instrument("ISF.L", "iShares Core FTSE 100", InstrumentClass.UK_ETF, "yahoo"),
    Instrument("VMID.L", "Vanguard FTSE 250", InstrumentClass.UK_ETF, "yahoo"),
    Instrument("IGLS.L", "iShares Short Gilts", InstrumentClass.UK_ETF, "yahoo"),

    # --- UK main market: 0.5% stamp duty on every purchase ---
    Instrument("SHEL.L", "Shell", InstrumentClass.UK_MAIN, "yahoo"),
    Instrument("AZN.L", "AstraZeneca", InstrumentClass.UK_MAIN, "yahoo"),
    Instrument("HSBA.L", "HSBC", InstrumentClass.UK_MAIN, "yahoo"),
    Instrument("ULVR.L", "Unilever", InstrumentClass.UK_MAIN, "yahoo"),
    Instrument("RIO.L", "Rio Tinto", InstrumentClass.UK_MAIN, "yahoo"),

    # --- US equities: no stamp duty, tightest spreads of the lot ---
    Instrument("AAPL", "Apple", InstrumentClass.US_EQUITY, "yahoo", "USD"),
    Instrument("MSFT", "Microsoft", InstrumentClass.US_EQUITY, "yahoo", "USD"),
    Instrument("GOOGL", "Alphabet", InstrumentClass.US_EQUITY, "yahoo", "USD"),
    Instrument("NVDA", "NVIDIA", InstrumentClass.US_EQUITY, "yahoo", "USD"),
    Instrument("BRK-B", "Berkshire Hathaway", InstrumentClass.US_EQUITY, "yahoo", "USD"),

    # --- Crypto: quoted in sterling, so no FX conversion for tax ---
    Instrument("BTC/GBP", "Bitcoin", InstrumentClass.CRYPTO, "revolutx"),
    Instrument("ETH/GBP", "Ethereum", InstrumentClass.CRYPTO, "revolutx"),
    Instrument("SOL/GBP", "Solana", InstrumentClass.CRYPTO, "revolutx"),
    Instrument("XRP/GBP", "XRP", InstrumentClass.CRYPTO, "revolutx"),
]


class Universe:
    """The set of instruments the system watches."""

    def __init__(self, instruments: list[Instrument] | None = None) -> None:
        self.instruments = list(instruments if instruments is not None
                                else DEFAULT_UNIVERSE)

    # -- persistence ---------------------------------------------------

    @classmethod
    def load(cls, path: Path | str = UNIVERSE_FILE) -> "Universe":
        """Read the universe file, creating it from the default if absent."""
        p = Path(path)
        if not p.exists():
            universe = cls()
            universe.save(p)
            return universe
        try:
            rows = json.loads(p.read_text())
            return cls([Instrument.from_dict(r) for r in rows])
        except (json.JSONDecodeError, KeyError, ValueError):
            # A broken file should not stop the system; fall back and say so
            # by leaving the bad file in place rather than overwriting it.
            return cls()

    def save(self, path: Path | str = UNIVERSE_FILE) -> None:
        Path(path).write_text(
            json.dumps([i.to_dict() for i in self.instruments], indent=2)
        )

    # -- querying ------------------------------------------------------

    def __len__(self) -> int:
        return len(self.instruments)

    def __iter__(self):
        return iter(self.instruments)

    def active(self) -> list[Instrument]:
        return [i for i in self.instruments if i.enabled]

    def by_source(self, source: str) -> list[Instrument]:
        return [i for i in self.active() if i.source == source]

    def by_class(self, cls: InstrumentClass) -> list[Instrument]:
        return [i for i in self.active() if i.instrument_class is cls]

    def get(self, symbol: str) -> Instrument | None:
        target = symbol.upper().replace("-", "/") if "/" in symbol else symbol.upper()
        for i in self.instruments:
            candidate = (i.symbol.upper().replace("-", "/")
                         if "/" in i.symbol else i.symbol.upper())
            if candidate == target:
                return i
        return None

    def classes(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for i in self.active():
            counts[i.instrument_class.value] = (
                counts.get(i.instrument_class.value, 0) + 1
            )
        return counts
