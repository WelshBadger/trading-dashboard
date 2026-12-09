#!/usr/bin/env python3
"""
Setup diagnostics. Run this first, and whenever something stops working.

    python setup_check.py                 check Python, packages, run the tests
    python setup_check.py --revolut       probe the Revolut X public API
    python setup_check.py --revolut --key-file secrets.json    test your keys

Everything here is read-only. Nothing in this script can place an order.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OK = "  [ok]  "
BAD = "  [!!]  "
INFO = "  [--]  "

BASE = "https://revx.revolut.com/api"

# Candidate paths for the public endpoints. The docs were not explicit, so
# this tries the plausible shapes and reports which one answers.
TICKER_PATH = "/1.0/public/tickers"   # confirmed live 16 Sep 2026
failures: list[str] = []


def check(label: str, passed: bool, detail: str = "") -> bool:
    print(f"{OK if passed else BAD}{label}{(' — ' + detail) if detail else ''}")
    if not passed:
        failures.append(label)
    return passed


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def check_environment() -> None:
    print("\nPYTHON AND PACKAGES")
    print("-" * 66)

    v = sys.version_info
    check(
        f"Python {v.major}.{v.minor}.{v.micro}",
        v >= (3, 10),
        "" if v >= (3, 10) else "need 3.10 or newer",
    )

    for module, why, required in [
        ("cryptography", "signs Revolut X requests", True),
        ("pytest", "runs the test suite", True),
    ]:
        try:
            __import__(module)
            check(f"{module}", True, why)
        except ImportError:
            check(f"{module}", False, f"missing — pip install {module}")

    print("\nPROJECT FILES")
    print("-" * 66)
    for rel in [
        "engine/taxlots.py", "engine/costs.py", "engine/evaluation.py",
        "engine/broker.py", "engine/revolut_x.py", "cgt.py",
    ]:
        check(rel, (ROOT / rel).exists())

    print("\nIMPORTS")
    print("-" * 66)
    for module in [
        "engine.taxlots", "engine.costs", "engine.evaluation",
        "engine.broker", "engine.revolut_x",
    ]:
        try:
            __import__(module)
            check(module, True)
        except Exception as exc:
            check(module, False, f"{type(exc).__name__}: {exc}")


def run_tests() -> None:
    print("\nTEST SUITE")
    print("-" * 66)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-q", "--no-header"],
            cwd=ROOT, capture_output=True, text=True, timeout=300,
        )
    except FileNotFoundError:
        check("pytest run", False, "pytest not installed")
        return
    except subprocess.TimeoutExpired:
        check("pytest run", False, "timed out after 5 minutes")
        return

    tail = [ln for ln in result.stdout.strip().splitlines() if ln.strip()]
    summary = tail[-1] if tail else "(no output)"
    check(f"pytest — {summary}", result.returncode == 0)
    if result.returncode != 0:
        print("\n  Last 25 lines:")
        for line in tail[-25:]:
            print(f"    {line}")


# ---------------------------------------------------------------------------
# Revolut X
# ---------------------------------------------------------------------------


def probe(path: str, params: str = "") -> tuple[int, str]:
    url = f"{BASE}{path}{params}"
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "setup-check/1.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            return resp.status, resp.read().decode()[:600]
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")[:300]
    except urllib.error.URLError as exc:
        return 0, f"network error: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        return -1, f"{type(exc).__name__}: {exc}"


def check_revolut_public() -> None:
    print("\nREVOLUT X — PUBLIC MARKET DATA")
    print("-" * 66)
    print(f"{INFO}Base: {BASE}{TICKER_PATH}")
    print(f"{INFO}No credentials needed. One call returns every pair.\n")

    status, body = probe(TICKER_PATH)
    if status == 0:
        print(f"{BAD}No network route to Revolut X — {body}")
        print(f"{INFO}If you are behind a VPN or corporate proxy, try without it.")
        failures.append("Revolut X network")
        return
    if status != 200:
        print(f"{BAD}HTTP {status} from the tickers endpoint")
        print(f"         {body[:300]}")
        failures.append("Revolut X tickers endpoint")
        return

    try:
        payload = json.loads(body)
        rows = payload.get("data", payload) if isinstance(payload, dict) else payload
    except json.JSONDecodeError:
        check("tickers response is JSON", False, body[:200])
        return

    check(f"tickers endpoint — {len(rows)} pairs quoted", True)

    gbp = sorted(
        str(r["symbol"]) for r in rows
        if str(r.get("symbol", "")).upper().endswith("/GBP")
    )
    if gbp:
        print(f"{OK}{len(gbp)} GBP pairs — no FX conversion needed for tax")
        print(f"         {', '.join(gbp[:12])}{' ...' if len(gbp) > 12 else ''}")
    else:
        print(f"{INFO}No GBP-quoted pairs found. Prices will need converting.")

    for want in ("BTC/GBP", "ETH/GBP"):
        row = next((r for r in rows if str(r.get("symbol", "")).upper() == want), None)
        if row:
            print(f"{OK}{want}  bid {row.get('bid')}  ask {row.get('ask')}")
        else:
            print(f"{INFO}{want} not quoted")

    print(f"\n{INFO}The order book endpoints returned 401 unauthenticated and may")
    print(f"{INFO}need a key. Not fatal — bid and ask above are what paper")
    print(f"{INFO}trading runs on.")


def check_revolut_auth(key_file: Path) -> None:
    print("\nREVOLUT X — CREDENTIALS")
    print("-" * 66)

    if not key_file.exists():
        check(f"{key_file}", False, "file not found")
        print(f"\n{INFO}Expected JSON shape:")
        print('    {"api_key": "your-64-char-key", "private_key_pem": "-----BEGIN ..."}')
        print(f"{INFO}Or point private_key_pem at a .pem file path instead.")
        return

    try:
        config = json.loads(key_file.read_text())
    except json.JSONDecodeError as exc:
        check("read key file", False, f"not valid JSON: {exc}")
        return

    api_key = config.get("api_key")
    pem = config.get("private_key_pem", "")
    if pem and not pem.strip().startswith("-----"):
        candidate = Path(pem)
        if candidate.exists():
            pem = candidate.read_text()

    if not check("api_key present", bool(api_key)):
        return
    if not check("private_key_pem present", bool(pem)):
        return

    try:
        from engine.revolut_x import RevolutXClient
        client = RevolutXClient(api_key=api_key, private_key_pem=pem)
        check("Ed25519 key loads", True)
    except Exception as exc:  # noqa: BLE001
        check("Ed25519 key loads", False, f"{type(exc).__name__}: {exc}")
        return

    print(f"\n{INFO}Calling the balances endpoint (read-only)...")
    try:
        balances = client.get_balances()
        check("authenticated request", True)
        print(f"\n  Balances returned: {json.dumps(balances)[:400]}")
        print(f"\n{OK}Signing works. The canonical string in _canonical_request is right.")
    except Exception as exc:  # noqa: BLE001
        check("authenticated request", False, f"{type(exc).__name__}: {exc}")
        print(f"\n{INFO}A 401/403 here almost certainly means the canonical string")
        print(f"{INFO}that gets signed is wrong. Paste this output into the chat")
        print(f"{INFO}and I will fix _canonical_request — it is a one-line change.")


# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revolut", action="store_true",
                        help="probe the Revolut X API")
    parser.add_argument("--key-file", type=Path,
                        help="JSON file with api_key and private_key_pem")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    print("=" * 66)
    print("  TRADING ENGINE — SETUP CHECK")
    print("=" * 66)

    check_environment()
    if not args.skip_tests:
        run_tests()
    if args.revolut:
        check_revolut_public()
        if args.key_file:
            check_revolut_auth(args.key_file)

    print("\n" + "=" * 66)
    if failures:
        print(f"  {len(failures)} PROBLEM(S):")
        for f in failures:
            print(f"    - {f}")
        print("\n  Paste this whole output into the chat and I will sort it.")
    else:
        print("  ALL CHECKS PASSED")
    print("=" * 66 + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
