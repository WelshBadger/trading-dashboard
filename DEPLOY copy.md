# Putting this on Render

About £6/month. Once done, the price recorder runs 24 hours a day whether any
computer of yours is on or not, and the dashboard has a normal `https://`
address that works on your phone anywhere — no Tailscale, no firewall rules.

## 1. Make a repository

On [github.com/new](https://github.com/new):

- **Name:** `trading-dashboard`
- **Visibility:** **Private**
- Do **not** tick "Add a README" — leave it completely empty

Then upload this folder's contents to it. Either drag the files into GitHub's
web uploader, or if you have GitHub Desktop, drop the folder in and publish.

## 2. Deploy it

1. Sign up at [render.com](https://render.com) and connect your GitHub account
2. **New → Blueprint**, and pick the `trading-dashboard` repo
3. Render reads `render.yaml` and sets everything up itself
4. It will ask you for one value: **DASHBOARD_PASSWORD**

## 3. The password

Make it long and random — a password manager will generate one. The app
**refuses to start** with anything under 12 characters, and refuses to start at
all without one, because the dashboard shows your positions and has buttons
that place trades. On a public address that is not a thing to leave open.

Your browser will ask for it once and remember it. The username is ignored —
type anything.

## What it costs

| | |
|---|---|
| Web service (0.5 CPU / 512MB, never sleeps) | $7.00/mo |
| 1GB disk for the price history | $0.25/mo |
| Market data | £0 — Yahoo via yfinance |
| **Total** | **~£5.75/mo** |

The free tier genuinely cannot do this: it sleeps after 15 minutes of no
traffic, which stops the price recorder, and it cannot have a disk, so the
history would be wiped on every deploy.

## The two things that could bite

**The disk.** `render.yaml` mounts one at `/var/data` and points
`DASHBOARD_DATA_DIR` at it. Without that, Render wipes the filesystem on every
deploy and your recorded history goes with it — leaving the signal engine stuck
on "collecting data" forever and you none the wiser.

**yfinance.** Share and ETF prices come from an unofficial bridge to Yahoo
Finance. Yahoo blocked datacentre IP addresses heavily in 2025; as of late 2026
that appears to have stopped, but it is not guaranteed and Yahoo can change it
without notice. **Watch the logs for the first few days.** Crypto comes from
Revolut X and is unaffected either way.

If equities do get blocked, the fallbacks in order of sense:

1. Alpha Vantage free tier — covers LSE (`TSCO.LON` style), 25 calls/day, so
   enough for one end-of-day reading of the whole universe, not 15-minute polls
2. EODHD "Historian", $19.99/mo — proper LSE coverage, but end-of-day only
3. IBKR market data — about £1/mo for LSE Level 1 and free real-time US, much
   the cheapest real feed, but needs a funded account and a gateway process

## Checking it worked

- `https://<your-app>.onrender.com/healthz` returns `ok` with no password.
  That is the only unauthenticated route, and it deliberately tells you nothing
  else — Render needs it, because a 401 would read as unhealthy and restart the
  service in a loop.
- Everything else should ask for the password.
- After a day, the "What to do" panel should show history accumulating. It will
  say there is nothing worth trading until it has **14 days**. That is correct
  and expected; it is not broken.
