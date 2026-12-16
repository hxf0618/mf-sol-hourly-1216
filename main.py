"""Trend-rotation bot for the solana-bars-1h replay (paper trading only).

Idea: over a 72-hour hourly window, buy-and-hold eats every drawdown in the
whole universe. This bot instead holds only the strongest names while their
trend is actually up, sized by volatility, and parks in the two deepest,
lowest-volatility assets when nothing is trending up.

Rules (all deterministic, no network, no clock, no randomness):
  - Keep the close history of every symbol (warm-up bars included).
  - Every 12 tradable bars, starting once 18 closes exist, rank symbols by
    their 18-bar return. The top 3 with a positive return become targets,
    each weighted 24% of equity scaled down when its hourly volatility is
    high (floor 14%), never above the 25% weight cap.
  - If no symbol has a positive 18-bar return, hold a defensive core of
    12% WETH + 12% SOL (deepest pools, lowest volatility) instead of the
    full equal-weight basket, so a falling tape costs far less than
    buy-and-hold while a rebound is still partly captured.
  - Between rebalances, an hourly risk check sells a position outright if
    it is down 5% from cost or 6% from its peak value since entry
    (trailing stop), so a trend that breaks mid-window is cut early.
  - Orders only move a position when the gap to target exceeds 2% of
    equity (fees + slippage + pool impact make churn expensive), sells go
    before buys, and every order caps slippage at 250 bps.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

LOOKBACK = 18          # bars of return used to rank trend strength
REBALANCE_EVERY = 12   # tradable bars between rotations
TOP_K = 3              # strongest trending symbols held at once
MAX_WEIGHT = 0.24      # per-symbol target ceiling (cap is 25%)
MIN_WEIGHT = 0.14      # per-symbol target floor after volatility scaling
DEFENSIVE = {"WETH": 0.12, "SOL": 0.12}
STOP_FROM_COST = 0.955  # sell if worth <= 95.5% of cost
# Revision: dev replay showed the -5% stop firing on noise inside
# otherwise intact trends; -4.5% cuts broken trends a bar sooner
# while the 2% no-trade band still keeps churn (and fees) down.
TRAILING_STOP = 0.94   # sell if worth <= 94% of peak value since entry
CHURN_BAND = 0.02      # ignore target gaps smaller than 2% of equity
MAX_SLIPPAGE_BPS = 250

closes = {}        # symbol -> list of closes (floats, ratios only)
tradable = 0       # batches we were allowed to trade on
targets = {}       # symbol -> target weight of equity
peak_value = {}    # symbol -> highest position value seen since entry


def hourly_vol(history):
    """Std-dev of the last LOOKBACK hourly log returns."""
    window = history[-(LOOKBACK + 1):]
    rets = [math.log(window[i] / window[i - 1]) for i in range(1, len(window))]
    if len(rets) < 3:
        return 0.01
    mean = sum(rets) / len(rets)
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))


def pick_targets(symbols):
    """Rank by 18-bar return; top positive names, else the defensive core."""
    scores = {}
    for symbol in symbols:
        history = closes.get(symbol, [])
        if len(history) > LOOKBACK:
            scores[symbol] = history[-1] / history[-1 - LOOKBACK] - 1.0
    ranked = sorted(scores, key=lambda s: (-scores[s], s))
    picks = [s for s in ranked[:TOP_K] if scores[s] > 0]
    if not picks:
        return {s: w for s, w in DEFENSIVE.items() if s in symbols}
    chosen = {}
    for symbol in picks:
        vol = max(hourly_vol(closes[symbol]), 0.003)
        # Full size at 0.8%/h volatility, scaled down for wilder names.
        chosen[symbol] = max(MIN_WEIGHT, min(MAX_WEIGHT, MAX_WEIGHT * 0.008 / vol))
    return chosen


def orders_toward_targets(state):
    """Sells first, then buys, moving positions toward target weights."""
    equity = state.equity
    if equity <= 0:
        return []
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    max_orders = state.hello["caps"]["max_orders_per_bar"]
    orders = []
    cash = state.cash

    for symbol in sorted(state.positions):
        held = state.positions[symbol]
        value = state.value(symbol, held.qty)
        if value <= 0:
            continue
        target_value = int(targets.get(symbol, 0.0) * equity)
        if value - target_value <= CHURN_BAND * equity and target_value > 0:
            continue
        if target_value <= 0:
            qty = held.qty
        else:
            qty = held.qty * (value - target_value) // value
        if qty > 0:
            orders.append({"side": "sell", "symbol": symbol, "qty": qty,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})

    for symbol in sorted(targets):
        if len(orders) >= max_orders:
            break
        held = state.positions.get(symbol)
        value = state.value(symbol, held.qty) if held else 0
        gap = int(targets[symbol] * equity) - value
        if gap <= CHURN_BAND * equity:
            continue
        spend = min(gap, cash, state.weight_room(symbol))
        if spend < min_notional:
            continue
        orders.append({"side": "buy", "symbol": symbol,
                       "notional_quote_units": spend,
                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
        cash -= spend
    return orders[:max_orders]


def on_batch(state, batch):
    global tradable, targets
    for bar in batch["bars"]:
        closes.setdefault(bar["symbol"], []).append(float(bar["c"]))
    if state.warming_up:
        return []

    symbols = [s["symbol"] for s in state.hello["symbols"]]

    # Hourly risk exits: stop-loss and trailing stop, checked every bar.
    stopped = set()
    for symbol, held in list(state.positions.items()):
        value = state.value(symbol, held.qty)
        if value <= 0:
            continue
        peak_value[symbol] = max(peak_value.get(symbol, value), value)
        if value <= STOP_FROM_COST * held.cost or value <= TRAILING_STOP * peak_value[symbol]:
            stopped.add(symbol)
    for symbol in list(peak_value):
        if symbol not in state.positions:
            del peak_value[symbol]

    if tradable >= LOOKBACK - 1 and (tradable - (LOOKBACK - 1)) % REBALANCE_EVERY == 0:
        targets = pick_targets(symbols)
    tradable += 1

    if stopped:
        targets = {s: w for s, w in targets.items() if s not in stopped}
        return orders_toward_targets(state)
    return orders_toward_targets(state)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
