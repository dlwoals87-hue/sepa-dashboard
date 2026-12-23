"""Rebuilds what the app would have seen at the close of a session it never evaluated (prices arrived a day late).

Uses only bars up to that session, so a late signal is the same one a punctual run would have caught.
"""

from typing import Callable, Dict, List, Optional, Set

import pandas as pd

from config import DEFAULT_CONFIG
from pattern_engine import detect_vcp_pattern
from pivot_entry import evaluate_entry_status
from relative_strength import compute_universe_rs
from signal_scorecard import make_tags
from trend_template import evaluate_trend_template
from universe import filter_universe
from vcp_swing import assess

INDEXES = ("SPY", "QQQ", "IWM")
CLOSURE_LOOKBACK = 30       # weekdays checked for an unscheduled market closure
MIN_FRAMES = 200            # with fewer stocks an empty day proves nothing
MAX_TRADED_SHARE = 0.01     # a few stray bars are tolerated


def _cut(df: Optional[pd.DataFrame], day: str) -> Optional[pd.DataFrame]:
    return df if df is None or df.empty else df[df.index < pd.Timestamp(day) + pd.Timedelta(days=1)]


def find_unscheduled_closures(ohlcv_map: Dict[str, pd.DataFrame], is_trading_day: Callable) -> Set[str]:
    """Weekdays on which no index and practically no stock traded although later sessions did (e.g. 2025-01-09).

    A data gap does not qualify: it hits some tickers, or the newest days, never every ticker in the middle.
    """
    index_days = [set(ohlcv_map[s].index.strftime("%Y-%m-%d")) for s in INDEXES if ohlcv_map.get(s) is not None and not ohlcv_map[s].empty]
    if len(index_days) < 2:
        return set()
    last = max(max(d) for d in index_days)
    first = max(min(d) for d in index_days)
    suspects = [d for d in pd.bdate_range(end=last, periods=CLOSURE_LOOKBACK)
                if first < d.strftime("%Y-%m-%d") < last and is_trading_day(d.date()) and not any(d.strftime("%Y-%m-%d") in s for s in index_days)]
    if not suspects:
        return set()
    found = set()
    for d in suspects:
        day = d.strftime("%Y-%m-%d")
        spanning = traded = 0
        for sym, df in ohlcv_map.items():
            if sym in INDEXES or df is None or df.empty:
                continue
            days = df.index[-CLOSURE_LOOKBACK - 5:].strftime("%Y-%m-%d")
            if days[0] < day < days[-1]:
                spanning += 1
                traded += day in days
        if spanning >= MIN_FRAMES and traded <= spanning * MAX_TRADED_SHARE:
            found.add(day)
    return found


def analyze_session(day: str, records: List[Dict], ohlcv_map: Dict[str, pd.DataFrame], regime: str, deals: Dict, today: Dict[str, Dict]) -> List[Dict]:
    """The stocks as they stood at the close of `day`: only those above their pivot, the rest cannot be a signal."""
    cfg = DEFAULT_CONFIG
    past = {t: _cut(df, day) for t, df in ohlcv_map.items()}
    recs = []
    for r in records:
        df = past.get(r["ticker"])
        if df is None or df.empty or df.index[-1].strftime("%Y-%m-%d") != day:
            continue
        recs.append({**r, "history_days": len(df), "price": round(float(df["Close"].iloc[-1]), 2),
                     "avg_dollar_vol_50d": round(float((df["Close"] * df["Volume"]).tail(50).mean()), 0)})
    ranks = compute_universe_rs(past, past.get("SPY"), cfg["rs"])
    out = []
    for r in filter_universe(recs, cfg["universe"])["actionable"]:
        t = r["ticker"]
        rs = ranks.get(t, {})
        deal = deals.get(t)
        if (deal and (deal.get("deal_since") or "") <= day) or (rs.get("system_rs_rank") or 0) < 70:
            continue
        df = past[t]
        tt = evaluate_trend_template(df, rs["system_rs_rank"], cfg["tt"])
        if tt["tt_status"] != "PASS":
            continue
        pat = detect_vcp_pattern(df, cfg["vcp"])
        pivot = pat.get("pivot")
        if not pivot or float(df["Close"].iloc[-1]) <= float(pivot):
            continue
        entry = evaluate_entry_status(df, tt["tt_status"], pat["pattern_status"], pivot, regime, cfg["entry"])
        candles = [{"time": d.strftime("%Y-%m-%d"), "open": float(b.Open), "high": float(b.High), "low": float(b.Low),
                    "close": float(b.Close), "volume": float(b.Volume)} for d, b in df.tail(400).iterrows()]
        stock = {**r, **rs, **tt, **pat, **entry, "analysis_trade_date": day, "swing_vcp": assess(candles, float(pivot)),
                 "fundamentals": (today.get(t) or {}).get("fundamentals")}
        # Earnings are read a few days late, so mark the tags; the countdown to earnings would simply be wrong.
        stock["late_tags"] = {**make_tags(stock), "days_to_earnings": None, "backfilled": True}
        out.append(stock)
    return out
