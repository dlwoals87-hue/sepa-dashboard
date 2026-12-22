"""Finds stocks whose price is pinned to a takeover offer: tiny daily moves there mean "deal", not a VCP."""

from datetime import date, timedelta
from typing import Dict, List, Optional

MIN_BARS = 8                # sessions needed after the announcement gap
MAX_LOOKBACK = 130          # an announced deal can take about half a year to close
GAP_PCT = 5.0               # announcement-day move
PINNED_MOVE_PCT = 0.45      # average absolute daily move while pinned
PINNED_VS_NORMAL = 0.33     # ... and at most a third of the stock's own normal daily move
RECENT_BARS = 20

# Filed only when a company is being acquired, tendered for, or voting on a merger
MERGER_FORMS = {"DEFM14A", "PREM14A", "DEFM14C", "PREM14C", "SC 14D9", "SC 14D9/A", "SC TO-T", "SC TO-T/A",
                "SC 13E3", "SC 13E3/A"}


def _avg(values: List[float]) -> float:
    return sum(values) / len(values)


def _trimmed(values: List[float]) -> float:
    """Average without the top and bottom 10%, so earnings days do not count as normal."""
    v, cut = sorted(values), len(values) // 10
    return _avg(v[cut:len(v) - cut])


def find_price_pin(closes: List[float], dates: List[str]) -> Optional[Dict]:
    """Returns {"since": date} when the price has gone unusually still, else None. Uses closes only."""
    closes = [float(c) for c in closes]
    if len(closes) < 120:
        return None
    moves = [abs(b / a - 1.0) * 100.0 for a, b in zip(closes, closes[1:])]  # moves[i] is the day of closes[i + 1]
    n = len(moves)
    gaps = [i for i in range(max(0, n - MAX_LOOKBACK), n - MIN_BARS) if moves[i] >= GAP_PCT]
    start = gaps[-1] + 1 if gaps else n - RECENT_BARS
    after = moves[start:]
    recent = after[-RECENT_BARS:]
    # The stock's normal movement: just before the gap, or a year ago when the deal is older than MAX_LOOKBACK
    normal = max((_trimmed(w) for w in (moves[max(0, start - 101):max(0, start - 1)], moves[:100]) if len(w) >= 40), default=0.0)
    if _avg(recent) > PINNED_MOVE_PCT or _avg(recent) > normal * PINNED_VS_NORMAL:
        return None
    return {"since": dates[start] if gaps else None, "avg_move_pct": round(_avg(recent), 2), "normal_move_pct": round(normal, 2)}


def deal_status(pin: Optional[Dict], submissions: Optional[Dict], today: date) -> Optional[str]:
    """CONFIRMED: pinned price plus an SEC merger document. SUSPECTED: pinned price only (or SEC unreachable)."""
    if not pin:
        return None
    return "CONFIRMED" if submissions and has_merger_filing(submissions, today) else "SUSPECTED"


def has_merger_filing(submissions: Dict, today: date, days: int = 400) -> bool:
    recent = (submissions.get("filings") or {}).get("recent") or {}
    since = (today - timedelta(days=days)).isoformat()
    return any(form in MERGER_FORMS and filed >= since
               for form, filed in zip(recent.get("form") or [], recent.get("filingDate") or []))
