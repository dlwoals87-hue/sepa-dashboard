"""Pure helpers that turn SEC XBRL fact rows into clean quarterly / annual series, deriving the unreported fiscal Q4."""

from datetime import date, timedelta
from typing import Dict, List, Optional, Set, Tuple

REFRESH_DAYS = 30
QUARTER_DAYS = (70, 125)  # 12- to 17-week fiscal quarters
YEAR_DAYS = (330, 390)
MAX_SHARE_CHANGE = 1.25   # larger jump (e.g. a split) means annual and 9-month EPS are on different share bases

Period = Tuple[date, date]


def financials_need_refresh(payload: Optional[Dict], today: date) -> bool:
    """True for files saved before "fetched_on" existed (old, wrong TTM rules) or older than REFRESH_DAYS."""
    try:
        return (today - date.fromisoformat(payload["fetched_on"])).days >= REFRESH_DAYS
    except (KeyError, TypeError, ValueError):
        return True


def quarter_key(end: date) -> str:
    """
    "YYYY-Qn" from the quarter's END date. The 15-day shift keeps 52/53-week years stable (Sep 27 and Oct 3 are both Q3).
    Using one rule for every row means a fiscal quarter can never be stored twice under two names.
    """
    d = end - timedelta(days=15)
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def fiscal_year_key(end: date) -> str:
    """Calendar year holding most of the fiscal year (a year ending Jan 2026 is "2025")."""
    return str((end - timedelta(days=182)).year)


def latest_periods(rows: List[Dict]) -> Dict[Period, float]:
    """{(start, end): value}, keeping the most recently filed value so restatements and splits win."""
    best: Dict[Period, Tuple[str, float]] = {}
    for row in rows or []:
        if row.get("form") not in ("10-Q", "10-K"):
            continue
        try:
            period = (date.fromisoformat(row["start"]), date.fromisoformat(row["end"]))
            value = float(row["val"])
        except (KeyError, TypeError, ValueError):
            continue
        filed = str(row.get("filed") or "")
        if period not in best or filed >= best[period][0]:
            best[period] = (filed, value)
    return {p: v for p, (_, v) in best.items()}


def _days(period: Period) -> int:
    return (period[1] - period[0]).days


def annual_series(periods: Dict[Period, float]) -> Dict[str, float]:
    return {fiscal_year_key(p[1]): v for p, v in sorted(periods.items(), key=lambda kv: kv[0][1])
            if YEAR_DAYS[0] <= _days(p) <= YEAR_DAYS[1]}


def _share_base(period: Period, shares: Dict[Period, float], net: Dict[Period, float], eps: Dict[Period, float]) -> Optional[float]:
    if shares.get(period):
        return shares[period]
    if period in net and abs(eps.get(period, 0.0)) >= 0.20:  # below this, cent rounding makes the ratio useless
        return net[period] / eps[period]
    return None


def quarterly_series(
    periods: Dict[Period, float],
    per_share: bool = False,
    shares: Optional[Dict[Period, float]] = None,
    net_income: Optional[Dict[Period, float]] = None,
) -> Tuple[Dict[str, float], Set[str]]:
    """
    Returns ({quarter: value}, {quarters that were derived}).
    A missing fiscal Q4 = full year - first nine months. Per-share values are derived only when the share base is
    known and comparable; otherwise the quarter stays missing rather than guessed.
    """
    out: Dict[str, float] = {}
    for p, v in sorted(periods.items(), key=lambda kv: kv[0][1]):
        if QUARTER_DAYS[0] <= _days(p) <= QUARTER_DAYS[1]:
            out[quarter_key(p[1])] = v

    derived: Set[str] = set()
    for year in periods:
        key = quarter_key(year[1])
        if not YEAR_DAYS[0] <= _days(year) <= YEAR_DAYS[1] or key in out:
            continue
        ytd = [p for p in periods if p[0] == year[0] and QUARTER_DAYS[0] <= (year[1] - p[1]).days <= QUARTER_DAYS[1]]
        if not ytd:
            continue
        nine_months = ytd[0]
        if per_share:
            a = _share_base(year, shares or {}, net_income or {}, periods)
            b = _share_base(nine_months, shares or {}, net_income or {}, periods)
            if not a or not b or a * b <= 0 or max(a / b, b / a) > MAX_SHARE_CHANGE:
                continue
        out[key] = round(periods[year] - periods[nine_months], 4 if per_share else 0)
        derived.add(key)
    return out, derived
