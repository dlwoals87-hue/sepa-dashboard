"""Scorecard for the automatic tracker: what each signal looked like, how SPY did over the same days, and which traits worked.

Reads and annotates the tracker's own records. It never changes entries, stops or exits.
"""

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

MIN_SAMPLE = 30  # closed trades before a group's numbers are shown
CLOSED = ("CLOSED_WIN", "CLOSED_LOSS")
VCP_OK = ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED")
LISTS = ("signals", "shadow_signals", "control_signals")
REFERENCE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "scorecard_reference.json")


def make_tags(stock: Dict) -> Dict:
    """Conditions on the signal day, kept with the signal because they cannot be rebuilt reliably later."""
    f = stock.get("fundamentals") or {}
    return {
        "fund_badge": f.get("sepa_fund_badge"),
        "eps_turnaround": bool(f.get("eps_turnaround")),
        "days_to_earnings": f.get("days_to_earnings"),
        "swing_status": (stock.get("swing_vcp") or {}).get("status"),
        "rs_1m_rank": stock.get("rs_1m_rank"),
        "rs_3m_rank": stock.get("rs_3m_rank"),
        "rs_6m_rank": stock.get("rs_6m_rank"),
        "rs_line_6w_pct": stock.get("rs_line_6w_pct"),
        "rs_line_13w_pct": stock.get("rs_line_13w_pct"),
        "industry": stock.get("industry"),
    }


def return_pct(sig: Dict) -> Optional[float]:
    """Result in percent of the entry price, partial sales included (the tracker counts in R)."""
    r = sig.get("final_r") if sig.get("status") in CLOSED else sig.get("current_r")
    entry, unit = sig.get("entry_price"), sig.get("r_unit")
    if r is None or not entry or not unit:
        return None
    return round(float(r) * float(unit) / float(entry) * 100, 2)


def add_benchmark(sig: Dict, spy: Optional[pd.DataFrame]) -> None:
    """SPY bought at the same open and held to the same day's close. Frozen once the trade has closed."""
    if not sig.get("entry_date") or sig.get("spy_final"):
        return
    ret = return_pct(sig)
    end = sig.get("exit_date") if sig.get("status") in CLOSED else sig.get("last_updated_date")
    if ret is None or spy is None or spy.empty or not end:
        return
    days = spy.index.strftime("%Y-%m-%d")
    start_row, end_row = spy[days == sig["entry_date"]], spy[days == end]
    if start_row.empty or end_row.empty:
        return
    spy_pct = (float(end_row["Close"].iloc[0]) / float(start_row["Open"].iloc[0]) - 1) * 100
    if not pd.notna(spy_pct):
        return
    sig["return_pct"], sig["spy_pct"], sig["excess_pct"] = ret, round(spy_pct, 2), round(ret - spy_pct, 2)
    sig["spy_final"] = sig.get("status") in CLOSED


def _tag(sig: Dict, key: str):
    return (sig.get("tags") or {}).get(key)


def _known(key: str, test: Callable) -> Callable[[Dict], Optional[bool]]:
    return lambda s: None if _tag(s, key) is None else bool(test(_tag(s, key)))


def _earnings(sig: Dict) -> Optional[bool]:
    badge = _tag(sig, "fund_badge")
    return None if badge in (None, "미수집") else "합격" in badge


def _all_three(sig: Dict) -> Optional[bool]:
    parts = (_tag(sig, "swing_status"), sig.get("rs"), _earnings(sig))
    return None if None in parts else parts[0] == "VCP_TRUE" and parts[1] >= 90 and parts[2]


# question, label when true, label when false, test (None = unknown, left out of both sides)
QUESTIONS: List[Tuple[str, str, str, Callable[[Dict], Optional[bool]]]] = [
    ("시장 상태", "하락장이 아닐 때", "하락장일 때", lambda s: s.get("entry_regime", s.get("regime")) != "RISK_OFF"),
    ("현재 앱의 VCP 판정", "통과", "미통과 (비교군)", lambda s: s.get("pattern_status") in VCP_OK),
    ("차트 VCP 판정", "VCP 충족", "그 외", _known("swing_status", lambda v: v == "VCP_TRUE")),
    ("상대강도", "RS 90 이상", "RS 70~89", lambda s: None if s.get("rs") is None else s["rs"] >= 90),
    ("RS 라인 6주", "시장보다 강함", "약함", _known("rs_line_6w_pct", lambda v: v > 0)),
    ("실적 (EPS·매출 15% 이상)", "합격", "그 외", _earnings),
    ("차트 VCP + RS 90 + 실적", "셋 다 충족", "하나라도 빠짐", _all_three),
    ("다음 날 시가", "피벗 이상", "피벗 아래 (-3%까지)", lambda s: None if not s.get("entry_price") or not s.get("pivot") else s["entry_price"] >= s["pivot"]),
]


def summarize(sigs: List[Dict]) -> Dict:
    done = [s for s in sigs if s.get("status") in CLOSED and s.get("excess_pct") is not None]
    out = {"total": len(sigs), "closed": len(done),
           "open": sum(1 for s in sigs if s.get("status") in ("OPEN", "PENDING_ENTRY")), "enough": len(done) >= MIN_SAMPLE}
    if done:
        mean = lambda k: round(sum(s[k] for s in done) / len(done), 2)
        out.update(win_rate_pct=round(sum(s["return_pct"] > 0 for s in done) / len(done) * 100, 1), avg_pct=mean("return_pct"),
                   spy_pct=mean("spy_pct"), excess_pct=mean("excess_pct"),
                   beat_spy_pct=round(sum(s["excess_pct"] > 0 for s in done) / len(done) * 100, 1))
    return out


def load_reference(path: str = REFERENCE_PATH) -> Optional[Dict]:
    """Past breakouts traded with the tracker's rules: fixed numbers from a one-off study. None when the file is missing or broken."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def build_scorecard(tracker: Dict) -> Dict:
    sigs = [s for key in LISTS for s in tracker.get(key) or []]
    groups = []
    for question, yes, no, test in QUESTIONS:
        sides = [(s, test(s)) for s in sigs]
        groups.append({"question": question, "rows": [
            {"label": label, **summarize([s for s, v in sides if v is want])} for label, want in ((yes, True), (no, False))]})
    return {"min_sample": MIN_SAMPLE, "all": summarize(sigs), "groups": groups, "reference": load_reference()}


def enrich_tracker(tracker: Dict, stocks: List[Dict], spy: Optional[pd.DataFrame]) -> Dict:
    """Adds tags to signals caught today, refreshes the SPY comparison and rebuilds the scorecard, in place."""
    by_sym = {s["ticker"]: s for s in stocks}
    for key in LISTS:
        for sig in tracker.get(key) or []:
            stock = by_sym.get(sig.get("ticker"))
            if stock and sig.get("signal_date") == stock.get("analysis_trade_date"):
                sig["tags"] = make_tags(stock)
            add_benchmark(sig, spy)
    tracker["scorecard"] = build_scorecard(tracker)
    return tracker
