"""Upcoming earnings dates from Nasdaq's public calendar (free, one request per weekday)."""

import json
import time
import urllib.request
from datetime import date, timedelta
from typing import Callable, Dict, Optional

URL = "https://api.nasdaq.com/api/calendar/earnings?date={}"
LOOKAHEAD_DAYS = 21
WHEN = {"time-pre-market": "장 시작 전", "time-after-hours": "장 마감 후"}


def _fetch_day(day: date) -> dict:
    req = urllib.request.Request(
        URL.format(day.isoformat()),
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_upcoming_earnings(today: date, days: int = LOOKAHEAD_DAYS, fetch_day: Callable[[date], dict] = _fetch_day,
                            pause: float = 0.2) -> Optional[Dict[str, Dict]]:
    """{ticker: {"date", "when"}} for the first report in the window. None when any day failed, so a gap never reads as 'no report'."""
    out: Dict[str, Dict] = {}
    for i in range(days + 1):
        day = today + timedelta(days=i)
        if day.weekday() >= 5:
            continue
        try:
            data = fetch_day(day).get("data")
            if not isinstance(data, dict):
                raise ValueError("no data block")
        except Exception as exc:
            print(f"[WARN] 실적 발표일 수집 실패({day}): {exc}")
            return None
        for row in data.get("rows") or []:
            sym = str(row.get("symbol") or "").strip().upper()
            if sym and sym not in out:
                out[sym] = {"date": day.isoformat(), "when": WHEN.get(str(row.get("time") or ""), "")}
        time.sleep(pause)
    return out


def earnings_fields(ticker: str, calendar: Optional[Dict[str, Dict]], today: date) -> Dict:
    if calendar is None:
        return {"next_earnings_date": "확인 불가"}
    hit = calendar.get(ticker)
    if not hit:
        return {"next_earnings_date": "3주 내 예정 없음"}
    return {
        "next_earnings_date": hit["date"],
        "next_earnings_when": hit["when"],
        "days_to_earnings": (date.fromisoformat(hit["date"]) - today).days,
    }
