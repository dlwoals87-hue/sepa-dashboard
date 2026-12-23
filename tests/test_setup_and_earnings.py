"""The stock's own stage stays visible in a paused market, turnarounds are labelled, earnings dates never guess."""
import os
import re
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from earnings_calendar import earnings_fields, fetch_upcoming_earnings
from fundamentals import analyze_fundamentals

HTML = open(os.path.join(ROOT, "index.html"), encoding="utf-8").read()
DAY = date(2026, 12, 23)


def _day(rows):
    return {"data": {"rows": rows}}


def test_calendar_keeps_first_date_and_skips_weekends():
    asked = []

    def fetch(day):
        asked.append(day)
        return _day([{"symbol": "AAA", "time": "time-after-hours"}] if day.day in (28, 30) else None)

    cal = fetch_upcoming_earnings(DAY, 10, fetch, pause=0)
    assert cal == {"AAA": {"date": "2026-12-28", "when": "장 마감 후"}}
    assert all(d.weekday() < 5 for d in asked)
    got = earnings_fields("AAA", cal, DAY)
    assert got["days_to_earnings"] == 5
    assert earnings_fields("BBB", cal, DAY) == {"next_earnings_date": "3주 내 예정 없음"}


def test_one_failed_day_means_unknown_not_clear():
    def fetch(day):
        if day.day == 28:
            raise OSError("down")
        return _day([])

    cal = fetch_upcoming_earnings(DAY, 10, fetch, pause=0)
    assert cal is None
    assert earnings_fields("AAA", cal, DAY) == {"next_earnings_date": "확인 불가"}


def test_earnings_flag_reaches_the_analysis():
    res = analyze_fundamentals({"next_earnings_date": "2026-12-28", "days_to_earnings": 5})
    assert res["days_to_earnings"] == 5 and "EARNINGS_GAP_RISK_5D" in res["quality_flags"]


def test_turnaround_is_named_and_not_called_a_slowdown():
    res = analyze_fundamentals({"quarterly_eps": [-1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.5]})
    assert res["eps_growth_yoy"] == 50.0 and res["eps_turnaround"] is False
    assert res["eps_trend"].startswith("흑자전환") and "999" not in res["eps_trend"] and "둔화" not in res["eps_trend"]
    assert analyze_fundamentals({"quarterly_eps": [-1.0, 1.0, 1.0, 1.0, 1.0]})["eps_turnaround"] is True


def test_page_uses_the_stage_for_score_and_lists():
    body = HTML.split("function calcSepaPriorityDetail(s) {")[1].split("function calcSepaPriority(s)")[0]
    assert "setupOf(s)" in body and "s.entry_status" not in body
    assert not re.search(r'entry_status === "(NEAR PIVOT|FAILED BREAKOUT|SETUP FORMING)"', HTML.replace('s.entry_status === "NEAR PIVOT" ? "text-blue-700', ""))
    for gone in ("2~3일 만에 밀려", "70% 이상이 실패"):
        assert gone not in HTML
