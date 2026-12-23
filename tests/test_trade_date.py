"""The dashboard date and breadth rows must name the US session, not the day the job ran."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_pipeline
from signal_tracker import is_us_trading_day


def _frame(days):
    idx = pd.bdate_range("2025-01-01", periods=days)
    close = [100 + i * 0.1 for i in range(days)]
    return pd.DataFrame({"Close": close}, index=idx)


def test_missing_session_is_recomputed_and_saved_rows_are_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spy = _frame(400)
    days = [d.strftime("%Y-%m-%d") for d in spy.index[-252:]]
    gap, today = days[-3], days[-1]
    rows = [{"date": d, "b50": 1.0, "leader_pct": 2.0} for d in days[:-1] if d != gap]
    os.makedirs("data")
    with open("data/market_history.json", "w") as f:
        json.dump(rows, f)

    regime = {"pct_above_50_sma": 55.0, "pct_above_200_sma": 60.0, "leader_tt_pass_pct": 50.0}
    out = run_pipeline.build_breadth_history({"AAA": _frame(400)}, spy, {"AAA"}, {"AAA"}, set(), [], regime, today)
    by_date = {r["date"]: r for r in out}

    assert by_date[gap] == {"date": gap, "b50": 100.0, "b200": 100.0}
    assert by_date[days[-2]] == rows[-1]
    assert by_date[today]["b50"] == 55.0
    assert out[-1]["date"] == today


def test_saved_history_holds_only_us_sessions():
    with open(os.path.join(ROOT, "data", "market_history.json"), encoding="utf-8") as f:
        dates = [r["date"] for r in json.load(f)]
    assert dates == sorted(set(dates))
    assert [d for d in dates if not is_us_trading_day(pd.Timestamp(d).date())] == []


def test_pipeline_date_comes_from_the_market():
    with open(os.path.join(ROOT, "run_pipeline.py"), encoding="utf-8") as f:
        assert "    trade_date = market_trade_date or expected_us_day\n" in f.read()
