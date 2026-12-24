"""Sessions no run evaluated are made up for later, with exactly the result of a punctual run, and closed days are not 'missing'."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import signal_tracker as st
from run_pipeline import count_late_stocks
from signal_backfill import analyze_session, find_unscheduled_closures
from signal_tracker import is_us_trading_day, sessions_to_backfill, update_signal_tracker


@pytest.fixture(autouse=True)
def _restore_closures():
    before = set(st.UNSCHEDULED_CLOSURES)
    yield
    st.UNSCHEDULED_CLOSURES.clear()
    st.UNSCHEDULED_CLOSURES.update(before)


def _frame(days, closes, vol=1e6):
    c = np.asarray(closes, float)
    return pd.DataFrame({"Open": c * 0.995, "High": c * 1.005, "Low": c * 0.985, "Close": c, "Volume": np.full(len(c), float(vol))}, index=days)


def _market(days):
    """40 drifting stocks, and LEAD, which leads, rests in a tight base and breaks out on volume 4 sessions before the end."""
    n, rng, out = len(days), np.random.default_rng(1), {}
    for k in range(40):
        out[f"X{k}"] = _frame(days, 50 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, n))))
    rise = np.linspace(40, 100, n - 64)
    base = 100 - np.concatenate([np.linspace(0, 14, 12), np.linspace(14, 2, 12), np.linspace(2, 9, 10), np.linspace(9, 1.5, 10), np.linspace(1.5, 4, 8), np.linspace(4, 1, 8)])
    lead = _frame(days, np.concatenate([rise, base, [103, 104, 105, 106]]))
    lead.iloc[-4, lead.columns.get_loc("Volume")] = 3e6
    out["LEAD"] = lead
    for s in ("SPY", "QQQ", "IWM"):
        out[s] = _frame(days, np.linspace(400, 500, n))
    return out


RECORDS = lambda m: [{"ticker": t, "name": t, "exchange": "NYSE", "security_type": "COMMON", "eps_ttm": 1.0} for t in m if t not in ("SPY", "QQQ", "IWM")]


def _sessions(n=330, end="2026-12-04"):
    return pd.DatetimeIndex([d for d in pd.bdate_range(end=end, periods=n + 20) if is_us_trading_day(d.date())][-n:])


def _run(path, stocks, bars, day, regime="CAUTION", **kw):
    hist = {d.strftime("%Y-%m-%d"): regime for d in bars["SPY"].index}
    return update_signal_tracker(path, stocks, bars, {"regime": regime, "status": "OK", "regime_history": hist}, day, **kw)


def test_only_unseen_recent_sessions_are_made_up_for():
    days = ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"]
    done = ["2026-12-15", "2026-12-16", "2026-12-21"]
    assert sessions_to_backfill({"evaluated_sessions": done}, days, "2026-12-22") == ["2026-12-17", "2026-12-18"]
    assert sessions_to_backfill({}, days, "2026-12-22") == []
    assert sessions_to_backfill({"evaluated_sessions": ["2026-12-18"]}, days, "2026-12-21") == []  # never before the first known one


@pytest.mark.parametrize("regime", ["CAUTION", "RISK_OFF"])
def test_late_capture_equals_a_punctual_run(tmp_path, regime):
    days = _sessions()
    bars = _market(days)
    d = [x.strftime("%Y-%m-%d") for x in days]
    key = "shadow_signals" if regime == "RISK_OFF" else "signals"
    look = lambda day: analyze_session(day, RECORDS(bars), bars, regime, {}, {})
    upto = lambda day: {t: f[f.index <= day] for t, f in bars.items()}
    assert "LEAD" in [s["ticker"] for s in look(d[-4])]
    # punctual: one run per session, each seeing only its own past
    on_time = str(tmp_path / "a.json")
    for day in d[-5:]:
        a = _run(on_time, look(day), upto(day), day, regime)
    # late: nothing ran on the breakout day
    late = str(tmp_path / "b.json")
    _run(late, look(d[-5]), upto(d[-5]), d[-5], regime)
    saved = json.load(open(late, encoding="utf-8"))
    missed = sessions_to_backfill(saved, d, d[-1])
    assert missed == d[-4:-1]
    b = _run(late, look(d[-1]), bars, d[-1], regime, missed_sessions=[{"date": x, "regime": regime, "stocks": look(x)} for x in missed])
    assert [s["ticker"] for s in a[key]] == ["LEAD"]
    marks = ("late_capture", "captured_on", "tags")
    strip = lambda rows: [{k: v for k, v in s.items() if k not in marks} for s in rows]
    for k in ("signals", "shadow_signals", "control_signals"):
        assert strip(a[k]) == strip(b[k])
    assert b[key][0]["late_capture"] and b[key][0]["signal_date"] == d[-4] and b[key][0]["status"] == "OPEN"
    assert a["evaluated_sessions"] == b["evaluated_sessions"]
    assert sessions_to_backfill(b, d, d[-1]) == []


def test_a_day_with_stale_indexes_is_not_marked_as_seen(tmp_path):
    days = _sessions()
    bars, day = _market(days), days[-1].strftime("%Y-%m-%d")
    out = _run(str(tmp_path / "t.json"), [], bars, day, allow_new_signals=False)
    assert day not in out["evaluated_sessions"]


def test_position_held_that_day_is_not_bought_twice(tmp_path):
    days = _sessions()
    bars, d = _market(days), [x.strftime("%Y-%m-%d") for x in days]
    path = str(tmp_path / "t.json")
    old = {"signal_id": "SIG-old", "ticker": "LEAD", "signal_date": d[-10], "entry_date": d[-9], "exit_date": d[-2], "status": "CLOSED_WIN", "final_r": 1.0}
    json.dump({"signals": [old], "evaluated_sessions": [d[-5]]}, open(path, "w"))
    out = _run(path, [], bars, d[-1], missed_sessions=[{"date": d[-4], "regime": "CAUTION", "stocks": analyze_session(d[-4], RECORDS(bars), bars, "CAUTION", {}, {})}])
    assert out["signals"] == [old]


def _many(days, drop=None, share=1.0):
    f = {s: _frame(days, np.linspace(100, 110, len(days))) for s in ("SPY", "QQQ", "IWM")}
    f.update({f"S{k}": _frame(days, np.linspace(20, 22, len(days))) for k in range(300)})
    if drop:
        for k, s in enumerate(list(f)):
            if s in ("SPY", "QQQ", "IWM") or k < 3 + 300 * share:
                f[s] = f[s][f[s].index != drop]
    return f


def test_closure_needs_the_whole_market_to_be_silent():
    days = _sessions(60)
    gone = days[-5]
    assert find_unscheduled_closures(_many(days), is_us_trading_day) == set()
    assert find_unscheduled_closures(_many(days, gone), is_us_trading_day) == {gone.strftime("%Y-%m-%d")}
    assert find_unscheduled_closures(_many(days, gone, share=0.5), is_us_trading_day) == set()  # half the stocks traded: a data gap
    assert find_unscheduled_closures(_many(days, days[-1]), is_us_trading_day) == set()  # newest day may just be late
    one = _many(days)
    one["SPY"] = one["SPY"][one["SPY"].index != gone]
    assert find_unscheduled_closures(one, is_us_trading_day) == set()


def test_tracking_continues_over_an_unscheduled_closure(tmp_path):
    days = _sessions()
    closed = days[-3]
    bars = {t: f[f.index != closed] for t, f in _market(days).items()}
    d = [x.strftime("%Y-%m-%d") for x in days]
    look = analyze_session(d[-4], RECORDS(bars), bars, "CAUTION", {}, {})
    upto = {t: f[f.index <= d[-4]] for t, f in bars.items()}
    stuck, fixed = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    for p in (stuck, fixed):
        assert _run(p, look, upto, d[-4])["signals"][0]["status"] == "PENDING_ENTRY"
    assert _run(stuck, [], bars, d[-1])["signals"][0]["tracking_delayed"]  # the old behaviour
    st.register_closures([d[-3]])
    sig = _run(fixed, [], bars, d[-1])["signals"][0]
    assert sig["status"] == "OPEN" and sig["entry_date"] == d[-2] and "tracking_delayed" not in sig


def test_known_closure_is_not_a_trading_day():
    assert not is_us_trading_day(pd.Timestamp("2025-01-09").date())
    assert is_us_trading_day(pd.Timestamp("2025-01-10").date())


def test_a_half_delivered_session_is_evaluated_by_the_next_run(tmp_path):
    days = _sessions()
    bars = _market(days)
    d = [x.strftime("%Y-%m-%d") for x in days]
    names = [t for t in bars if t not in ("SPY", "QQQ", "IWM")]
    recs = [{"ticker": t} for t in names]
    late = {t: f[f.index < days[-1]] if t in names else f for t, f in bars.items()}
    assert count_late_stocks(recs, bars, d[-1]) == 0
    assert count_late_stocks(recs, late, d[-1]) == len(names)
    p = str(tmp_path / "t.json")
    _run(p, [], bars, d[-2])
    assert d[-1] not in _run(p, [], late, d[-1], allow_new_signals=False)["evaluated_sessions"]
    assert d[-1] in _run(p, [], bars, d[-1])["evaluated_sessions"]
