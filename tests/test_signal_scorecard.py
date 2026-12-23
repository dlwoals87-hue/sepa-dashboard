"""The scorecard only annotates: trades, stops and exits stay as the tracker decided them."""
import copy
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from signal_scorecard import MIN_SAMPLE, QUESTIONS, add_benchmark, build_scorecard, enrich_tracker, load_reference, return_pct
from signal_tracker import update_signal_tracker


def _spy():
    idx = pd.to_datetime(["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"])
    return pd.DataFrame({"Open": [100.0, 101, 102, 103], "Close": [101.0, 102, 105, 110]}, index=idx)


def _closed(r=2.0, **extra):
    return {"ticker": "AAA", "signal_date": "2026-12-15", "entry_date": "2026-12-16", "exit_date": "2026-12-18", "entry_price": 100.0,
            "pivot": 99.0, "r_unit": 7.0, "final_r": r, "status": "CLOSED_WIN" if r > 0 else "CLOSED_LOSS", "rs": 95,
            "regime": "CAUTION", "pattern_status": "VCP_VALIDATED", **extra}


def test_benchmark_uses_the_same_open_and_exit_day_then_freezes():
    sig = _closed()
    add_benchmark(sig, _spy())
    assert (sig["return_pct"], sig["spy_pct"], sig["excess_pct"], sig["spy_final"]) == (14.0, 5.0, 9.0, True)
    later = _spy() * 1.5
    later["Close"] *= 2
    add_benchmark(sig, later)
    assert sig["spy_pct"] == 5.0


def test_open_trade_keeps_updating_and_missing_spy_day_is_skipped():
    sig = {**_closed(), "status": "OPEN", "current_r": 1.0, "last_updated_date": "2026-12-17"}
    add_benchmark(sig, _spy())
    assert (sig["return_pct"], sig["spy_pct"], sig["spy_final"]) == (7.0, 2.0, False)
    sig["last_updated_date"], sig["current_r"] = "2026-12-21", 0.0
    add_benchmark(sig, _spy())
    assert sig["spy_pct"] == 10.0 and sig["excess_pct"] == -10.0
    other = {**_closed(), "exit_date": "2026-12-22"}
    add_benchmark(other, _spy())
    assert "spy_pct" not in other
    assert return_pct({"status": "PENDING_ENTRY"}) is None


def test_groups_wait_for_enough_trades_and_leave_unknown_out():
    sigs = [_closed(r=2.0 if i % 2 else -1.0) for i in range(MIN_SAMPLE - 1)]
    for s in sigs:
        add_benchmark(s, _spy())
    sc = build_scorecard({"signals": sigs})
    assert sc["all"]["closed"] == MIN_SAMPLE - 1 and sc["all"]["enough"] is False
    swing = next(g for g in sc["groups"] if g["question"] == "차트 VCP 판정")
    assert [r["total"] for r in swing["rows"]] == [0, 0]  # no tag: counted on neither side
    extra = _closed(r=-1.0, pattern_status="VCP_CANDIDATE")
    add_benchmark(extra, _spy())
    sc = build_scorecard({"signals": sigs, "control_signals": [extra]})
    assert sc["all"]["enough"] is True
    assert [r["total"] for r in next(g for g in sc["groups"] if g["question"] == "현재 앱의 VCP 판정")["rows"]] == [MIN_SAMPLE - 1, 1]


def test_past_results_cover_every_question_and_add_up(tmp_path):
    ref = load_reference()
    assert list(ref["groups"]) == [q[0] for q in QUESTIONS]
    assert all(sum(r["n"] for r in g["rows"]) <= ref["all"]["n"] for g in ref["groups"].values())
    counts = [s["n"] for s in ref["steps"]]
    assert counts[0] == ref["all"]["n"] and counts == sorted(counts, reverse=True)
    assert {x["n"] for x in ref["exits"]} == {counts[ref["bought_step"]]}
    assert load_reference(str(tmp_path / "none.json")) is None


def test_all_three_needs_every_condition_known():
    tags = {"swing_status": "VCP_TRUE", "fund_badge": "합격 (15%+)"}
    sigs = [_closed(tags=tags), _closed(tags={**tags, "fund_badge": "부분충족"}), _closed(tags={**tags, "fund_badge": "미수집"})]
    group = next(g for g in build_scorecard({"signals": sigs})["groups"] if g["question"] == "차트 VCP + RS 90 + 실적")
    assert [r["total"] for r in group["rows"]] == [1, 1]


def test_enrich_changes_no_trade_field():
    saved = json.load(open(os.path.join(ROOT, "data", "signal_tracker.json"), encoding="utf-8"))
    out = enrich_tracker(copy.deepcopy(saved), [], _spy())
    added = {"tags", "return_pct", "spy_pct", "excess_pct", "spy_final"}
    for key in ("signals", "shadow_signals"):
        for a, b in zip(saved[key], out[key]):
            assert {k: v for k, v in b.items() if k not in added} == {k: v for k, v in a.items() if k not in added}


def _bars(last_close, last_vol):
    idx = pd.bdate_range(end="2026-12-02", periods=60)
    df = pd.DataFrame({"Open": 99.0, "High": 99.5, "Low": 98.0, "Close": 99.0, "Volume": 1e6}, index=idx)
    df.iloc[-1] = [99.0, last_close + 0.5, 98.5, last_close, last_vol]
    return df


def test_control_group_records_only_volume_breakouts_without_vcp(tmp_path):
    def stock(t, pattern, vol):
        return {"ticker": t, "universe_status": "ACTIONABLE", "tt_status": "PASS", "system_rs_rank": 90, "pattern_status": pattern,
                "entry_status": "EOD CONFIRMED" if pattern == "VCP_VALIDATED" else "WATCH", "pivot": 100.0, "vol_ratio": vol,
                "analysis_trade_date": "2026-12-02"}

    stocks = [stock("VCP", "VCP_VALIDATED", 2.0), stock("PLAIN", "VCP_CANDIDATE", 2.0), stock("QUIET", "VCP_CANDIDATE", 1.1),
              stock("BELOW", "VCP_CANDIDATE", 2.0), {**stock("DEAL", "VCP_CANDIDATE", 2.0), "deal_status": "CONFIRMED"}]
    bars = {t: _bars(102.0, 2e6) for t in ("VCP", "PLAIN", "QUIET", "DEAL")}
    bars["BELOW"] = _bars(99.2, 2e6)
    path = str(tmp_path / "t.json")
    run = lambda reg: update_signal_tracker(path, stocks, bars, {"regime": reg, "status": "OK"}, "2026-12-02")
    out = run("CAUTION")
    assert [s["ticker"] for s in out["signals"]] == ["VCP"]
    assert [s["ticker"] for s in out["control_signals"]] == ["PLAIN"]
    assert out["total_signals"] == 1 and out["all_strategy_summary"]["total"] == 1  # the old numbers ignore the control group
    assert [s["ticker"] for s in run("CAUTION")["control_signals"]] == ["PLAIN"]  # same-day rerun adds nothing
