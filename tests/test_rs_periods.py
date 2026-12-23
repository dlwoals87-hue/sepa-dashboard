"""1/3/6-month ranks and the RS line are extra information: they must not move the RS score."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import RSConfig
from relative_strength import compute_universe_rs


def _df(path):
    return pd.DataFrame({"Close": path}, index=pd.bdate_range("2025-01-01", periods=len(path)))


def _universe():
    n = 300
    steady = [100 * 1.002 ** i for i in range(n)]
    fading = [100 * 1.004 ** min(i, 265) * 0.995 ** max(0, i - 265) for i in range(n)]
    waking = [100 * 0.999 ** min(i, 278) * 1.01 ** max(0, i - 278) for i in range(n)]
    flat = [100.0] * n
    spy = _df([100 * 1.0005 ** i for i in range(n)])
    return {"SPY": spy, "STEADY": _df(steady), "FADING": _df(fading), "WAKING": _df(waking), "FLAT": _df(flat)}, spy


def test_periods_and_rs_line_show_direction():
    ohlcv, spy = _universe()
    rs = compute_universe_rs(ohlcv, spy, RSConfig())
    assert rs["WAKING"]["rs_1m_rank"] == 99 and rs["WAKING"]["rs_6m_rank"] < 99
    assert rs["FADING"]["rs_1m_rank"] < rs["FADING"]["rs_6m_rank"]
    assert rs["FADING"]["rs_line_6w_pct"] < 0
    assert rs["STEADY"]["rs_line_6w_pct"] > 0 and rs["STEADY"]["rs_line_13w_pct"] > 0
    assert rs["FLAT"]["rs_line_6w_pct"] < 0
    close, base = ohlcv["STEADY"]["Close"], spy["Close"]
    want = (close.iloc[-1] / base.iloc[-1]) / (close.iloc[-31] / base.iloc[-31]) * 100 - 100
    assert rs["STEADY"]["rs_line_6w_pct"] == round(want, 1)


def test_score_does_not_use_the_one_month_return():
    ohlcv, spy = _universe()
    base = {t: r["system_rs_rank"] for t, r in compute_universe_rs(ohlcv, spy, RSConfig()).items()}
    changed = {t: r["system_rs_rank"] for t, r in compute_universe_rs(ohlcv, spy, RSConfig(days_1m=5)).items()}
    assert base == changed


def test_missing_benchmark_leaves_the_line_empty():
    ohlcv, _ = _universe()
    rs = compute_universe_rs(ohlcv, None, RSConfig())
    assert rs["STEADY"]["rs_line_6w_pct"] is None and rs["STEADY"]["rs_line_13w_pct"] is None
