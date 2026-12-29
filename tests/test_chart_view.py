"""Lists and scores follow the chart's VCP verdict; the tracker's own fields stay as they were."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEFAULT_CONFIG
from pivot_entry import chart_view

CFG = DEFAULT_CONFIG["entry"]


def _df(last_close, last_vol):
    c = np.full(80, 98.0)
    c[-1] = last_close
    v = np.full(80, 1e6)
    v[-1] = last_vol
    return pd.DataFrame({"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c, "Volume": v}, index=pd.bdate_range(end="2026-12-24", periods=80))


def _stock(status, **kw):
    return {"tt_status": "PASS", "pivot": 100.0, "pattern_status": "VCP_VALIDATED", "entry_status": "EOD CONFIRMED", "setup_status": "EOD CONFIRMED",
            "swing_vcp": {"status": status}, **kw}


@pytest.mark.parametrize("status, pattern, breakout, near", [
    ("VCP_TRUE", "VCP_VALIDATED", "EOD CONFIRMED", "NEAR PIVOT"),
    ("VCP_PRICE_ONLY", "VCP_REVIEW_REQUIRED", "SETUP FORMING", "SETUP FORMING"),
    ("VCP_FORMING", "VCP_CANDIDATE", "SETUP FORMING", "SETUP FORMING"),
    ("FLAT_BASE", "VCP_CANDIDATE", "SETUP FORMING", "SETUP FORMING"),
    ("VCP_FAIL", "NO_SUPPORTED_PATTERN", "WATCH", "WATCH"),
])
def test_only_a_full_chart_vcp_reaches_the_breakout_lists(status, pattern, breakout, near):
    stock = _stock(status)
    before = dict(stock)
    view = chart_view(stock, _df(102, 2e6), "DEFENSIVE", CFG)
    assert (view["chart_pattern_status"], view["chart_entry_status"]) == (pattern, breakout)
    assert chart_view(stock, _df(98, 1e6), "DEFENSIVE", CFG)["chart_entry_status"] == near
    assert stock == before


def test_market_pause_and_takeovers_are_kept():
    view = chart_view(_stock("VCP_TRUE"), _df(102, 2e6), "RISK_OFF", CFG)
    assert view["chart_entry_status"] == "BLOCKED BY MARKET" and view["chart_setup_status"] == "EOD CONFIRMED"
    view = chart_view(_stock("VCP_TRUE", deal_status="CONFIRMED", entry_status="DEAL PENDING", setup_status="DEAL PENDING"), _df(102, 2e6), "DEFENSIVE", CFG)
    assert view["chart_entry_status"] == view["chart_setup_status"] == "DEAL PENDING"
