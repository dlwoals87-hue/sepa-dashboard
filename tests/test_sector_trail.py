"""The sector trail uses each day's own ranks, the same stocks on all three days, and changes nothing else."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import RSConfig
from relative_strength import compute_universe_rs
from sector_trail import build_sector_trail

N = 320
IDX = pd.bdate_range(end="2026-12-28", periods=N)
DAY = "2026-12-28"


def _df(path):
    return pd.DataFrame({"Close": path}, index=IDX[-len(path):])


def _market():
    ohlcv, stocks = {"SPY": _df([100.0] * N)}, []
    for i in range(20):  # weak until ten sessions ago, then the strongest group
        ohlcv[f"UP{i}"] = _df([100 * 0.999 ** min(k, N - 11) * 1.12 ** max(0, k - (N - 11)) * (1 + i / 1e4) for k in range(N)])
        stocks.append({"ticker": f"UP{i}", "sector": "Energy", "industry": "Oil"})
    for i in range(60):
        ohlcv[f"MID{i}"] = _df([100 * (1 + (i + 1) / 1e5) ** k for k in range(N)])
        stocks.append({"ticker": f"MID{i}", "sector": "Finance", "industry": "Banks" if i < 50 else "Tiny"})
    ohlcv["NEW"] = _df([100.0] * 255)  # too young to have a rank four weeks ago
    stocks.append({"ticker": "NEW", "sector": "Energy", "industry": "Oil"})
    ohlcv["ODD"] = _df([100.0] * N)
    stocks.append({"ticker": "ODD", "sector": "Unknown", "industry": "Unknown"})
    rs = compute_universe_rs(ohlcv, ohlcv["SPY"], RSConfig())
    for s in stocks:
        s.update(rs.get(s["ticker"], {}))
    return ohlcv, stocks


def test_sector_rise_is_seen_on_its_own_days():
    ohlcv, stocks = _market()
    before = [dict(s) for s in stocks]
    out = build_sector_trail(ohlcv, ohlcv["SPY"], stocks, DAY, RSConfig())
    assert out["dates"] == ["2026-11-30", "2026-12-14", DAY]
    energy = next(s for s in out["sectors"] if s["name"] == "Energy")
    assert energy["pct"][0] == 0 and energy["pct"][2] > 60
    assert out["sectors"][0] is energy
    assert stocks == before


def test_same_stocks_on_all_days_and_small_groups_left_out():
    ohlcv, stocks = _market()
    assert next(s for s in stocks if s["ticker"] == "NEW").get("system_rs_rank") is not None
    out = {s["name"]: s for s in build_sector_trail(ohlcv, ohlcv["SPY"], stocks, DAY, RSConfig())["sectors"]}
    assert out["Energy"]["count"] == 20
    assert "Unknown" not in out
    assert out["Finance"]["count"] == 60
    assert [i["name"] for i in out["Finance"]["industries"]] == ["Banks"]


def test_every_counted_stock_is_listed_and_the_list_adds_up_to_the_share():
    ohlcv, stocks = _market()
    now = {s["ticker"]: s.get("system_rs_rank") for s in stocks}
    for s in build_sector_trail(ohlcv, ohlcv["SPY"], stocks, DAY, RSConfig())["sectors"]:
        listed = s["stocks"]
        assert len({x[0] for x in listed}) == len(listed) == s["count"]
        assert [x[3] for x in listed] == sorted((now[x[0]] for x in listed), reverse=True)
        for k in range(3):
            assert int(100 * sum(x[k + 1] >= 80 for x in listed) / len(listed) + 0.5) == s["pct"][k]
        if s["name"] == "Finance":  # the ten in an industry too small to show are still listed
            assert {f"MID{i}" for i in range(50, 60)} <= {x[0] for x in listed}


def test_holiday_falls_back_to_the_session_before():
    ohlcv, stocks = _market()
    ohlcv = {t: df[df.index != "2026-11-30"] for t, df in ohlcv.items()}
    assert build_sector_trail(ohlcv, ohlcv["SPY"], stocks, DAY, RSConfig())["dates"][0] == "2026-11-27"


def test_both_pages_show_the_shared_rule():
    pages = [open(os.path.join(ROOT, f), encoding="utf-8").read() for f in ("index.html", "investment_dashboard_v2.html")]
    assert pages[0] == pages[1]
    for text in ("구간 기준: RS 80 이상 종목의 비중", "40% 이상", "25~39%", "25% 미만", "renderSectorTrail("):
        assert text in pages[0]
