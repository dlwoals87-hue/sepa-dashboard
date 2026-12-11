import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from vcp_chart_vision import (
    analyze_vcp_chart_image,
    evaluate_top_vcp_charts,
    render_vcp_chart_image,
    select_top_vcp_candidates,
)


def _make_textbook_vcp_df(n: int = 75) -> pd.DataFrame:
    """Create a synthetic 75-day textbook VCP: wide T1 -> medium T2 -> tight T3 + volume dry-up."""
    idx = pd.date_range("2026-06-01", periods=n, freq="B")
    closes = []
    opens = []
    highs = []
    lows = []
    vols = []

    for i in range(n):
        if i < 25:
            # T1: -20% pullback & recovery around 100 -> 80 -> 99
            phase = np.sin((i / 25.0) * np.pi)
            c = 100.0 - 18.0 * phase
            o = c - 0.6 if i > 12 else c + 0.6
            h = max(o, c) + 0.7
            l = min(o, c) - 0.7
            v = 1_600_000.0
        elif i < 50:
            # T2: -10% pullback & recovery 99 -> 89 -> 99.5
            phase = np.sin(((i - 25) / 25.0) * np.pi)
            c = 99.5 - 9.0 * phase
            o = c - 0.35 if i > 37 else c + 0.35
            h = max(o, c) + 0.45
            l = min(o, c) - 0.45
            v = 1_100_000.0
        else:
            # T3: very tight shelf near 99.0 ~ 100.2 with clean wicks and dry volume
            c = 99.3 + 0.35 * np.sin((i - 50) * 0.6)
            o = c - 0.15
            h = max(o, c) + 0.20
            l = min(o, c) - 0.20
            v = 450_000.0
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        vols.append(v)

    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=idx,
    )


def _make_upper_wick_messy_df(n: int = 75) -> pd.DataFrame:
    """Create a 75-day chart where the right half has tall upper-wick rejections & overhead chop."""
    df = _make_textbook_vcp_df(n).copy()
    for i in range(n // 2, n):
        base_c = 96.0 + (i % 3) * 0.5
        base_o = base_c + 0.4
        df.iloc[i, df.columns.get_loc("Open")] = base_o
        df.iloc[i, df.columns.get_loc("Close")] = base_c
        # Tall upper wicks every other bar hitting 103.5 ceiling and failing
        df.iloc[i, df.columns.get_loc("High")] = 103.8 if (i % 2 == 0) else base_o + 2.8
        df.iloc[i, df.columns.get_loc("Low")] = base_c - 0.5
        df.iloc[i, df.columns.get_loc("Volume")] = 1_800_000.0
    return df


class TestVcpChartVision(unittest.TestCase):
    def test_textbook_beats_messy_upper_wick_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            good_png = str(Path(tmp) / "GOOD.png")
            bad_png = str(Path(tmp) / "BAD.png")

            render_vcp_chart_image(_make_textbook_vcp_df(), "GOOD", good_png, pivot_price=100.5)
            render_vcp_chart_image(_make_upper_wick_messy_df(), "BAD", bad_png, pivot_price=103.8)

            good_res = analyze_vcp_chart_image(good_png)
            bad_res = analyze_vcp_chart_image(bad_png)

            self.assertGreater(good_res["visual_score"], bad_res["visual_score"] + 15.0)
            self.assertGreaterEqual(good_res["visual_score"], 75.0)
            self.assertIn("매끄러운 우측 수축", good_res["visual_flags"])
            self.assertIn("윗꼬리 깔끔", good_res["visual_flags"])

            self.assertLess(bad_res["visual_subscores"]["wick_cleanliness"], 65.0)
            self.assertTrue(any("윗꼬리 난무" in f for f in bad_res["visual_flags"]))

    def test_evaluate_top_vcp_charts_limits_top_n_and_cleans_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            chart_dir = Path(tmp) / "vcp_charts"
            chart_dir.mkdir(parents=True, exist_ok=True)
            stale_file = chart_dir / "STALE_OLD.png"
            stale_file.write_bytes(b"stale")

            stocks = []
            ohlcv_map = {}
            df_good = _make_textbook_vcp_df()
            for i in range(25):
                t = f"STK{i:02d}"
                stocks.append({
                    "ticker": t,
                    "tt_status": "PASS",
                    "pattern_status": "VCP_VALIDATED" if i < 15 else "VCP_CANDIDATE",
                    "system_rs_rank": 99 - i,
                    "pivot": 100.5,
                })
                ohlcv_map[t] = df_good

            selected = select_top_vcp_candidates(stocks, top_n=20)
            self.assertEqual(len(selected), 20)

            res = evaluate_top_vcp_charts(stocks, ohlcv_map, out_dir=str(chart_dir), top_n=20)
            self.assertEqual(len(res), 20)
            self.assertFalse(stale_file.exists())
            self.assertIn("visual_vcp", stocks[0])
            self.assertNotIn("visual_vcp", stocks[24])
            self.assertTrue((chart_dir / "STK00.png").exists())


if __name__ == "__main__":
    unittest.main()
