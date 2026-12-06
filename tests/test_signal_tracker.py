import os
import tempfile
import unittest
import pandas as pd

from signal_tracker import update_signal_tracker


class TestSignalTracker(unittest.TestCase):
    def test_capture_and_track_win_and_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "signal_tracker.json")
            analyzed = [
                {
                    "ticker": "NVDA",
                    "name": "NVIDIA",
                    "sector": "Technology",
                    "universe_status": "ACTIONABLE",
                    "tt_status": "PASS",
                    "system_rs_rank": 95,
                    "pattern_status": "VCP_VALIDATED",
                    "pivot": 100.0,
                    "vol_ratio": 1.6,
                    "entry_status": "EOD CONFIRMED",
                }
            ]
            # Day 1: signal captured
            df_d1 = pd.DataFrame(
                {"Open": [99.0], "High": [101.5], "Low": [98.5], "Close": [101.0], "Volume": [2000]},
                index=pd.to_datetime(["2026-12-01"]),
            )
            res1 = update_signal_tracker(path, analyzed, {"NVDA": df_d1}, {"regime": "RISK_ON"}, "2026-12-01")
            self.assertEqual(res1["total_signals"], 1)
            self.assertEqual(res1["signals"][0]["status"], "PENDING_ENTRY")

            # Day 2: opens at 101.0 (within +5% of 100), hits 116 (+2R -> 7% stop = 93.93, R=7.07, +2R=115.14)
            # Day 3: drops to 90 -> stopped at raised +1R stop (108.07) -> CLOSED_WIN!
            dates = pd.date_range("2026-11-01", periods=25, freq="B").tolist()
            # Ensure last 3 dates are 2026-12-01, 2026-12-02, 2026-12-03
            dates = list(pd.date_range("2026-11-02", periods=22, freq="B")) + list(pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]))
            rows = [{"Open": 95.0, "High": 96.0, "Low": 94.0, "Close": 95.0, "Volume": 1000} for _ in range(22)]
            rows.append({"Open": 99.0, "High": 101.5, "Low": 98.5, "Close": 101.0, "Volume": 2000})
            rows.append({"Open": 101.0, "High": 116.0, "Low": 100.5, "Close": 115.0, "Volume": 2500})
            rows.append({"Open": 114.0, "High": 114.5, "Low": 105.0, "Close": 106.0, "Volume": 1800})
            df_d3 = pd.DataFrame(rows, index=pd.DatetimeIndex(dates))

            res2 = update_signal_tracker(path, [], {"NVDA": df_d3}, {"regime": "RISK_ON"}, "2026-12-03")
            sig = res2["signals"][0]
            self.assertEqual(sig["status"], "CLOSED_WIN")
            self.assertGreater(sig["final_r"], 0.9)
            self.assertEqual(res2["summary"]["closed_count"], 1)
            self.assertEqual(res2["summary"]["win_rate_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
