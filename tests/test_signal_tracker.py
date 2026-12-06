import json
import os
import subprocess
import tempfile
import unittest
import pandas as pd

from signal_tracker import update_signal_tracker


class TestSignalTracker(unittest.TestCase):
    def _sample_stock(self, ticker="NVDA", pivot=100.0):
        return {
            "ticker": ticker,
            "name": ticker,
            "sector": "Technology",
            "universe_status": "ACTIONABLE",
            "tt_status": "PASS",
            "system_rs_rank": 95,
            "pattern_status": "VCP_VALIDATED",
            "pivot": pivot,
            "vol_ratio": 1.6,
            "entry_status": "EOD CONFIRMED",
        }

    def test_01_capture_and_track_win_and_tt_dropout_preserved(self):
        """Tests capture, TT dropout (analyzed=[] on later days), same-day +2R partial exit, and raised +1R stop exit."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "signal_tracker.json")
            df_d1 = pd.DataFrame(
                {"Open": [99.0], "High": [101.5], "Low": [98.5], "Close": [101.0], "Volume": [2000]},
                index=pd.to_datetime(["2026-12-01"]),
            )
            res1 = update_signal_tracker(path, [self._sample_stock()], {"NVDA": df_d1}, {"regime": "RISK_ON"}, "2026-12-01")
            self.assertEqual(res1["total_signals"], 1)
            self.assertEqual(res1["signals"][0]["status"], "PENDING_ENTRY")

            dates = list(pd.date_range("2026-11-02", periods=22, freq="B")) + list(pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]))
            rows = [{"Open": 95.0, "High": 96.0, "Low": 94.0, "Close": 95.0, "Volume": 1000} for _ in range(22)]
            rows.append({"Open": 99.0, "High": 101.5, "Low": 98.5, "Close": 101.0, "Volume": 2000})
            rows.append({"Open": 101.0, "High": 116.0, "Low": 100.5, "Close": 115.0, "Volume": 2500})
            rows.append({"Open": 114.0, "High": 114.5, "Low": 105.0, "Close": 106.0, "Volume": 1800})
            df_d3 = pd.DataFrame(rows, index=pd.DatetimeIndex(dates))

            # Even with analyzed=[], held NVDA is tracked to exit!
            res2 = update_signal_tracker(path, [], {"NVDA": df_d3}, {"regime": "RISK_ON"}, "2026-12-03")
            sig = res2["signals"][0]
            self.assertEqual(sig["status"], "CLOSED_WIN")
            self.assertGreater(sig["final_r"], 1.3)  # 1/3 at +2R (0.67R) + 2/3 at +1R (0.67R) = +1.33R
            self.assertEqual(res2["summary"]["closed_count"], 1)

    def test_02_same_day_entry_2r_and_3r_partial_profits(self):
        """Scenario 1 & 4: Entry day hitting +2R and +3R executes partial exits and updates rem_weight/realized_r_sum."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-1", "signal_date": "2026-01-02", "ticker": "AAA",
                    "regime": "RISK_ON", "rs": 92, "pivot": 100.0, "status": "PENDING_ENTRY",
                    "last_updated_date": "2026-01-02", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [99.0, 100.0], "High": [101.0, 122.0], "Low": [98.0, 99.0], "Close": [100.5, 120.0], "Volume": [1e6, 2e6]},
                index=pd.to_datetime(["2026-01-02", "2026-01-03"]),
            )
            res = update_signal_tracker(path, [], {"AAA": df}, {"regime": "RISK_ON"}, "2026-01-03")
            sig = res["signals"][0]
            self.assertEqual(sig["status"], "OPEN")
            self.assertTrue(sig["hit_2r"])
            self.assertTrue(sig["hit_3r"])
            self.assertLess(sig["rem_weight"], 0.4)
            self.assertGreater(sig["realized_r_sum"], 1.5)
            acts = [e["action"] for e in sig["events"]]
            self.assertIn("PARTIAL_2R", acts)
            self.assertIn("PARTIAL_3R", acts)

    def test_03_gap_down_below_stop_fills_at_open_not_stop(self):
        """Scenario 2: Gap down open below stop_price fills at actual Open."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-GAP", "signal_date": "2026-01-02", "ticker": "GAP",
                    "regime": "RISK_ON", "rs": 90, "pivot": 100.0, "status": "OPEN",
                    "entry_date": "2026-01-03", "entry_price": 100.0, "initial_stop": 93.0,
                    "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                    "last_updated_date": "2026-01-03", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [86.0], "High": [88.0], "Low": [85.0], "Close": [87.0], "Volume": [1e6]},
                index=pd.to_datetime(["2026-01-06"]),
            )
            res = update_signal_tracker(path, [], {"GAP": df}, {"regime": "RISK_ON"}, "2026-01-06")
            sig = res["signals"][0]
            self.assertEqual(sig["status"], "CLOSED_LOSS")
            self.assertEqual(sig["exit_price"], 86.0)
            self.assertEqual(sig["final_r"], -2.0)

    def test_04_same_bar_stop_and_target_conservative_stop_first(self):
        """Scenario 3: When both stop_px and +2R target lie inside same daily bar, conservative stop triggers first."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-BOTH", "signal_date": "2026-01-02", "ticker": "BOTH",
                    "regime": "RISK_ON", "rs": 90, "pivot": 100.0, "status": "OPEN",
                    "entry_date": "2026-01-03", "entry_price": 100.0, "initial_stop": 93.0,
                    "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                    "last_updated_date": "2026-01-03", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [101.0], "High": [125.0], "Low": [92.0], "Close": [110.0], "Volume": [1e6]},
                index=pd.to_datetime(["2026-01-06"]),
            )
            res = update_signal_tracker(path, [], {"BOTH": df}, {"regime": "RISK_ON"}, "2026-01-06")
            sig = res["signals"][0]
            self.assertEqual(sig["status"], "CLOSED_LOSS")
            self.assertEqual(sig["exit_price"], 93.0)
            self.assertFalse(sig.get("hit_2r", False))

    def test_05_idempotent_same_day_and_anti_lookahead(self):
        """Scenario 7 & 8 & 13 & 14: Same-day rerun does not duplicate; future bars > trade_date blocked; invalid bars ignored."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st.json")
            df = pd.DataFrame(
                {
                    "Open": [99.0, 100.0, 120.0],
                    "High": [101.0, 104.0, 130.0],
                    "Low": [98.0, 99.5, 119.0],
                    "Close": [100.5, 103.0, 128.0],
                    "Volume": [1e6, 2e6, 3e6],
                },
                index=pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-06"]),
            )
            # Day 1 twice -> still 1 signal
            update_signal_tracker(path, [self._sample_stock("DUP", 100.0)], {"DUP": df}, {"regime": "RISK_ON"}, "2026-01-02")
            r1 = update_signal_tracker(path, [self._sample_stock("DUP", 100.0)], {"DUP": df}, {"regime": "RISK_ON"}, "2026-01-02")
            self.assertEqual(r1["total_signals"], 1)
            self.assertEqual(r1["signals"][0]["status"], "PENDING_ENTRY")

            # Day 2 (2026-01-03): must NOT see 2026-01-06 bar
            r2 = update_signal_tracker(path, [], {"DUP": df}, {"regime": "RISK_ON"}, "2026-01-03")
            self.assertEqual(r2["signals"][0]["last_updated_date"], "2026-01-03")
            self.assertEqual(r2["signals"][0]["current_price"], 103.0)

            # Invalid/NaN bar on 2026-01-07 ignored
            df_nan = df.copy()
            df_nan.loc[pd.to_datetime("2026-01-07")] = {"Open": float("nan"), "High": 100.0, "Low": 90.0, "Close": 95.0, "Volume": 0}
            r3 = update_signal_tracker(path, [], {"DUP": df_nan}, {"regime": "RISK_ON"}, "2026-01-07")
            self.assertEqual(r3["signals"][0]["last_updated_date"], "2026-01-06")

    def test_06_over_500_permanent_retention_and_corrupt_json_backup(self):
        """Scenario 9 & 10: >500 records preserved permanently; corrupt JSON backed up & raises instead of wiping."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st550.json")
            old_open = {
                "signal_id": "OLD_OPEN", "signal_date": "2025-01-01", "ticker": "OLDOPEN",
                "status": "OPEN", "entry_price": 100.0, "stop_price": 93.0, "r_unit": 7.0,
                "last_updated_date": "2026-01-01", "events": []
            }
            filler = [{"signal_id": f"F{i}", "signal_date": "2026-01-01", "ticker": f"T{i}", "status": "CLOSED_WIN", "final_r": 1.0} for i in range(520)]
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": filler + [old_open]}, f)

            res = update_signal_tracker(path, [self._sample_stock("NEW1", 50.0)], {}, {"regime": "RISK_ON"}, "2026-01-02")
            self.assertEqual(res["total_signals"], 522)
            self.assertIn("OLD_OPEN", {s["signal_id"] for s in res["signals"]})

            # Corrupt JSON test: must raise and create .bak without overwriting original
            corrupt_path = os.path.join(tmp, "corrupt.json")
            with open(corrupt_path, "w", encoding="utf-8") as f:
                f.write("{broken json")
            with self.assertRaises(RuntimeError):
                update_signal_tracker(corrupt_path, [], {}, {"regime": "RISK_ON"}, "2026-01-02")
            baks = [fn for fn in os.listdir(tmp) if fn.startswith("corrupt.json.corrupt.") and fn.endswith(".bak")]
            self.assertEqual(len(baks), 1)

    def test_07_html_simulator_chronological_equity_and_constraints(self):
        """Scenario 6 & 12 & 15: Verify HTML simulateCapitalAllocation chronological order, maxPos/noCash, and realized_r_sum."""
        html_path = os.path.join(os.path.dirname(__file__), "..", "investment_dashboard_v2.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        start = html.index("    function _getPointInTimePrice(")
        end = html.index("    let simTlChartInst = null;")
        js_fn = html[start:end]

        test_js = js_fn + """
        const stocks = [];
        // 1. Overlapping dates: A(01-02 -> 01-10) & B(01-04 -> 01-06) must record B(01-06) BEFORE A(01-10)
        const sim1 = simulateCapitalAllocation([
          { signal_date: "2026-01-01", entry_date: "2026-01-02", exit_date: "2026-01-10", ticker: "A", entry_price: 100, initial_stop: 93, status: "CLOSED_WIN", final_r: 2.0 },
          { signal_date: "2026-01-03", entry_date: "2026-01-04", exit_date: "2026-01-06", ticker: "B", entry_price: 100, initial_stop: 93, status: "CLOSED_LOSS", final_r: -1.0 },
        ], 100000000, 0.5, 25, 4, 1400);
        if (sim1.eqCurve[1].date !== "2026-01-06" || sim1.eqCurve[2].date !== "2026-01-10") {
          throw new Error("eqCurve chronological inversion: " + JSON.stringify(sim1.eqCurve));
        }
        // 2. Max position cap (maxPos=1 -> 2nd open skipped)
        const sim2 = simulateCapitalAllocation([
          { signal_date: "2026-01-01", entry_date: "2026-01-02", ticker: "O1", entry_price: 100, initial_stop: 93, current_price: 114, rem_weight: 0.6667, realized_r_sum: 0.6666, status: "OPEN" },
          { signal_date: "2026-01-03", entry_date: "2026-01-04", ticker: "O2", entry_price: 100, initial_stop: 93, current_price: 100, status: "OPEN" },
        ], 100000000, 0.5, 25, 1, 1400);
        if (sim2.enriched[1].status !== "SKIPPED_MAX_POS") {
          throw new Error("Expected SKIPPED_MAX_POS, got " + sim2.enriched[1].status);
        }
        // Verify realized_r_sum included in OPEN position unrealized/total PnL
        if (!(sim2.enriched[0].sim_pnl_krw > 900000)) {
          throw new Error("Expected partial realized_r_sum included in OPEN PnL: " + sim2.enriched[0].sim_pnl_krw);
        }
        console.log("JS_SIM_OK");
        """
        proc = subprocess.run(["node", "-e", test_js], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("JS_SIM_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
