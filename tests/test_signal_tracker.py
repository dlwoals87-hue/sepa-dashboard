import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
import pandas as pd

from config import MarketRegimeConfig
from market_regime import build_regime_history, compute_prior_regime, evaluate_market_regime
from unittest.mock import patch
from run_pipeline import execute_tracker_update_safe, recover_missing_held_ohlcv
from signal_tracker import (
    get_latest_completed_us_trading_day,
    is_us_trading_day,
    update_signal_tracker,
    validate_index_freshness,
    validate_index_sufficiency,
    validate_spy_freshness,
)


class TestSignalTracker(unittest.TestCase):
    def _sample_stock(self, ticker="NVDA", pivot=100.0, rs=95, vol_ratio=1.6):
        return {
            "ticker": ticker,
            "name": ticker,
            "sector": "Technology",
            "universe_status": "ACTIONABLE",
            "tt_status": "PASS",
            "system_rs_rank": rs,
            "pattern_status": "VCP_VALIDATED",
            "pivot": pivot,
            "vol_ratio": vol_ratio,
            "entry_status": "EOD CONFIRMED",
        }

    def test_01_capture_and_track_win_and_tt_dropout_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "signal_tracker.json")
            df_d1 = pd.DataFrame(
                {"Open": [99.0], "High": [101.5], "Low": [98.5], "Close": [101.0], "Volume": [2000]},
                index=pd.to_datetime(["2026-12-01"]),
            )
            res1 = update_signal_tracker(path, [self._sample_stock()], {"NVDA": df_d1}, {"regime": "RISK_ON"}, "2026-12-01")
            self.assertEqual(res1["total_signals"], 1)
            self.assertEqual(res1["signals"][0]["status"], "PENDING_ENTRY")

            dates = list(pd.date_range("2026-11-02", periods=21, freq="B")) + list(pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]))
            rows = [{"Open": 95.0, "High": 96.0, "Low": 94.0, "Close": 95.0, "Volume": 1000} for _ in range(21)]
            rows.append({"Open": 99.0, "High": 101.5, "Low": 98.5, "Close": 101.0, "Volume": 2000})
            rows.append({"Open": 101.0, "High": 116.0, "Low": 100.5, "Close": 115.0, "Volume": 2500})
            rows.append({"Open": 114.0, "High": 114.5, "Low": 105.0, "Close": 106.0, "Volume": 1800})
            df_d3 = pd.DataFrame(rows, index=pd.DatetimeIndex(dates))

            res2 = update_signal_tracker(path, [], {"NVDA": df_d3}, {"regime": "RISK_ON"}, "2026-12-03")
            sig = res2["signals"][0]
            self.assertEqual(sig["status"], "CLOSED_WIN")
            self.assertGreater(sig["final_r"], 1.3)
            self.assertEqual(res2["summary"]["closed_count"], 1)

    def test_02_same_day_entry_2r_and_3r_partial_profits(self):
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

    def test_03_gap_down_below_stop_fills_at_open_not_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-GAP", "signal_date": "2026-01-02", "ticker": "GAP",
                    "regime": "RISK_ON", "rs": 90, "pivot": 100.0, "status": "OPEN",
                    "entry_date": "2026-01-02", "entry_price": 100.0, "initial_stop": 93.0,
                    "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                    "last_updated_date": "2026-01-02", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [86.0], "High": [88.0], "Low": [85.0], "Close": [87.0], "Volume": [1e6]},
                index=pd.to_datetime(["2026-01-05"]),
            )
            res = update_signal_tracker(path, [], {"GAP": df}, {"regime": "RISK_ON"}, "2026-01-05")
            sig = res["signals"][0]
            self.assertEqual(sig["status"], "CLOSED_LOSS")
            self.assertEqual(sig["exit_price"], 86.0)
            self.assertEqual(sig["final_r"], -2.0)

    def test_04_same_bar_stop_and_target_conservative_stop_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-BOTH", "signal_date": "2026-01-02", "ticker": "BOTH",
                    "regime": "RISK_ON", "rs": 90, "pivot": 100.0, "status": "OPEN",
                    "entry_date": "2026-01-02", "entry_price": 100.0, "initial_stop": 93.0,
                    "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                    "last_updated_date": "2026-01-02", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [101.0], "High": [125.0], "Low": [92.0], "Close": [110.0], "Volume": [1e6]},
                index=pd.to_datetime(["2026-01-05"]),
            )
            res = update_signal_tracker(path, [], {"BOTH": df}, {"regime": "RISK_ON"}, "2026-01-05")
            sig = res["signals"][0]
            self.assertEqual(sig["status"], "CLOSED_LOSS")
            self.assertEqual(sig["exit_price"], 93.0)
            self.assertFalse(sig.get("hit_2r", False))

    def test_05_idempotent_same_day_anti_lookahead_and_bad_bars(self):
        """Tests same-day rerun idempotence, <=trade_date slicing, and 0-vol/Inf bar rejection."""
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
                index=pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"]),
            )
            update_signal_tracker(path, [self._sample_stock("DUP", 100.0)], {"DUP": df}, {"regime": "RISK_ON"}, "2026-01-02")
            r1 = update_signal_tracker(path, [self._sample_stock("DUP", 100.0)], {"DUP": df}, {"regime": "RISK_ON"}, "2026-01-02")
            self.assertEqual(r1["total_signals"], 1)
            self.assertEqual(len(r1["signals"][0]["events"]), 1)

            r2 = update_signal_tracker(path, [], {"DUP": df}, {"regime": "RISK_ON"}, "2026-01-05")
            self.assertEqual(r2["signals"][0]["last_updated_date"], "2026-01-05")

            df_bad = df.copy()
            df_bad.loc[pd.to_datetime("2026-01-07")] = {"Open": 100.0, "High": 105.0, "Low": 95.0, "Close": 102.0, "Volume": 0.0}
            df_bad.loc[pd.to_datetime("2026-01-08")] = {"Open": float("inf"), "High": 105.0, "Low": 95.0, "Close": 102.0, "Volume": 1e6}
            r3 = update_signal_tracker(path, [], {"DUP": df_bad}, {"regime": "RISK_ON"}, "2026-01-08")
            self.assertEqual(r3["signals"][0]["last_updated_date"], "2026-01-06")
            self.assertTrue(any(w["reason"] == "NON_POSITIVE_VOLUME" for w in r3["data_quality_warnings"]))

    def test_06_policy_a_risk_off_blocks_rs_89_90_99_but_manages_open(self):
        """Policy A: RISK_OFF blocks RS 89, 90, 99 new entries while continuing to track OPEN positions."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_riskoff.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [
                    {
                        "signal_id": "SIG-OPEN", "signal_date": "2026-01-01", "ticker": "HELD",
                        "regime": "CAUTION", "rs": 88, "pivot": 100.0, "status": "OPEN",
                        "entry_date": "2026-01-02", "entry_price": 100.0, "initial_stop": 93.0,
                        "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                        "last_updated_date": "2026-01-02", "events": []
                    },
                    {
                        "signal_id": "SIG-RO99", "signal_date": "2026-01-02", "ticker": "RO99",
                        "regime": "RISK_OFF", "rs": 99, "pivot": 100.0, "status": "PENDING_ENTRY",
                        "last_updated_date": "2026-01-02", "events": []
                    },
                ]}, f)
            df_held = pd.DataFrame(
                {"Open": [108.0], "High": [115.0], "Low": [107.0], "Close": [114.0], "Volume": [2e6]},
                index=pd.to_datetime(["2026-01-03"]),
            )
            df_ro = pd.DataFrame(
                {"Open": [101.0], "High": [105.0], "Low": [100.0], "Close": [104.0], "Volume": [2e6]},
                index=pd.to_datetime(["2026-01-03"]),
            )
            cands = [self._sample_stock("NEW89", 50.0, 89), self._sample_stock("NEW90", 60.0, 90), self._sample_stock("NEW99", 70.0, 99)]
            res = update_signal_tracker(path, cands, {"HELD": df_held, "RO99": df_ro}, {"regime": "RISK_OFF"}, "2026-01-03")
            by_id = {s["signal_id"]: s for s in res["signals"]}
            self.assertTrue(by_id["SIG-OPEN"]["hit_2r"])
            self.assertEqual(by_id["SIG-RO99"]["status"], "SKIPPED_RISK_OFF")
            self.assertEqual(res["total_signals"], 2)

    def test_07_allow_new_signals_false_and_corrupt_json_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_spy.json")
            res = update_signal_tracker(path, [self._sample_stock("NVDA", 100.0)], {}, {"regime": "RISK_ON"}, "2026-01-03", allow_new_signals=False)
            self.assertEqual(res["total_signals"], 0)
            self.assertTrue(res["new_signals_blocked"])

            corrupt_path = os.path.join(tmp, "corrupt.json")
            with open(corrupt_path, "w", encoding="utf-8") as f:
                f.write("{broken")
            with self.assertRaises(RuntimeError):
                update_signal_tracker(corrupt_path, [], {}, {"regime": "RISK_ON"}, "2026-01-03")

    def test_08_html_simulator_partial_cash_prior_close_and_same_day_order(self):
        """Executes actual JS simulateCapitalAllocation from HTML for accounting, prior-close, and same-day rules."""
        html_path = os.path.join(os.path.dirname(__file__), "..", "investment_dashboard_v2.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        start = html.index("    function _getPriorClosePrice(")
        end = html.index("    let simTlChartInst = null;")
        js_fn = html[start:end]

        test_js = js_fn + """
        const makeTest = (pxOnJan6) => {
          globalThis.stocks = [
            { ticker: "A", dates: ["2026-01-02", "2026-01-03", "2026-01-06"], prices: [100, 114, pxOnJan6] }
          ];
          const sigs = [
            {
              signal_date: "2026-01-01", entry_date: "2026-01-02", exit_date: "2026-01-10",
              ticker: "A", entry_price: 100, initial_stop: 93, current_price: pxOnJan6, exit_price: 121,
              status: "CLOSED_WIN", final_r: 2.33,
              events: [
                { date: "2026-01-03", action: "PARTIAL_2R", price: 114, sell_weight: 0.3333 }
              ]
            },
            {
              signal_date: "2026-01-03", entry_date: "2026-01-06",
              ticker: "B", entry_price: 100, initial_stop: 93, current_price: 105,
              status: "OPEN", rem_weight: 1.0, realized_r_sum: 0
            }
          ];
          return simulateCapitalAllocation(sigs, 100000000, 0.5, 25, 4, 1400);
        };

        const rNormal = makeTest(120);
        const rMutated = makeTest(500);
        if (rNormal.enriched[1].sim_shares !== rMutated.enriched[1].sim_shares) {
          throw new Error("Future price leaked into 2026-01-06 Open sizing");
        }
        if (rNormal.cashKrw + rNormal.openMktValKrw !== rNormal.totalEqKrw) {
          throw new Error("Accounting mismatch");
        }
        globalThis.stocks = [];
        const simSameDay = simulateCapitalAllocation([
          { signal_date: "2026-01-01", entry_date: "2026-01-02", exit_date: "2026-01-10", ticker: "X", entry_price: 100, initial_stop: 93, exit_price: 114, status: "CLOSED_WIN", final_r: 2.0 },
          { signal_date: "2026-01-09", entry_date: "2026-01-10", ticker: "Y", entry_price: 100, initial_stop: 93, current_price: 105, status: "OPEN" }
        ], 100000000, 0.5, 25, 1, 1400);
        if (simSameDay.enriched[1].status !== "SKIPPED_MAX_POS") {
          throw new Error("Same-day exit should not free slot for same-day Open buy");
        }
        console.log("JS_3B_OK");
        """
        proc = subprocess.run(["node", "-e", test_js], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("JS_3B_OK", proc.stdout)

    def test_09_zero_volume_and_stale_stock_blocked_from_new_capture(self):
        """New signal capture must reject 0-volume bars and stale stocks."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_stale.json")
            df_zero = pd.DataFrame(
                {"Open": [99.0], "High": [101.0], "Low": [98.0], "Close": [100.5], "Volume": [0.0]},
                index=pd.to_datetime(["2026-12-04"]),
            )
            df_stale = pd.DataFrame(
                {"Open": [99.0], "High": [101.0], "Low": [98.0], "Close": [100.5], "Volume": [2_000_000.0]},
                index=pd.to_datetime(["2026-11-20"]),
            )
            cands = [self._sample_stock("ZERO", 100.0, 95), self._sample_stock("STALE", 100.0, 95)]
            res = update_signal_tracker(path, cands, {"ZERO": df_zero, "STALE": df_stale}, {"regime": "RISK_ON"}, "2026-12-04")
            self.assertEqual(res["total_signals"], 0)

    def test_10_prior_regime_risk_off_blocks_pending_entry(self):
        """PENDING_ENTRY captured under CAUTION is blocked on entry day if prior_regime switched to RISK_OFF."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_prior.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-PR", "signal_date": "2026-12-01", "ticker": "PR",
                    "regime": "CAUTION", "rs": 96, "pivot": 100.0, "status": "PENDING_ENTRY",
                    "last_updated_date": "2026-12-01", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [101.0], "High": [104.0], "Low": [100.0], "Close": [103.0], "Volume": [2_000_000.0]},
                index=pd.to_datetime(["2026-12-02"]),
            )
            res = update_signal_tracker(path, [], {"PR": df}, {"regime": "RISK_OFF", "prior_regime": "RISK_OFF"}, "2026-12-02")
            self.assertEqual(res["signals"][0]["status"], "SKIPPED_RISK_OFF")

    def test_11_html_stale_warning_banner_present(self):
        html_path = os.path.join(os.path.dirname(__file__), "..", "investment_dashboard_v2.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn("Forward Tracker", html)
        self.assertIn("마지막 정상 갱신 거래일", html)

    def test_12_regime_history_causal_transition_blocks_entry(self):
        """Signal on 12-01 (CAUTION, RS=99) -> 12-02 bar missing/skipped, 12-02 closes RISK_OFF -> 12-03 Open MUST be blocked."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_hist.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-HIST", "signal_date": "2026-12-01", "ticker": "RS99",
                    "regime": "CAUTION", "rs": 99, "pivot": 100.0, "status": "PENDING_ENTRY",
                    "last_updated_date": "2026-12-02", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [101.0, 102.0], "High": [102.0, 105.0], "Low": [100.0, 101.0], "Close": [101.5, 104.0], "Volume": [2e6, 2e6]},
                index=pd.to_datetime(["2026-12-02", "2026-12-03"]),
            )
            regime = {
                "regime": "RISK_OFF",
                "regime_history": {"2026-12-01": "CAUTION", "2026-12-02": "RISK_OFF", "2026-12-03": "RISK_OFF"},
            }
            res = update_signal_tracker(path, [], {"RS99": df}, regime, "2026-12-03")
            self.assertEqual(res["signals"][0]["status"], "SKIPPED_RISK_OFF")

    def test_13_same_day_close_risk_off_not_applied_to_same_day_open(self):
        """12-01 was CAUTION, 12-02 closes RISK_OFF -> 12-02 Open MUST use 12-01 CAUTION (no lookahead)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_nolook.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-NL", "signal_date": "2026-12-01", "ticker": "NL",
                    "regime": "CAUTION", "rs": 99, "pivot": 100.0, "status": "PENDING_ENTRY",
                    "last_updated_date": "2026-12-01", "events": []
                }]}, f)
            df = pd.DataFrame(
                {"Open": [99.0, 101.0], "High": [101.0, 104.0], "Low": [98.0, 100.0], "Close": [100.5, 103.0], "Volume": [2e6, 2e6]},
                index=pd.to_datetime(["2026-12-01", "2026-12-02"]),
            )
            regime = {
                "regime": "RISK_OFF",
                "prior_regime": "CAUTION",
                "prior_regime_date": "2026-12-01",
                "regime_history": {"2026-12-01": "CAUTION", "2026-12-02": "RISK_OFF"},
            }
            res = update_signal_tracker(path, [], {"NL": df}, regime, "2026-12-02")
            self.assertEqual(res["signals"][0]["status"], "OPEN")
            self.assertEqual(res["signals"][0]["entry_date"], "2026-12-02")

    def test_14_multiday_unprocessed_bars_no_retroactive_current_regime(self):
        """Catching up 12-02 bar when today (12-04) is RISK_OFF must NOT retroactively apply 12-04 RISK_OFF to 12-02 Open."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_catchup.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-CU", "signal_date": "2026-12-01", "ticker": "CU",
                    "regime": "CAUTION", "rs": 95, "pivot": 100.0, "status": "PENDING_ENTRY",
                    "last_updated_date": "2026-12-01", "events": []
                }]}, f)
            df = pd.DataFrame(
                {
                    "Open": [99.0, 101.0, 103.0, 104.0],
                    "High": [101.0, 104.0, 105.0, 106.0],
                    "Low": [98.0, 100.0, 102.0, 103.0],
                    "Close": [100.5, 103.0, 104.0, 105.0],
                    "Volume": [2e6, 2e6, 2e6, 2e6],
                },
                index=pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]),
            )
            regime = {
                "regime": "RISK_OFF",
                "regime_history": {
                    "2026-12-01": "CAUTION",
                    "2026-12-02": "CAUTION",
                    "2026-12-03": "RISK_OFF",
                    "2026-12-04": "RISK_OFF",
                },
            }
            res = update_signal_tracker(path, [], {"CU": df}, regime, "2026-12-04")
            self.assertEqual(res["signals"][0]["status"], "OPEN")
            self.assertEqual(res["signals"][0]["entry_date"], "2026-12-02")

            # If regime history is completely missing for a multi-day gap, block safely rather than guessing
            path2 = os.path.join(tmp, "st_nohist.json")
            with open(path2, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-NH", "signal_date": "2026-12-01", "ticker": "CU",
                    "regime": "CAUTION", "rs": 95, "pivot": 100.0, "status": "PENDING_ENTRY",
                    "last_updated_date": "2026-12-02", "events": []
                }]}, f)
            res2 = update_signal_tracker(path2, [], {"CU": df}, {"regime": "CAUTION"}, "2026-12-04")
            self.assertEqual(res2["signals"][0]["status"], "SKIPPED_REGIME_UNAVAILABLE")

    def test_15_nan_inf_bad_ohlc_and_duplicate_dates_blocked_with_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_bad.json")
            dt = pd.to_datetime(["2026-12-04"])
            bad_map = {
                "NAN": pd.DataFrame({"Open": [float("nan")], "High": [101.0], "Low": [98.0], "Close": [100.0], "Volume": [1e6]}, index=dt),
                "INF": pd.DataFrame({"Open": [99.0], "High": [float("inf")], "Low": [98.0], "Close": [100.0], "Volume": [1e6]}, index=dt),
                "NEG": pd.DataFrame({"Open": [-1.0], "High": [101.0], "Low": [98.0], "Close": [100.0], "Volume": [1e6]}, index=dt),
                "OHLC": pd.DataFrame({"Open": [105.0], "High": [101.0], "Low": [98.0], "Close": [100.0], "Volume": [1e6]}, index=dt),
                "DUPD": pd.DataFrame(
                    {"Open": [99.0, 100.0], "High": [101.0, 102.0], "Low": [98.0, 99.0], "Close": [100.0, 101.0], "Volume": [1e6, 1e6]},
                    index=pd.to_datetime(["2026-12-04", "2026-12-04"]),
                ),
            }
            cands = [self._sample_stock(k, 100.0, 95) for k in bad_map]
            res = update_signal_tracker(path, cands, bad_map, {"regime": "RISK_ON"}, "2026-12-04")
            self.assertEqual(res["total_signals"], 0)
            reasons = {w["ticker"]: w["reason"] for w in res["data_quality_warnings"]}
            self.assertEqual(reasons["NAN"], "NAN_OR_INF_VALUE")
            self.assertEqual(reasons["INF"], "NAN_OR_INF_VALUE")
            self.assertEqual(reasons["NEG"], "NON_POSITIVE_PRICE")
            self.assertEqual(reasons["OHLC"], "INVALID_OHLC_RELATION")
            self.assertEqual(reasons["DUPD"], "DUPLICATE_DATES")

    def test_16_stock_last_bar_date_must_match_trade_date_exactly(self):
        """Market trade_date is 2026-12-02, stock's last bar is 2026-12-01 -> MUST NOT create 12-02 signal."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_exact.json")
            df_dec1 = pd.DataFrame(
                {"Open": [99.0], "High": [101.0], "Low": [98.0], "Close": [100.5], "Volume": [2e6]},
                index=pd.to_datetime(["2026-12-01"]),
            )
            res = update_signal_tracker(path, [self._sample_stock("OLD1", 100.0, 99)], {"OLD1": df_dec1}, {"regime": "RISK_ON"}, "2026-12-02")
            self.assertEqual(res["total_signals"], 0)
            self.assertTrue(any("STALE_STOCK_DATA" in w["reason"] for w in res["data_quality_warnings"]))

    def test_17_us_market_holidays_weekends_dst_and_incomplete_bar(self):
        """Checks US holidays (Thanksgiving, Good Friday), weekends, EST/EDT cutoff, and incomplete bar blocking."""
        # Thanksgiving 2026 is Thu Nov 26, 2026; Saturday Nov 28, 2026
        self.assertFalse(is_us_trading_day(datetime(2026, 11, 26).date()))
        self.assertFalse(is_us_trading_day(datetime(2026, 11, 28).date()))
        # Good Friday 2026 is Apr 3, 2026
        self.assertFalse(is_us_trading_day(datetime(2026, 4, 3).date()))

        # EST (Dec): 2026-12-04 20:00 UTC = 15:00 EST (incomplete) -> completed day is 2026-12-03
        self.assertEqual(get_latest_completed_us_trading_day(datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)), "2026-12-03")
        # EST (Dec): 2026-12-04 21:30 UTC = 16:30 EST (complete) -> completed day is 2026-12-04
        self.assertEqual(get_latest_completed_us_trading_day(datetime(2026, 12, 4, 21, 30, tzinfo=timezone.utc)), "2026-12-04")
        # EDT (Jul): 2026-07-08 20:30 UTC = 16:30 EDT (complete) -> completed day is 2026-07-08
        self.assertEqual(get_latest_completed_us_trading_day(datetime(2026, 7, 8, 20, 30, tzinfo=timezone.utc)), "2026-07-08")

        # Incomplete bar for 2026-12-04 at 15:00 EST must NOT be captured
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_inc.json")
            df = pd.DataFrame(
                {"Open": [99.0], "High": [101.0], "Low": [98.0], "Close": [100.5], "Volume": [2e6]},
                index=pd.to_datetime(["2026-12-04"]),
            )
            res = update_signal_tracker(
                path, [self._sample_stock("INC", 100.0, 95)], {"INC": df}, {"regime": "RISK_ON"}, "2026-12-04",
                now_utc=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(res["total_signals"], 0)
            self.assertTrue(res["new_signals_blocked"])

    def test_18_spy_freshness_rejects_stale_and_preserves_open_positions(self):
        """SPY 1 trading day stale (12-03 when 12-04 is completed) is rejected (not naive 7-day rule), and OPEN stays intact."""
        now_dec4_close = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)
        df_spy_stale = pd.DataFrame(
            {"Open": [590.0], "High": [592.0], "Low": [589.0], "Close": [591.0], "Volume": [5e7]},
            index=pd.to_datetime(["2026-12-03"]),
        )
        ok, m_dt, reason = validate_spy_freshness(df_spy_stale, now_dec4_close)
        self.assertFalse(ok)
        self.assertEqual(m_dt, "2026-12-03")
        self.assertIn("불일치", reason)

        ok_missing, _, _ = validate_spy_freshness(None, now_dec4_close)
        self.assertFalse(ok_missing)

    def test_19_tracker_failure_preserves_existing_records_and_stats(self):
        """When an existing tracker file is present and update is blocked/fails, prior records & stats stay intact."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_keep.json")
            existing = {
                "updated_at": "2026-12-03",
                "summary": {"closed_count": 1, "win_rate_pct": 100.0},
                "signals": [{
                    "signal_id": "SIG-KEEP", "signal_date": "2026-11-20", "ticker": "KEEP",
                    "regime": "RISK_ON", "rs": 94, "pivot": 100.0, "status": "CLOSED_WIN",
                    "final_r": 2.1, "last_updated_date": "2026-11-30", "events": []
                }],
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(existing, f)
            res = update_signal_tracker(path, [self._sample_stock("NEW", 100.0, 99)], {}, {"regime": "RISK_ON"}, "2026-12-04", allow_new_signals=False)
            self.assertEqual(res["total_signals"], 1)
            self.assertEqual(res["summary"]["closed_count"], 1)
            self.assertEqual(res["signals"][0]["signal_id"], "SIG-KEEP")

    def test_20_ui_warning_banner_renders_all_5_fields_on_failure_and_keeps_normal_ui(self):
        """Executes actual renderSignalTrackerTab JS in Node with a lightweight DOM mock to verify UI warning & normal mode."""
        html_path = os.path.join(os.path.dirname(__file__), "..", "investment_dashboard_v2.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        s_cap = html.index("    function _getPriorClosePrice(")
        e_cap = html.index("    let simTlChartInst = null;")
        s_ren = html.index("    function renderSignalTrackerTab()")
        e_ren = html.index("      // Equity Curve Chart", s_ren)
        js_code = html[s_cap:e_cap] + "\n" + html[s_ren:e_ren] + """
      return;
    }
    const els = {};
    const getEl = (id) => (els[id] ||= { textContent: "", innerHTML: "", className: "", value: "" });
    globalThis.document = { getElementById: (id) => getEl(id) };
    globalThis.parseKrwInput = (v) => Number(v || 0);
    globalThis.simMode = "forward";
    globalThis.simCat = "traded";
    globalThis.simDisplayedTrades = [];
    globalThis.stocks = [];
    globalThis.SCORE_MIN = 30;
    globalThis.renderSignalScorecard = () => {};  // lives outside the extracted range

    // 1) Failure state
    globalThis.latestPayloadData = {
      signal_tracker: {
        updated_at: "2026-12-03",
        last_success_date: "2026-12-03",
        update_status: "FAILED",
        error: "yfinance timeout",
        stale_warning: true,
        new_signals_blocked: true,
        summary: { closed_count: 1 },
        signals: [
          { signal_id: "S1", signal_date: "2026-12-01", entry_date: "2026-12-02", exit_date: "2026-12-03", ticker: "A", entry_price: 100, initial_stop: 93, exit_price: 114, status: "CLOSED_WIN", final_r: 2.0 }
        ]
      }
    };
    renderSignalTrackerTab();
    const failHtml = getEl("sim-mode-banner").innerHTML;
    for (const kw of ["2026-12-03", "최신 갱신 실패", "yfinance timeout", "기존 정상 매매 기록·통계 유지 중", "신규 신호 포착 중단됨"]) {
      if (!failHtml.includes(kw)) throw new Error("Missing warning keyword: " + kw + " in " + failHtml);
    }
    if (getEl("sig-kpi-winrate").textContent !== "100.0%") {
      throw new Error("Existing stats lost on failure: " + getEl("sig-kpi-winrate").textContent);
    }

    // 2) Normal state preserves original banner
    globalThis.latestPayloadData = {
      signal_tracker: { updated_at: "2026-12-04", update_status: "OK", signals: [] }
    };
    renderSignalTrackerTab();
    const okHtml = getEl("sim-mode-banner").innerHTML;
    if (!okHtml.includes("실제 자동 추적 (매일 고정 누적)") || okHtml.includes("최신 갱신 실패")) {
      throw new Error("Normal UI altered unexpectedly: " + okHtml);
    }
    console.log("UI_BANNER_OK");
    """
        proc = subprocess.run(["node", "-e", js_code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("UI_BANNER_OK", proc.stdout)

    def test_21_js_partial_profit_cash_reinvestment_and_no_double_count(self):
        """Verifies partial exit proceeds enter cash immediately, remaining shares valued accurately, no double count."""
        html_path = os.path.join(os.path.dirname(__file__), "..", "investment_dashboard_v2.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        js_fn = html[html.index("    function _getPriorClosePrice("):html.index("    let simTlChartInst = null;")]
        test_js = js_fn + """
        globalThis.stocks = [{ ticker: "A", dates: ["2026-01-02", "2026-01-03", "2026-01-04"], prices: [100, 114, 121] }];
        // 1) Closed after 2R partial: 100 -> 114 (+2R, 1/3 sold) -> 121 (+3R, 2/3 sold)
        const sigs = [{
          signal_date: "2026-01-01", entry_date: "2026-01-02", exit_date: "2026-01-05",
          ticker: "A", entry_price: 100, initial_stop: 93, current_price: 121, exit_price: 121,
          status: "CLOSED_WIN", final_r: 2.67,
          events: [{ date: "2026-01-03", action: "PARTIAL_2R", price: 114, sell_weight: 0.3333 }]
        }];
        const res = simulateCapitalAllocation(sigs, 100000000, 0.5, 25, 4, 1400);
        const sh = res.enriched[0].sim_shares;
        const expectedPnl = Math.round(sh * 0.3333 * 114 * 1400) + Math.round(sh * 0.6667 * 121 * 1400) - Math.round(sh * 100 * 1400);
        if (Math.abs(res.realizedPnlKrw - expectedPnl) > 5) {
          throw new Error("Double count or partial math error: " + res.realizedPnlKrw + " vs " + expectedPnl);
        }
        if (res.totalEqKrw !== 100000000 + res.realizedPnlKrw) {
          throw new Error("Closed totalEqKrw mismatch");
        }
        console.log("JS_PARTIAL_OK");
        """
        proc = subprocess.run(["node", "-e", test_js], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("JS_PARTIAL_OK", proc.stdout)

    def test_22_js_same_day_multiple_buys_and_exits_ordering(self):
        """Multiple BUYs and EXITs on the same day maintain chronological order without using same-day exit cash."""
        html_path = os.path.join(os.path.dirname(__file__), "..", "investment_dashboard_v2.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        js_fn = html[html.index("    function _getPriorClosePrice("):html.index("    let simTlChartInst = null;")]
        test_js = js_fn + """
        globalThis.stocks = [];
        const sigs = [
          { signal_date: "2026-01-01", entry_date: "2026-01-02", exit_date: "2026-01-05", ticker: "A", entry_price: 100, initial_stop: 93, exit_price: 110, status: "CLOSED_WIN", final_r: 1.43 },
          { signal_date: "2026-01-01", entry_date: "2026-01-02", exit_date: "2026-01-05", ticker: "B", entry_price: 100, initial_stop: 93, exit_price: 93, status: "CLOSED_LOSS", final_r: -1.0 },
          { signal_date: "2026-01-04", entry_date: "2026-01-05", ticker: "C", entry_price: 100, initial_stop: 93, current_price: 105, status: "OPEN" }
        ];
        const res = simulateCapitalAllocation(sigs, 100000000, 0.5, 25, 2, 1400);
        if (res.enriched[2].status !== "SKIPPED_MAX_POS") {
          throw new Error("C must be blocked when A & B exit on same day 2026-01-05: " + res.enriched[2].status);
        }
        if (res.cashKrw + res.openMktValKrw !== res.totalEqKrw) {
          throw new Error("Accounting identity failed");
        }
        console.log("JS_MULTISAME_OK");
        """
        proc = subprocess.run(["node", "-e", test_js], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("JS_MULTISAME_OK", proc.stdout)

    def test_23_existing_user_data_and_non_destructive_retention(self):
        """Existing CLOSED/SKIPPED records are never retroactively altered by new policies or runs."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_hist_keep.json")
            old_closed = {
                "signal_id": "SIG-20261101-AAPL", "signal_date": "2026-11-01", "ticker": "AAPL",
                "regime": "RISK_OFF", "rs": 95, "pivot": 200.0, "status": "CLOSED_WIN",
                "entry_date": "2026-11-02", "entry_price": 201.0, "exit_date": "2026-11-15",
                "exit_price": 230.0, "final_r": 2.06, "last_updated_date": "2026-11-15", "events": []
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [old_closed]}, f)
            res = update_signal_tracker(path, [], {}, {"regime": "RISK_OFF"}, "2026-12-04")
            self.assertEqual(res["signals"][0], old_closed)

    def test_24_html_and_index_html_synchronized(self):
        base_dir = os.path.join(os.path.dirname(__file__), "..")
        p_v2 = os.path.join(base_dir, "investment_dashboard_v2.html")
        p_idx = os.path.join(base_dir, "index.html")
        with open(p_v2, "rb") as f1, open(p_idx, "rb") as f2:
            h1 = hashlib.sha256(f1.read()).hexdigest()
            h2 = hashlib.sha256(f2.read()).hexdigest()
        self.assertEqual(h1, h2, "investment_dashboard_v2.html and index.html are out of sync!")

    def test_25_corrupted_bar_does_not_skip_and_regime_history_builder(self):
        """Corrupted bar stops last_updated_date progression so it isn't permanently skipped; build_regime_history works."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_noskip.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-NS", "signal_date": "2026-12-01", "ticker": "NS",
                    "regime": "RISK_ON", "rs": 92, "pivot": 100.0, "status": "OPEN",
                    "entry_date": "2026-12-02", "entry_price": 100.0, "initial_stop": 93.0,
                    "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                    "last_updated_date": "2026-12-02", "events": []
                }]}, f)
            df_gap_bad = pd.DataFrame(
                {
                    "Open": [101.0, 105.0],
                    "High": [103.0, 108.0],
                    "Low": [100.0, 104.0],
                    "Close": [102.0, 107.0],
                    "Volume": [0.0, 2e6],
                },
                index=pd.to_datetime(["2026-12-03", "2026-12-04"]),
            )
            res = update_signal_tracker(path, [], {"NS": df_gap_bad}, {"regime": "RISK_ON"}, "2026-12-04")
            self.assertEqual(res["signals"][0]["last_updated_date"], "2026-12-02")
            self.assertEqual(res["signals"][0]["data_warnings"][0]["date"], "2026-12-03")

        # Also verify build_regime_history + compute_prior_regime
        dates = pd.date_range("2026-01-01", periods=210, freq="B")
        spy = pd.DataFrame({"Close": [500.0] * 208 + [400.0, 400.0]}, index=dates)
        qqq = pd.DataFrame({"Close": [400.0] * 208 + [300.0, 300.0]}, index=dates)
        hist = build_regime_history(spy, qqq, [], "RISK_OFF", dates[-1].strftime("%Y-%m-%d"))
        pr, pr_dt = compute_prior_regime(hist, dates[-1].strftime("%Y-%m-%d"))
        self.assertEqual(pr, "RISK_OFF")
        self.assertEqual(pr_dt, dates[-2].strftime("%Y-%m-%d"))



    def test_26_future_pivot_breakout_on_1202_blocked_on_1201(self):
        """Reproduces Bug 1: 12-01 Close=$90 < Pivot=$100 while 12-02 Close=$104 -> MUST NOT capture on 12-01."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_bug1.json")
            df = pd.DataFrame(
                {
                    "Open": [89.0, 101.0],
                    "High": [92.0, 105.0],
                    "Low": [88.0, 100.0],
                    "Close": [90.0, 104.0],
                    "Volume": [2e6, 3e6],
                },
                index=pd.to_datetime(["2026-12-01", "2026-12-02"]),
            )
            cand_future = self._sample_stock("FUT", 100.0, 99)
            cand_future["analysis_trade_date"] = "2026-12-02"
            res = update_signal_tracker(path, [cand_future], {"FUT": df}, {"regime": "RISK_ON"}, "2026-12-01")
            self.assertEqual(res["total_signals"], 0)
            self.assertTrue(any("ANALYSIS_DATE_MISMATCH" in w["reason"] for w in res["data_quality_warnings"]))

            cand_no_tag = self._sample_stock("FUT2", 100.0, 99)
            res2 = update_signal_tracker(path, [cand_no_tag], {"FUT2": df}, {"regime": "RISK_ON"}, "2026-12-01")
            self.assertEqual(res2["total_signals"], 0)
            self.assertTrue(any("PIVOT_NOT_BROKEN_ON_TRADE_DATE" in w["reason"] for w in res2["data_quality_warnings"]))

    def test_27_missing_1202_bar_blocks_1203_open_and_reprocesses_on_recovery(self):
        """Reproduces Bug 2: 12-01 CAUTION signal, 12-02 missing, 12-03 present -> MUST NOT open on 12-03."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_bug2.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-B2", "signal_date": "2026-12-01", "ticker": "B2",
                    "regime": "CAUTION", "rs": 95, "pivot": 100.0, "status": "PENDING_ENTRY",
                    "last_updated_date": "2026-12-01", "events": []
                }]}, f)
            df_missing_1202 = pd.DataFrame(
                {"Open": [99.0, 101.0], "High": [101.0, 105.0], "Low": [98.0, 100.0], "Close": [100.5, 104.0], "Volume": [2e6, 2e6]},
                index=pd.to_datetime(["2026-12-01", "2026-12-03"]),
            )
            regime = {"regime": "CAUTION", "regime_history": {"2026-12-01": "CAUTION"}}
            res = update_signal_tracker(path, [], {"B2": df_missing_1202}, regime, "2026-12-03")
            sig = res["signals"][0]
            self.assertEqual(sig["status"], "PENDING_ENTRY")
            self.assertEqual(sig["last_updated_date"], "2026-12-01")
            self.assertTrue(sig.get("tracking_delayed"))

            # Recover 12-02 bar (and 12-02 regime=RISK_OFF); 12-02 Open uses 12-01 CAUTION -> OPEN
            df_recovered = pd.DataFrame(
                {"Open": [99.0, 101.0, 102.0], "High": [101.0, 103.0, 105.0], "Low": [98.0, 100.0, 101.0], "Close": [100.5, 102.0, 104.0], "Volume": [2e6, 2e6, 2e6]},
                index=pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]),
            )
            res_rec = update_signal_tracker(path, [], {"B2": df_recovered}, regime, "2026-12-03")
            self.assertEqual(res_rec["signals"][0]["status"], "OPEN")
            self.assertEqual(res_rec["signals"][0]["entry_date"], "2026-12-02")

    def test_28_missing_1203_bar_does_not_advance_to_1204_and_catches_stop_on_recovery(self):
        """Reproduces Bug 3: 12-02 OPEN, 12-03 missing, 12-04 normal -> holds last_updated_date=12-02; catches stop once 12-03 recovers."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_bug3.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-B3", "signal_date": "2026-12-01", "ticker": "B3",
                    "regime": "RISK_ON", "rs": 94, "pivot": 100.0, "status": "OPEN",
                    "entry_date": "2026-12-02", "entry_price": 100.0, "initial_stop": 93.0,
                    "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                    "last_updated_date": "2026-12-02", "events": []
                }]}, f)
            df_gap = pd.DataFrame(
                {"Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0], "Close": [101.0, 102.0], "Volume": [2e6, 2e6]},
                index=pd.to_datetime(["2026-12-02", "2026-12-04"]),
            )
            res1 = update_signal_tracker(path, [], {"B3": df_gap}, {"regime": "RISK_ON"}, "2026-12-04")
            sig1 = res1["signals"][0]
            self.assertEqual(sig1["status"], "OPEN")
            self.assertEqual(sig1["last_updated_date"], "2026-12-02")
            self.assertTrue(sig1.get("tracking_delayed"))
            self.assertEqual(res1["tracking_delayed_count"], 1)

            # Recover 12-03 bar which hit stop-loss (Low=91.0 <= 93.0)
            df_rec = pd.DataFrame(
                {
                    "Open": [100.0, 96.0, 101.0],
                    "High": [102.0, 97.0, 103.0],
                    "Low": [99.0, 91.0, 100.0],
                    "Close": [101.0, 92.0, 102.0],
                    "Volume": [2e6, 2e6, 2e6],
                },
                index=pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04"]),
            )
            res2 = update_signal_tracker(path, [], {"B3": df_rec}, {"regime": "RISK_ON"}, "2026-12-04")
            sig2 = res2["signals"][0]
            self.assertEqual(sig2["status"], "CLOSED_LOSS")
            self.assertEqual(sig2["exit_date"], "2026-12-03")
            self.assertEqual(sig2["exit_price"], 93.0)
            self.assertEqual(res2["tracking_delayed_count"], 0)

    def test_29_run_pipeline_exception_preserves_existing_tracker_and_qqq_freshness(self):
        """Tests actual run_pipeline.execute_tracker_update_safe exception handling and QQQ freshness + unconfirmed regime exclusion."""
        with tempfile.TemporaryDirectory() as tmp:
            tpath = os.path.join(tmp, "signal_tracker.json")
            out_json = os.path.join(tmp, "sepa_dashboard_data.json")
            existing = {
                "updated_at": "2026-12-03",
                "summary": {"closed_count": 1, "win_rate_pct": 100.0},
                "signals": [{"signal_id": "SIG-EX", "ticker": "NVDA", "status": "CLOSED_WIN", "final_r": 2.4}],
            }
            with open(tpath, "w", encoding="utf-8") as f:
                json.dump(existing, f)

            with patch("run_pipeline.update_signal_tracker", side_effect=RuntimeError("simulated yfinance failure")):
                res = execute_tracker_update_safe(
                    tracker_path=tpath, out_json=out_json, analyzed_stocks=[], ohlcv_map={},
                    regime_for_tracker={"regime": "RISK_ON"}, market_trade_date="2026-12-04",
                    spy_valid=True, index_fresh=True, index_reason="",
                    now_utc=datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc), expected_us_day="2026-12-04",
                )
            self.assertEqual(res["update_status"], "FAILED")
            self.assertEqual(res["last_success_date"], "2026-12-03")
            self.assertTrue(res["new_signals_blocked"])
            self.assertEqual(res["error"], "simulated yfinance failure")
            self.assertEqual(res["signals"][0]["signal_id"], "SIG-EX")

        # QQQ stale check & unconfirmed regime not recorded
        qqq_stale = pd.DataFrame(
            {"Open": [500.0], "High": [502.0], "Low": [499.0], "Close": [501.0], "Volume": [3e7]},
            index=pd.to_datetime(["2026-12-03"]),
        )
        ok_q, _, _ = validate_index_freshness(qqq_stale, "2026-12-04", "QQQ")
        self.assertFalse(ok_q)
        hist = build_regime_history(None, None, [], "RISK_ON", "2026-12-04", expected_completed_day="2026-12-04", current_confirmed=False)
        self.assertNotIn("2026-12-04", hist)



    def test_30_held_stock_missing_latest_bar_or_all_data_triggers_delayed_warning(self):
        """OPEN stock with last_updated_date=12-02 on trade_date=12-03 missing 12-03 bar or missing all data MUST trigger STALE_WARNING."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_miss_latest.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [
                    {
                        "signal_id": "SIG-M1", "signal_date": "2026-12-01", "ticker": "M1",
                        "regime": "RISK_ON", "rs": 95, "pivot": 100.0, "status": "OPEN",
                        "entry_date": "2026-12-02", "entry_price": 100.0, "initial_stop": 93.0,
                        "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                        "last_updated_date": "2026-12-02", "events": []
                    },
                    {
                        "signal_id": "SIG-M2", "signal_date": "2026-12-01", "ticker": "M2",
                        "regime": "RISK_ON", "rs": 94, "pivot": 100.0, "status": "OPEN",
                        "entry_date": "2026-12-02", "entry_price": 100.0, "initial_stop": 93.0,
                        "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                        "last_updated_date": "2026-12-02", "events": []
                    },
                ]}, f)
            df_m1 = pd.DataFrame(
                {"Open": [100.0], "High": [102.0], "Low": [99.0], "Close": [101.0], "Volume": [2e6]},
                index=pd.to_datetime(["2026-12-02"]),
            )
            # M1 only has 12-02; M2 is completely absent from ohlcv_map
            res = update_signal_tracker(path, [], {"M1": df_m1}, {"regime": "RISK_ON"}, "2026-12-03")
            self.assertEqual(res["update_status"], "STALE_WARNING")
            self.assertEqual(res["tracking_delayed_count"], 2)
            self.assertTrue(bool(res["stale_warning"]))
            reasons = {w["ticker"]: w["reason"] for w in res["data_quality_warnings"]}
            self.assertIn("MISSING_LATEST_BAR", reasons["M1"])
            self.assertIn("MISSING_OHLCV", reasons["M2"])
            self.assertEqual(res["open_count"], 2)

    def test_31_selective_held_stock_recovery_fetches_only_missing_and_reprocesses(self):
        """Selectively re-fetches ONLY held delayed ticker (not full universe), preserves cache, and reprocesses chronologically."""
        with tempfile.TemporaryDirectory() as tmp:
            tpath = os.path.join(tmp, "signal_tracker.json")
            out_json = os.path.join(tmp, "dash.json")
            with open(tpath, "w", encoding="utf-8") as f:
                json.dump({
                    "updated_at": "2026-12-01",
                    "signals": [{
                        "signal_id": "SIG-REC", "signal_date": "2026-11-30", "ticker": "HELD1",
                        "regime": "RISK_ON", "rs": 95, "pivot": 100.0, "status": "OPEN",
                        "entry_date": "2026-12-01", "entry_price": 100.0, "initial_stop": 93.0,
                        "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                        "last_updated_date": "2026-12-01", "events": []
                    }],
                }, f)

            ohlcv_map = {
                "HELD1": pd.DataFrame(
                    {"Open": [100.0, 102.0], "High": [102.0, 103.0], "Low": [99.0, 101.0], "Close": [101.0, 102.5], "Volume": [2e6, 2e6]},
                    index=pd.to_datetime(["2026-12-01", "2026-12-04"]),
                ),
                "UNRELATED": pd.DataFrame(
                    {"Open": [50.0], "High": [51.0], "Low": [49.0], "Close": [50.5], "Volume": [1e6]},
                    index=pd.to_datetime(["2026-12-04"]),
                ),
            }
            called = []

            def mock_fetch(syms, start_dt):
                called.append((list(syms), start_dt))
                return {
                    "HELD1": pd.DataFrame(
                        {"Open": [101.0, 95.0], "High": [103.0, 96.0], "Low": [100.0, 91.0], "Close": [102.0, 92.0], "Volume": [2e6, 2e6]},
                        index=pd.to_datetime(["2026-12-02", "2026-12-03"]),
                    )
                }

            res = execute_tracker_update_safe(
                tracker_path=tpath, out_json=out_json, analyzed_stocks=[], ohlcv_map=ohlcv_map,
                regime_for_tracker={"regime": "RISK_ON"}, market_trade_date="2026-12-04",
                spy_valid=True, index_fresh=True, index_reason="",
                now_utc=datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc),
                expected_us_day="2026-12-04", fetch_delta_fn=mock_fetch,
            )
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0][0], ["HELD1"])
            self.assertLessEqual(called[0][1], "2026-12-01")
            self.assertEqual(res["signals"][0]["status"], "CLOSED_LOSS")
            self.assertEqual(res["signals"][0]["exit_date"], "2026-12-03")
            self.assertEqual(res["tracking_delayed_count"], 0)
            self.assertIn("2026-12-04", set(ohlcv_map["HELD1"].index.strftime("%Y-%m-%d")))

    def test_32_index_1bar_insufficient_data_blocks_new_signals_and_history_not_caution(self):
        """1-bar SPY/QQQ passes freshness but fails 200-bar sufficiency -> INSUFFICIENT_DATA must NOT be saved as CAUTION or allow new signals."""
        dt = pd.to_datetime(["2026-12-04"])
        spy_1 = pd.DataFrame({"Open": [590.0], "High": [592.0], "Low": [589.0], "Close": [591.0], "Volume": [5e7]}, index=dt)
        qqq_1 = pd.DataFrame({"Open": [500.0], "High": [502.0], "Low": [499.0], "Close": [501.0], "Volume": [3e7]}, index=dt)

        fresh_s, _, _ = validate_spy_freshness(spy_1, datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc))
        self.assertTrue(fresh_s)
        suff_s, _ = validate_index_sufficiency(spy_1, 200, "SPY")
        suff_q, _ = validate_index_sufficiency(qqq_1, 200, "QQQ")
        self.assertFalse(suff_s)
        self.assertFalse(suff_q)

        reg = evaluate_market_regime(spy_1, qqq_1, None, 60.0, 60.0, 60.0, MarketRegimeConfig())
        self.assertEqual(reg["status"], "INSUFFICIENT_DATA")
        self.assertEqual(reg["regime"], "CAUTION")

        hist = build_regime_history(spy_1, qqq_1, [], reg["regime"], "2026-12-04", expected_completed_day="2026-12-04", current_confirmed=False)
        self.assertNotIn("2026-12-04", hist)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_insuff.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"signals": [{
                    "signal_id": "SIG-OPEN-OK", "signal_date": "2026-12-02", "ticker": "HELD",
                    "regime": "RISK_ON", "rs": 92, "pivot": 100.0, "status": "OPEN",
                    "entry_date": "2026-12-03", "entry_price": 100.0, "initial_stop": 93.0,
                    "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                    "last_updated_date": "2026-12-03", "events": []
                }]}, f)
            df_held = pd.DataFrame({"Open": [105.0], "High": [115.0], "Low": [104.0], "Close": [114.0], "Volume": [2e6]}, index=dt)
            df_cand = pd.DataFrame({"Open": [99.0], "High": [102.0], "Low": [98.0], "Close": [101.0], "Volume": [2e6]}, index=dt)
            res = update_signal_tracker(
                path, [self._sample_stock("NEW1", 100.0, 99)], {"HELD": df_held, "NEW1": df_cand}, reg, "2026-12-04"
            )
            self.assertTrue(res["new_signals_blocked"])
            self.assertEqual(res["total_signals"], 1)
            self.assertTrue(res["signals"][0]["hit_2r"])



    def test_33_partial_recovery_still_warns_and_preserves_last_success_date(self):
        """Bug 1 (v4): OPEN at 12-02 with 12-03 present but 12-04 missing on 12-04 MUST stay STALE_WARNING and not advance last_success_date."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "st_partial_rec.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "updated_at": "2026-12-02",
                    "last_success_date": "2026-12-02",
                    "signals": [
                        {
                            "signal_id": "SIG-P1", "signal_date": "2026-12-01", "ticker": "P1",
                            "regime": "RISK_ON", "rs": 95, "pivot": 100.0, "status": "OPEN",
                            "entry_date": "2026-12-02", "entry_price": 100.0, "initial_stop": 93.0,
                            "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                            "last_updated_date": "2026-12-02", "events": []
                        },
                        {
                            "signal_id": "SIG-C1", "signal_date": "2026-11-20", "ticker": "C1",
                            "regime": "RISK_ON", "rs": 92, "pivot": 100.0, "status": "CLOSED_WIN",
                            "exit_date": "2026-12-03", "final_r": 2.0,
                            "last_updated_date": "2026-12-03", "events": []
                        },
                    ],
                }, f)
            df_p1 = pd.DataFrame(
                {"Open": [100.0, 102.0], "High": [102.0, 104.0], "Low": [99.0, 101.0], "Close": [101.0, 103.0], "Volume": [2e6, 2e6]},
                index=pd.to_datetime(["2026-12-02", "2026-12-03"]),
            )
            res = update_signal_tracker(path, [], {"P1": df_p1}, {"regime": "RISK_ON"}, "2026-12-04")
            by_id = {s["signal_id"]: s for s in res["signals"]}
            self.assertEqual(by_id["SIG-P1"]["last_updated_date"], "2026-12-03")
            self.assertTrue(by_id["SIG-P1"].get("tracking_delayed"))
            self.assertFalse(by_id["SIG-C1"].get("tracking_delayed", False))
            self.assertEqual(res["tracking_delayed_count"], 1)
            self.assertEqual(res["update_status"], "STALE_WARNING")
            self.assertEqual(res["last_run_date"], "2026-12-04")
            self.assertEqual(res["last_success_date"], "2026-12-02")
            self.assertTrue(any("MISSING_LATEST_BAR" in w["reason"] for w in res["data_quality_warnings"]))

    def test_34_recover_zero_volume_row_replaces_whole_bar_and_resumes_tracking(self):
        """Bug 2 (v4): Existing 0-volume bar in cache MUST be replaced by valid fetched bar and resume tracking."""
        with tempfile.TemporaryDirectory() as tmp:
            tpath = os.path.join(tmp, "signal_tracker.json")
            out_json = os.path.join(tmp, "dash.json")
            with open(tpath, "w", encoding="utf-8") as f:
                json.dump({
                    "updated_at": "2026-12-02",
                    "last_success_date": "2026-12-02",
                    "signals": [{
                        "signal_id": "SIG-ZREC", "signal_date": "2026-12-01", "ticker": "ZR",
                        "regime": "RISK_ON", "rs": 95, "pivot": 100.0, "status": "OPEN",
                        "entry_date": "2026-12-02", "entry_price": 100.0, "initial_stop": 93.0,
                        "stop_price": 93.0, "r_unit": 7.0, "rem_weight": 1.0, "realized_r_sum": 0.0,
                        "last_updated_date": "2026-12-02", "events": []
                    }],
                }, f)
            ohlcv_map = {
                "ZR": pd.DataFrame(
                    {"Open": [100.0, 102.0], "High": [102.0, 103.0], "Low": [99.0, 101.0], "Close": [101.0, 102.5], "Volume": [2000.0, 0.0]},
                    index=pd.to_datetime(["2026-12-02", "2026-12-03"]),
                )
            }
            # First test: if fetched bar is ALSO invalid, recovered_syms must be empty
            bad_rec = recover_missing_held_ohlcv(
                {"signals": [{"ticker": "ZR", "status": "OPEN", "last_updated_date": "2026-12-02"}]},
                ohlcv_map, "2026-12-04",
                fetch_delta_fn=lambda syms, st: {
                    "ZR": pd.DataFrame({"Open": [102.0], "High": [115.0], "Low": [101.0], "Close": [114.0], "Volume": [0.0]}, index=pd.to_datetime(["2026-12-03"]))
                },
            )
            self.assertEqual(bad_rec, [])

            # Second test: valid fetched bars replace 0-vol 12-03 and add 12-04 -> resumes tracking cleanly
            def good_fetch(syms, st):
                return {
                    "ZR": pd.DataFrame(
                        {"Open": [102.0, 113.0], "High": [115.0, 116.0], "Low": [101.0, 112.0], "Close": [114.0, 115.0], "Volume": [1000.0, 1500.0]},
                        index=pd.to_datetime(["2026-12-03", "2026-12-04"]),
                    )
                }

            res = execute_tracker_update_safe(
                tracker_path=tpath, out_json=out_json, analyzed_stocks=[], ohlcv_map=ohlcv_map,
                regime_for_tracker={"regime": "RISK_ON"}, market_trade_date="2026-12-04",
                spy_valid=True, index_fresh=True, index_reason="",
                now_utc=datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc),
                expected_us_day="2026-12-04", fetch_delta_fn=good_fetch,
            )
            self.assertEqual(float(ohlcv_map["ZR"].loc[pd.to_datetime("2026-12-03"), "Volume"]), 1000.0)
            self.assertEqual(res["update_status"], "OK")
            self.assertEqual(res["tracking_delayed_count"], 0)
            self.assertEqual(res["last_success_date"], "2026-12-04")
            self.assertTrue(res["signals"][0]["hit_2r"])

    def test_35_existing_valid_bar_not_overwritten_by_new_invalid_bar(self):
        """Existing valid cached OHLCV row must never be corrupted by a newly fetched invalid row."""
        ohlcv_map = {
            "SAFE": pd.DataFrame(
                {"Open": [100.0], "High": [102.0], "Low": [99.0], "Close": [101.0], "Volume": [2000.0]},
                index=pd.to_datetime(["2026-12-02"]),
            )
        }
        tracker_data = {"signals": [{"ticker": "SAFE", "status": "OPEN", "last_updated_date": "2026-12-02"}]}

        def mixed_fetch(syms, st):
            return {
                "SAFE": pd.DataFrame(
                    {
                        "Open": [999.0, 103.0],
                        "High": [999.0, 105.0],
                        "Low": [999.0, 102.0],
                        "Close": [999.0, 104.0],
                        "Volume": [0.0, 1500.0],
                    },
                    index=pd.to_datetime(["2026-12-02", "2026-12-03"]),
                )
            }

        rec = recover_missing_held_ohlcv(tracker_data, ohlcv_map, "2026-12-03", fetch_delta_fn=mixed_fetch)
        self.assertEqual(rec, ["SAFE"])
        self.assertEqual(float(ohlcv_map["SAFE"].loc[pd.to_datetime("2026-12-02"), "Close"]), 101.0)
        self.assertEqual(float(ohlcv_map["SAFE"].loc[pd.to_datetime("2026-12-02"), "Volume"]), 2000.0)
        self.assertEqual(float(ohlcv_map["SAFE"].loc[pd.to_datetime("2026-12-03"), "Volume"]), 1500.0)


    def test_step4_risk_off_captures_shadow_and_tracks_entry_and_exit_without_live_entry(self):
        """RISK_OFF blocks live signals (Policy A) while capturing & tracking shadow_signals with entry_date & regime."""
        with tempfile.TemporaryDirectory() as tmp:
            tp = os.path.join(tmp, "signal_tracker.json")
            ohlcv = {
                "SHDW": pd.DataFrame(
                    {
                        "Open": [100.0, 102.0, 103.0],
                        "High": [103.0, 105.0, 118.0],
                        "Low": [99.0, 101.0, 102.5],
                        "Close": [102.0, 104.0, 117.0],
                        "Volume": [120000.0, 200000.0, 250000.0],
                    },
                    index=pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]),
                )
            }
            analyzed = [{
                "ticker": "SHDW",
                "name": "Shadow Corp",
                "universe_status": "ACTIONABLE",
                "tt_status": "PASS",
                "system_rs_rank": 94,
                "pattern_status": "VCP_VALIDATED",
                "entry_status": "EOD CONFIRMED",
                "pivot": 100.0,
                "vol_ratio": 1.8,
                "analysis_trade_date": "2026-12-02",
            }]
            reg_off = {"regime": "RISK_OFF", "status": "OK", "trade_date": "2026-12-02", "history": {"2026-12-02": "RISK_OFF"}}
            p1 = update_signal_tracker(tp, analyzed, ohlcv, reg_off, "2026-12-02", allow_new_signals=True)
            self.assertTrue(p1["new_signals_blocked"])
            self.assertEqual(len(p1["signals"]), 0)
            self.assertEqual(len(p1["shadow_signals"]), 1)
            self.assertEqual(p1["shadow_signals"][0]["status"], "PENDING_ENTRY")
            self.assertEqual(p1["shadow_signals"][0]["signal_date"], "2026-12-02")
            self.assertEqual(p1["shadow_signals"][0]["regime"], "RISK_OFF")

            reg_off2 = {"regime": "RISK_OFF", "status": "OK", "trade_date": "2026-12-03", "history": {"2026-12-02": "RISK_OFF", "2026-12-03": "RISK_OFF"}}
            p2 = update_signal_tracker(tp, [], ohlcv, reg_off2, "2026-12-03", allow_new_signals=True)
            self.assertEqual(len(p2["signals"]), 0)
            sh = p2["shadow_signals"][0]
            self.assertEqual(sh["status"], "OPEN")
            self.assertEqual(sh["entry_date"], "2026-12-03")
            self.assertEqual(sh["entry_regime"], "RISK_OFF")
            self.assertEqual(sh["entry_price"], 103.0)
            self.assertTrue(sh["hit_2r"])

    def test_step4_unlimited_all_strategy_summary_tracks_live_and_shadow(self):
        """all_strategy_summary aggregates all live + shadow signals without any 4-slot cap."""
        with tempfile.TemporaryDirectory() as tmp:
            tp = os.path.join(tmp, "signal_tracker.json")
            seed = {
                "updated_at": "2026-12-02",
                "signals": [
                    {"signal_id": f"SIG-20261201-T{i}", "ticker": f"T{i}", "signal_date": "2026-12-01", "regime": "RISK_ON", "status": "CLOSED_WIN", "final_r": 2.0, "last_updated_date": "2026-12-02"}
                    for i in range(6)
                ],
                "shadow_signals": [
                    {"signal_id": "SHADOW-20261201-S1", "ticker": "S1", "signal_date": "2026-12-01", "regime": "RISK_OFF", "track_mode": "SHADOW_RISK_OFF", "status": "CLOSED_LOSS", "final_r": -1.0, "last_updated_date": "2026-12-02"},
                ],
            }
            with open(tp, "w", encoding="utf-8") as f:
                json.dump(seed, f)

            p = update_signal_tracker(tp, [], {}, {"regime": "RISK_ON", "status": "OK"}, "2026-12-02", allow_new_signals=True)
            self.assertEqual(p["summary"]["closed_count"], 6)
            self.assertEqual(p["shadow_summary"]["closed_count"], 1)
            self.assertEqual(p["all_strategy_summary"]["closed_count"], 7)
            self.assertEqual(p["all_strategy_summary"]["total"], 7)

    def test_step4_recover_missing_held_ohlcv_includes_shadow_signals(self):
        """recover_missing_held_ohlcv also recovers missing bars for OPEN shadow_signals."""
        from run_pipeline import recover_missing_held_ohlcv
        ohlcv_map = {
            "SHD1": pd.DataFrame(
                {"Open": [100.0], "High": [102.0], "Low": [99.0], "Close": [101.0], "Volume": [2000.0]},
                index=pd.to_datetime(["2026-12-02"]),
            )
        }
        tracker_data = {
            "signals": [],
            "shadow_signals": [{"ticker": "SHD1", "status": "OPEN", "last_updated_date": "2026-12-02"}],
        }

        def fetch_fn(syms, st):
            return {
                "SHD1": pd.DataFrame(
                    {"Open": [101.5], "High": [104.0], "Low": [101.0], "Close": [103.5], "Volume": [2500.0]},
                    index=pd.to_datetime(["2026-12-03"]),
                )
            }

        rec = recover_missing_held_ohlcv(tracker_data, ohlcv_map, "2026-12-03", fetch_delta_fn=fetch_fn)
        self.assertEqual(rec, ["SHD1"])
        self.assertIn("2026-12-03", [d.strftime("%Y-%m-%d") for d in ohlcv_map["SHD1"].index])


    def test_36_shadow_risk_off_captures_blocked_by_market_breakout(self):
        td = "2026-12-15"
        df = pd.DataFrame({"Open": [98.0, 99.0], "High": [99.0, 103.0], "Low": [97.0, 98.5], "Close": [98.5, 102.0], "Volume": [100000, 200000]}, index=pd.to_datetime(["2026-12-14", td]))
        spy_df = pd.DataFrame({"Open": [500.0, 500.0], "High": [501.0, 501.0], "Low": [499.0, 498.0], "Close": [500.0, 499.0], "Volume": [1000000, 1000000]}, index=pd.to_datetime(["2026-12-14", td]))
        qqq_df = pd.DataFrame({"Open": [400.0, 400.0], "High": [401.0, 401.0], "Low": [399.0, 398.0], "Close": [400.0, 399.0], "Volume": [1000000, 1000000]}, index=pd.to_datetime(["2026-12-14", td]))
        analyzed = [
            {
                "ticker": "BTSG",
                "name": "BrightSpring",
                "sector": "Healthcare",
                "universe_status": "ACTIONABLE",
                "tt_status": "PASS",
                "system_rs_rank": 93,
                "pattern_status": "VCP_VALIDATED",
                "entry_status": "BLOCKED BY MARKET",
                "pivot": 100.0,
                "vol_ratio": 1.85,
                "analysis_trade_date": td,
            },
            {
                "ticker": "LOWV",
                "name": "LowVol",
                "sector": "Tech",
                "universe_status": "ACTIONABLE",
                "tt_status": "PASS",
                "system_rs_rank": 90,
                "pattern_status": "VCP_VALIDATED",
                "entry_status": "BLOCKED BY MARKET",
                "pivot": 100.0,
                "vol_ratio": 1.10,
                "analysis_trade_date": td,
            },
        ]
        with tempfile.TemporaryDirectory() as tmpd, patch("signal_tracker.get_latest_completed_us_trading_day", return_value=td), patch("signal_tracker.validate_spy_freshness", return_value=(True, "OK")), patch("signal_tracker.validate_index_freshness", return_value=(True, "OK")), patch("signal_tracker.validate_index_sufficiency", return_value=(True, "OK")):
            res = update_signal_tracker(
                analyzed_stocks=analyzed,
                ohlcv_map={"BTSG": df, "LOWV": df, "SPY": spy_df, "QQQ": qqq_df},
                regime={"regime": "RISK_OFF"},
                tracker_path=os.path.join(tmpd, "tracker.json"),
                allow_new_signals=True,
                trade_date=td,
            )
        self.assertEqual(len(res["signals"]), 0)
        self.assertEqual(len(res["shadow_signals"]), 1)
        self.assertEqual(res["shadow_signals"][0]["ticker"], "BTSG")


if __name__ == "__main__":
    unittest.main()
