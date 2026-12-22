"""Regression tests: YoY quarter matching, pivot look-ahead, chase limit, and local server file exposure."""

import functools
import http.client
import os
import sys
import tempfile
import threading
import unittest
from datetime import date
from http.server import ThreadingHTTPServer

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import EntryConfig, VCPConfig
from fundamentals import align_quarters, analyze_fundamentals, quarter_key, quarters_are_consecutive
from pattern_engine import detect_vcp_pattern
from pivot_entry import evaluate_entry_status
from start_dashboard import SepaHandler, _compute_quarterly_yoy, _last4_consecutive

CRCT = {"2024-Q2": 0.09, "2024-Q3": 0.05, "2025-Q1": 0.11, "2025-Q2": 0.11, "2025-Q3": 0.10,
        "2026-Q1": 0.10, "2026-Q2": 0.19, "2026-Q3": 0.13}


class TestQuarterMatching(unittest.TestCase):
    def test_missing_q4_still_compares_same_quarter(self):
        res = analyze_fundamentals({"quarterly_eps": align_quarters(CRCT)})
        self.assertEqual(res["eps_growth_yoy"], 30.0)  # 0.13 vs 0.10, not 0.11

    def test_missing_year_ago_quarter_is_not_guessed(self):
        q = {k: v for k, v in CRCT.items() if k != "2025-Q3"}
        self.assertEqual(analyze_fundamentals({"quarterly_eps": align_quarters(q)})["eps_growth_yoy"], "N/A")

    def test_quarter_key_matches_sec_calendar_frames(self):
        self.assertEqual(quarter_key(date(2026, 2, 1), date(2026, 4, 30)), "2026-Q1")
        self.assertEqual(quarter_key(date(2026, 7, 5), date(2026, 10, 3)), "2026-Q3")
        self.assertEqual(quarter_key(date(2025, 11, 1), date(2026, 1, 31)), "2025-Q4")

    def test_ttm_requires_four_consecutive_quarters(self):
        self.assertFalse(quarters_are_consecutive(["2025-Q3", "2026-Q1", "2026-Q2", "2026-Q3"]))
        self.assertTrue(quarters_are_consecutive(["2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3"]))
        self.assertFalse(_last4_consecutive(["Q3 '25", "Q1 '26", "Q2 '26", "Q3 '26"]))

    def test_local_server_yoy_matches_by_label(self):
        labels = [f"{k[5:]} '{k[2:4]}" for k in CRCT]
        self.assertEqual(_compute_quarterly_yoy(labels, list(CRCT.values()))[-1], 30.0)


class TestPivot(unittest.TestCase):
    def _run(self, high, low, close, vol, status="VCP_VALIDATED"):
        n = 300
        c = [50 + 50 * i / 220 if i < 220 else 100 - (3 if i % 7 == 0 else 1) for i in range(n)]
        df = pd.DataFrame({"Open": c, "High": [x + 1 for x in c], "Low": [x - 1 for x in c], "Close": c,
                           "Volume": [1e6] * n}, index=pd.bdate_range("2025-01-01", periods=n))
        df.iloc[-1] = [close, high, low, close, vol]
        pivot = detect_vcp_pattern(df, VCPConfig())["pivot"]
        return pivot, evaluate_entry_status(df, "PASS", status, pivot, "RISK_ON", EntryConfig())

    def test_failed_breakout_is_reported(self):
        pivot, res = self._run(106, 97, 98, 2e6)
        self.assertEqual(pivot, 100.0)
        self.assertEqual(res["entry_status"], "FAILED BREAKOUT")

    def test_close_20pct_above_pivot_is_not_confirmed(self):
        pivot, res = self._run(121, 117, 120, 3e6)
        self.assertEqual(pivot, 100.0)
        self.assertEqual(res["entry_status"], "EXTENDED / NO CHASE")
        self.assertFalse(res["eod_confirmed"])

    def test_normal_breakout_and_weak_volume(self):
        self.assertEqual(self._run(104, 99, 103, 2e6)[1]["entry_status"], "EOD CONFIRMED")
        weak = self._run(104, 99, 103, 1e6)[1]
        self.assertFalse(weak["eod_confirmed"])
        self.assertEqual(weak["entry_status"], "WATCH")


class TestServerExposure(unittest.TestCase):
    def test_only_dashboard_files_are_served(self):
        class Quiet(SepaHandler):
            def log_message(self, *a):
                pass

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "data", "history"))
            os.makedirs(os.path.join(d, ".git"))
            for name in (".env", "toss_keys.json", ".git/config", "config.py", "investment_dashboard_v2.html",
                         "sepa_dashboard_data.json", "data/history/t_SPY.json"):
                with open(os.path.join(d, name), "w") as f:
                    f.write("x")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=d))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                def code(method, path):
                    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
                    c.request(method, path)
                    status = c.getresponse().status
                    c.close()
                    return status
                for p in ("/", "/investment_dashboard_v2.html", "/sepa_dashboard_data.json?x=1", "/data/history/t_SPY.json"):
                    self.assertEqual(code("GET", p), 200, p)
                for p in ("/.env", "/%2eenv", "//.env", "/data/../.env", "/data/history/..%2f..%2f.env", "/.ENV",
                          "/toss_keys.json", "/.git/config", "/config.py", "/data/", "/data/history/"):
                    for m in ("GET", "HEAD"):
                        self.assertEqual(code(m, p), 404, f"{m} {p}")
                self.assertEqual(code("GET", "/api/financials?ticker=../../toss_keys"), 400)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
