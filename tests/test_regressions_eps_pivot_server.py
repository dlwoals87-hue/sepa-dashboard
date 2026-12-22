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
from fundamentals import align_quarters, analyze_fundamentals, quarters_are_consecutive
from pattern_engine import detect_vcp_pattern
from pivot_entry import evaluate_entry_status
from sec_quarters import annual_series, financials_need_refresh, latest_periods, quarter_key, quarterly_series
from start_dashboard import SepaHandler, _compute_quarterly_yoy, _last4_consecutive, _merge_fin_tables

CRCT = {"2024-Q2": 0.09, "2024-Q3": 0.05, "2025-Q1": 0.11, "2025-Q2": 0.11, "2025-Q3": 0.10,
        "2026-Q1": 0.10, "2026-Q2": 0.19, "2026-Q3": 0.13}


class TestQuarterMatching(unittest.TestCase):
    def test_missing_q4_still_compares_same_quarter(self):
        res = analyze_fundamentals({"quarterly_eps": align_quarters(CRCT)})
        self.assertEqual(res["eps_growth_yoy"], 30.0)  # 0.13 vs 0.10, not 0.11

    def test_missing_year_ago_quarter_is_not_guessed(self):
        q = {k: v for k, v in CRCT.items() if k != "2025-Q3"}
        self.assertEqual(analyze_fundamentals({"quarterly_eps": align_quarters(q)})["eps_growth_yoy"], "N/A")

    def test_quarter_key_is_stable_for_52_53_week_years(self):
        self.assertEqual(quarter_key(date(2025, 9, 27)), "2025-Q3")
        self.assertEqual(quarter_key(date(2026, 10, 3)), "2026-Q3")
        self.assertEqual(quarter_key(date(2026, 1, 3)), "2025-Q4")

    def test_ttm_requires_four_consecutive_quarters(self):
        self.assertFalse(quarters_are_consecutive(["2025-Q3", "2026-Q1", "2026-Q2", "2026-Q3"]))
        self.assertTrue(quarters_are_consecutive(["2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3"]))
        self.assertFalse(_last4_consecutive(["Q3 '25", "Q1 '26", "Q2 '26", "Q3 '26"]))

    def test_local_server_yoy_matches_by_label(self):
        labels = [f"{k[5:]} '{k[2:4]}" for k in CRCT]
        self.assertEqual(_compute_quarterly_yoy(labels, list(CRCT.values()))[-1], 30.0)


def _row(start, end, val, form="10-Q", filed="2026-01-01"):
    return {"start": start, "end": end, "val": val, "form": form, "filed": filed}


class TestDerivedQ4(unittest.TestCase):
    # Published figures: Arista FY2025 diluted EPS 2.75, reported Q4 0.75. GEO FY2025 1.82, reported Q4 0.23.
    def _year(self, q, ytd, annual):
        return latest_periods([
            _row("2025-01-01", "2025-03-31", q[0]), _row("2025-04-01", "2025-06-30", q[1]),
            _row("2025-07-01", "2025-09-30", q[2]), _row("2025-01-01", "2025-06-30", q[0] + q[1]),
            _row("2025-01-01", "2025-09-30", ytd), _row("2025-01-01", "2025-12-31", annual, "10-K"),
        ])

    def _shares(self, ytd, annual):
        return latest_periods([_row("2025-01-01", "2025-09-30", ytd), _row("2025-01-01", "2025-12-31", annual, "10-K")])

    def test_matches_published_q4_within_rounding(self):
        for q, ytd, annual, published in (([0.64, 0.70, 0.67], 2.01, 2.75, 0.75), ([0.14, 0.21, 1.24], 1.59, 1.82, 0.23)):
            out, derived = quarterly_series(self._year(q, ytd, annual), True, self._shares(100, 100))
            self.assertAlmostEqual(out["2025-Q4"], published, delta=0.021)
            self.assertEqual(derived, {"2025-Q4"})

    def test_split_or_unknown_share_base_is_not_guessed(self):
        year = self._year([4.0, 4.0, 4.0], 12.0, 1.6)  # 10:1 split in Q4: annual EPS restated, 9-month EPS not
        self.assertNotIn("2025-Q4", quarterly_series(year, True, self._shares(100, 1000))[0])
        self.assertNotIn("2025-Q4", quarterly_series(year, True)[0])

    def test_revenue_needs_no_share_check_and_reported_q4_is_kept(self):
        self.assertEqual(quarterly_series(self._year([10, 20, 30], 60, 100))[0]["2025-Q4"], 40)
        rep = {**self._year([10, 20, 30], 60, 100), (date(2025, 10, 1), date(2025, 12, 31)): 41.0}
        out, derived = quarterly_series(rep)
        self.assertEqual((out["2025-Q4"], derived), (41.0, set()))

    def test_costco_style_12_12_12_16_week_year(self):
        out, derived = quarterly_series(latest_periods([
            _row("2025-09-01", "2025-11-23", 4.50), _row("2025-11-24", "2026-02-15", 4.60),
            _row("2026-02-16", "2026-05-10", 4.93), _row("2025-09-01", "2026-05-10", 14.03),
            _row("2025-09-01", "2026-08-30", 20.76, "10-K"),
        ]), True, latest_periods([_row("2025-09-01", "2026-05-10", 444), _row("2025-09-01", "2026-08-30", 444, "10-K")]))
        self.assertEqual({k: round(v, 2) for k, v in out.items()},
                         {"2025-Q4": 4.50, "2026-Q1": 4.60, "2026-Q2": 4.93, "2026-Q3": 6.73})
        self.assertEqual(derived, {"2026-Q3"})

    def test_annual_label_and_latest_filing_wins(self):
        p = latest_periods([_row("2025-01-27", "2026-01-25", 4.9, "10-K", "2026-02-25"),
                            _row("2025-01-27", "2026-01-25", 49.0, "10-K", "2026-02-01")])
        self.assertEqual(annual_series(p), {"2025": 4.9})

    def test_only_old_financial_files_are_refreshed(self):
        today = date(2026, 12, 23)
        self.assertTrue(financials_need_refresh({"quarterly": {}}, today))
        self.assertTrue(financials_need_refresh({"fetched_on": "2026-11-01"}, today))
        self.assertFalse(financials_need_refresh({"fetched_on": "2026-12-20"}, today))

    def test_server_merge_keeps_estimated_flag(self):
        m = _merge_fin_tables({"labels": ["Q3 '25", "Q4 '25"], "eps": [1, 2], "epsEstimated": [False, True]},
                              {"labels": ["Q1 '26"], "eps": [3]}, True)
        self.assertEqual((m["labels"], m["epsEstimated"]), (["Q3 '25", "Q4 '25", "Q1 '26"], [False, True, False]))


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
