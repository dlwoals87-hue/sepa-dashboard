import os
import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import toss_realtime


class TestTossRealtime(unittest.TestCase):
    def setUp(self):
        toss_realtime._quote_cache.clear()
        toss_realtime._token_cache["access_token"] = None
        toss_realtime._token_cache["expires_at"] = 0.0

    def test_unconfigured_returns_gracefully(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(toss_realtime, "_load_env_file", return_value={}):
            res = toss_realtime.get_realtime_quotes(["NVDA", "FLYW"])
            self.assertEqual(res["status"], "unconfigured")
            self.assertFalse(res["configured"])
            self.assertEqual(res["quotes"], {})

    def test_us_market_sessions(self):
        # 2026-12-02 is a Wednesday (EST = UTC-5)
        # Regular hours: 10:00 ET = 15:00 UTC
        reg = toss_realtime.get_us_market_session(datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(reg["session"], "REGULAR")
        self.assertFalse(reg["is_extended_hours"])

        # Pre-market: 08:00 ET = 13:00 UTC
        pre = toss_realtime.get_us_market_session(datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc))
        self.assertEqual(pre["session"], "PRE")
        self.assertTrue(pre["is_extended_hours"])

        # Weekend: Saturday
        wk = toss_realtime.get_us_market_session(datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(wk["session"], "CLOSED")
        self.assertTrue(wk["is_extended_hours"])
        self.assertEqual(wk["market_progress"], 1.0)
        self.assertEqual(reg["et_elapsed_min"], 30)
        self.assertAlmostEqual(reg["market_progress"], 30 / 390.0, places=3)
        self.assertEqual(pre["market_progress"], 0.0)

    def test_parse_quote_item(self):
        sess = {"session": "REGULAR", "session_label": "정규장", "is_extended_hours": False, "kst_time": "2026-12-02 23:45:00"}
        parsed = toss_realtime._parse_quote_item({"symbol": "nvda", "price": 142.5, "basePrice": 140.0, "volume": 1234567}, sess)
        self.assertEqual(parsed["ticker"], "NVDA")
        self.assertEqual(parsed["price"], 142.5)
        self.assertEqual(parsed["change_pct"], 1.79)
        self.assertEqual(parsed["volume"], 1234567)
        self.assertTrue(parsed["is_provisional"])
        self.assertEqual(parsed["source"], "tossinvest_openapi")



    def test_parse_toss_official_lastprice_string(self):
        sess = {"session": "REGULAR", "session_label": "정규장", "is_extended_hours": False, "kst_time": "2026-12-15 23:50:00"}
        items = toss_realtime._extract_items({"result": [{"symbol": "RYTM", "timestamp": "2026-12-15T09:50:00-05:00", "lastPrice": "126.50", "currency": "USD"}]})
        self.assertEqual(len(items), 1)
        parsed = toss_realtime._parse_quote_item(items[0], sess)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["ticker"], "RYTM")
        self.assertEqual(parsed["price"], 126.5)



    def test_merge_sec_and_yf_financials_fills_missing_eps(self):
        import start_dashboard as sd
        sec_q = {
            "labels": ["Q1 '25", "Q2 '25", "Q3 '25", "Q4 '25", "Q1 '26", "Q2 '26"],
            "revenueB": [3.0, 3.1, 3.33, 3.55, 3.61, 3.87],
            "netIncomeB": [0.02, 0.04, 0.06, 0.08, 0.15, 0.08],
            "eps": [0.10, 0.18, 0.25, 0.35, 0.68, 0.36],
        }
        yf_q = {
            "labels": ["Q1 '25", "Q2 '25", "Q3 '25", "Q4 '25", "Q1 '26", "Q2 '26", "Q3 '26"],
            "revenueB": [None, None, 3.33, 3.55, 3.61, 3.87, 4.21],
            "netIncomeB": [None, None, 0.06, 0.08, 0.15, 0.08, 0.10],
            "eps": [None, None, None, None, None, None, None],
        }
        merged = sd._merge_fin_tables(sec_q, yf_q, is_quarterly=True)
        self.assertEqual(merged["labels"], ["Q1 '25", "Q2 '25", "Q3 '25", "Q4 '25", "Q1 '26", "Q2 '26", "Q3 '26"])
        self.assertEqual(merged["revenueB"][0], 3.0)
        self.assertEqual(merged["revenueB"][-1], 4.21)
        self.assertEqual(merged["eps"][0], 0.10)
        self.assertEqual(merged["eps"][4], 0.68)
        self.assertIsNone(merged["eps"][-1])


if __name__ == "__main__":
    unittest.main()
