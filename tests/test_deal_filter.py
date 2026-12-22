"""Takeover-pinned stocks must leave the candidate lists; real tight bases must stay."""

import os
import random
import sys
import unittest
from datetime import date

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deal_filter import deal_status, find_price_pin
from run_pipeline import find_deal_stocks

DAYS = pd.bdate_range("2025-12-01", periods=252)
DATES = [d.strftime("%Y-%m-%d") for d in DAYS]


def series(phases, seed=1):
    rnd, px, out = random.Random(seed), 30.0, []
    for bars, move, jump in phases:
        px *= 1 + jump
        for _ in range(bars):
            px *= 1 + rnd.choice((-1, 1)) * move * rnd.uniform(0.5, 1.5)
            out.append(px)
    return out


NORMAL = (0.02, 0.0)
FILING = {"filings": {"recent": {"form": ["8-K", "DEFM14A"], "filingDate": ["2026-10-20", "2026-11-15"]}}}


class TestDealFilter(unittest.TestCase):
    def test_pinned_after_announcement(self):
        pin = find_price_pin(series([(207, *NORMAL), (45, 0.001, 0.5)]), DATES)
        self.assertEqual(pin["since"], DATES[207])

    def test_old_deal_beyond_lookback(self):
        self.assertIsNotNone(find_price_pin(series([(110, *NORMAL), (142, 0.001, 0.4)]), DATES))

    def test_real_tight_base_and_calm_stock_are_kept(self):
        self.assertIsNone(find_price_pin(series([(180, *NORMAL), (40, 0.012, 0.1), (32, 0.008, 0.0)]), DATES))
        self.assertIsNone(find_price_pin(series([(252, 0.004, 0.0)]), DATES))

    def test_status_uses_recent_merger_documents(self):
        pin, today = {"since": None}, date(2026, 12, 23)
        self.assertEqual(deal_status(pin, FILING, today), "CONFIRMED")
        self.assertEqual(deal_status(pin, FILING, date(2028, 12, 23)), "SUSPECTED")
        self.assertEqual(deal_status(pin, None, today), "SUSPECTED")
        self.assertIsNone(deal_status(None, FILING, today))

    def test_pipeline_excludes_and_survives_sec_failure(self):
        frames = {"DEAL": pd.DataFrame({"Close": series([(207, *NORMAL), (45, 0.001, 0.5)])}, index=DAYS),
                  "OK": pd.DataFrame({"Close": series([(252, *NORMAL)])}, index=DAYS)}

        def broken(_):
            raise OSError("offline")
        out = find_deal_stocks([{"ticker": "DEAL", "cik": "1"}, {"ticker": "OK", "cik": "2"}], frames, broken)
        self.assertEqual(list(out), ["DEAL"])
        self.assertEqual((out["DEAL"]["universe_status"], out["DEAL"]["deal_status"]), ("EXCLUDED", "SUSPECTED"))


if __name__ == "__main__":
    unittest.main()
