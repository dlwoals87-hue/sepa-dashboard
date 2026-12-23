"""The stored chart verdict must equal what the chart itself computes, and its checklist must explain it."""

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from run_pipeline import close_by_date, top_up_history
from vcp_swing import assess, chart_status, extract_waves

DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-02", periods=252)]


def candles(seed):
    rnd, px, out, legs = random.Random(seed), 40.0, [], []
    while len(legs) < 252:
        up = rnd.random() < 0.55
        legs += [rnd.uniform(0.002, 0.02) * (1 if up else -1)] * rnd.randint(3, 14)
    for i in range(252):
        o = px * (1 + (rnd.uniform(0.15, 0.3) if rnd.random() < 0.004 else rnd.uniform(-0.006, 0.006)))
        c = max(1.0, o * (1 + legs[i] * (0.4 if i > 190 else 1) + rnd.uniform(-0.008, 0.008)))
        out.append({"time": DAYS[i], "open": round(o, 2), "high": round(max(o, c) * (1 + rnd.uniform(0, 0.012)), 2),
                    "low": round(min(o, c) * (1 - rnd.uniform(0, 0.012)), 2), "close": round(c, 2), "volume": int(1e6 * rnd.uniform(0.4, 1.8))})
        px = c
    return out


class TestSwingVerdict(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_python_equals_chart_javascript(self):
        with open(os.path.join(ROOT, "index.html"), encoding="utf-8") as f:
            html = f.read()
        js = html[html.index("const extractSwingContractions = (candles"):html.index("const swingBaseCandles =")]
        cases = []
        for seed in range(400):
            k = candles(seed)
            cases.append({"k": k, "avg": sum(x["volume"] for x in k[-50:]) / 50, "piv": max(x["high"] for x in k[-60:])})
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "in.json"), "w") as f:
                json.dump(cases, f)
            with open(os.path.join(d, "run.js"), "w", encoding="utf-8") as f:
                f.write(js + "\nconst C=JSON.parse(require('fs').readFileSync(process.argv[2]));console.log(JSON.stringify(C.map(c=>{const r=extractSwingContractions(c.k,c.avg,c.piv);return [r.status,r.waves.map(w=>[w.hiDate,w.loDate,w.depth_pct,w.volRatio,!!w.forming])]})));")
            got = json.loads(subprocess.run(["node", os.path.join(d, "run.js"), os.path.join(d, "in.json")], capture_output=True, text=True, check=True).stdout)
        seen = set()
        for case, (status, waves) in zip(cases, got):
            k = case["k"]
            o, h, l, c, v = ([x[f] for x in k] for f in ("open", "high", "low", "close", "volume"))
            res = extract_waves(o, h, l, c, v, case["avg"])
            mine = [[k[w["hi_bar"]]["time"], k[w["lo_bar"]]["time"], w["depth"], w["vol_ratio"], w["forming"]] for w in res["waves"]]
            self.assertEqual((chart_status(res, l, c, case["piv"]), mine), (status, waves))
            seen.add(status)
        self.assertGreaterEqual(len(seen), 4, seen)  # the samples really exercise different verdicts

    def test_checklist_always_explains_the_verdict(self):
        for seed in range(400):
            k = candles(seed)
            r = assess(k, max(x["high"] for x in k[-60:]))
            ck = r.get("checks")
            if not ck:
                self.assertEqual(r["status"], "VCP_FAIL")
                continue
            if not (ck["count"] and ck["shrink"] and ck["final"]):
                want = "VCP_FAIL"
            elif not ck["structure"]:
                want = "VCP_FORMING"
            elif r["waves"][0]["depth_pct"] < 8:
                want = "FLAT_BASE"
            else:
                want = "VCP_TRUE" if ck["volume"] else "VCP_PRICE_ONLY"
            self.assertEqual(r["status"], want, (seed, r))


class TestHistoryTopUp(unittest.TestCase):
    def _df(self, n, scale=1.0):
        return pd.DataFrame({f: [scale * (100 + i) for i in range(n)] for f in ("Open", "High", "Low", "Close")} | {"Volume": [5] * n},
                            index=pd.bdate_range("2026-12-01", periods=n))

    def test_missing_last_session_is_added_on_the_same_scale(self):
        out = top_up_history(self._df(9, 0.99), self._df(10))
        self.assertEqual(len(out), 10)
        self.assertAlmostEqual(out["Close"].iloc[-1], 109 * 0.99)
        self.assertEqual(out["Volume"].iloc[-1], 5)

    def test_empty_spy_close_never_reaches_the_file(self):
        spy = self._df(3)
        spy.iloc[-1, spy.columns.get_loc("Close")] = float("nan")
        self.assertEqual(len(close_by_date(spy)), 2)
        self.assertEqual(close_by_date(None), {})

    def test_saved_chart_files_are_valid_for_browsers(self):
        def reject(value):
            raise ValueError(value)
        folder = os.path.join(ROOT, "data", "history")
        for name in os.listdir(folder):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                json.load(f, parse_constant=reject)

    def test_time_zone_dates_from_yahoo_are_accepted(self):
        hist = self._df(9)
        hist.index = hist.index.tz_localize("America/New_York").as_unit("s")
        out = top_up_history(hist, self._df(10))
        self.assertEqual((len(out), out.index[-1].strftime("%Y-%m-%d")), (10, self._df(10).index[-1].strftime("%Y-%m-%d")))

    def test_complete_or_split_history_is_untouched(self):
        self.assertEqual(len(top_up_history(self._df(10), self._df(10))), 10)
        self.assertEqual(len(top_up_history(self._df(9, 0.1), self._df(10))), 9)
        self.assertEqual(len(top_up_history(self._df(9), None)), 9)


if __name__ == "__main__":
    unittest.main()
