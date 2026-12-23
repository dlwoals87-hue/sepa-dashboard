"""Research only: 100 fresh random days through the live app functions against the v2 list, all three books."""
import collections, json, pickle, random, sys
from concurrent.futures import ProcessPoolExecutor
import run_pipeline as rp
from market_regime import build_regime_history
from signal_backfill import analyze_session

O = pickle.load(open("ohlcv_cache.pkl", "rb"))["ohlcv_map"]
O = {t: d for t, d in O.items() if d is not None and len(d) and float(d["Close"].min()) > 0}
ROWS = json.load(open("/tmp/v2_rows.json")); DAYS = [d.strftime("%Y-%m-%d") for d in O["SPY"].index]; POS = {d: i for i, d in enumerate(DAYS)}
HIST = build_regime_history(O["SPY"], O["QQQ"], lookback_days=1300)
META = rp.fetch_sec_all_us_universe()
REC = [{"cik": m["cik"], "ticker": t, "name": m["name"], "sector": m["sector"], "exchange": m["exchange"], "security_type": "COMMON", "eps_ttm": 1.0} for t, m in META.items() if t in O]


def one(day):
    off = HIST[day] == "RISK_OFF"; out = []
    held = {(r["book"], r["t"]) for r in ROWS if r["d"] < day <= DAYS[min(len(DAYS) - 1, POS[r["d"]] + int(r["hold"]))]}
    for s in analyze_session(day, REC, O, HIST[day], {}, {}):
        app = s["pattern_status"] in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED"); t = s["ticker"]; piv = s["pivot"]
        if s["universe_status"] != "ACTIONABLE" or s["vol_ratio"] < 1.4 or (not off and s["pivot_distance_pct"] > 5): continue
        book = "CTRL" if not app else "SHADOW" if off else "SIG"
        d = O[t]; nx = d[d.index > day].iloc[:1]
        if (book, t) in held or nx.empty or not piv * .97 <= float(nx["Open"].iloc[0]) <= piv * 1.05: continue
        out.append((day, book, t))
    return out


if __name__ == "__main__":
    random.seed(77); pool = DAYS[260:-120]; offs = [d for d in pool if HIST.get(d) == "RISK_OFF"]
    days = sorted(set(random.sample(pool, 90)) | set(random.sample(offs, min(10, len(offs)))))
    with ProcessPoolExecutor(4) as ex: live = {x for L in ex.map(one, days) for x in L}
    mine = {(r["d"], r["book"], r["t"]) for r in ROWS if r["d"] in set(days)}
    print("[CHK] days", len(days), "live", len(live), "list", len(mine), "both", len(live & mine), collections.Counter(b for _, b, _ in live & mine), flush=True)
    print("[CHK] live only", sorted(live - mine)); print("[CHK] list only", sorted(mine - live), flush=True)
