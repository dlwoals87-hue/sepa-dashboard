"""Research only: checks the past-trade list against the LIVE app functions."""
import collections, json, os, pickle, random, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import run_pipeline as rp
from config import DEFAULT_CONFIG
from deal_filter import find_price_pin
from market_regime import build_regime_history
from signal_backfill import analyze_session
from signal_tracker import register_closures, update_signal_tracker
from universe import classify_universe_candidate

O = pickle.load(open("ohlcv_cache.pkl", "rb"))["ohlcv_map"]
ROWS = [dict(zip(("t", "d", "ret", "spy", "hold", "app", "calm", "closed"), r)) for r in json.load(open("verify_rows.json"))]
SPY = O["SPY"]; DAYS = [d.strftime("%Y-%m-%d") for d in SPY.index]
HIST = build_regime_history(SPY, O["QQQ"], lookback_days=1300)
REC, META = [], {}


def one_day(day):
    held = {r["t"] for r in ROWS if r["d"] < day <= DAYS[min(len(DAYS) - 1, DAYS.index(r["d"]) + r["hold"])]}
    reg = HIST[day]
    S = analyze_session(day, REC, O, reg, {}, {})
    ok = lambda s: s["universe_status"] == "ACTIONABLE" and s["pattern_status"] in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED") and s["entry_status"] == "EOD CONFIRMED"
    return day, reg, sorted(s["ticker"] for s in S if ok(s)), sorted(held)


def replay(chunk):
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, r in chunk:
            df = O[r["t"]]; past = df[df.index <= r["d"]]
            piv = float(past["High"].iloc[-61:-1].max())
            p = os.path.join(tmp, f"{n}.json")
            sig = {"signal_id": str(n), "ticker": r["t"], "signal_date": r["d"], "status": "PENDING_ENTRY", "pivot": piv, "regime": "CAUTION", "last_updated_date": r["d"], "events": []}
            json.dump({"signals": [sig]}, open(p, "w"))
            i = df.index.get_loc(past.index[-1])
            win = {r["t"]: df.iloc[max(0, i - 30): i + r["hold"] + 3]}
            last = win[r["t"]].index[-1].strftime("%Y-%m-%d")
            s = update_signal_tracker(p, [], win, {"regime": "CAUTION", "status": "OK", "regime_history": {d: "CAUTION" for d in DAYS[max(0, DAYS.index(r["d"]) - 2):DAYS.index(r["d"]) + 3]}}, last)["signals"][0]
            v = s.get("final_r") if s["status"].startswith("CLOSED") else s.get("current_r")
            out.append((n, s["status"], None if v is None or not s.get("entry_price") else v * s["r_unit"] / s["entry_price"] * 100, s.get("exit_date"), s.get("tracking_delay_reason")))
    return out


def main():
    META.update(rp.fetch_sec_all_us_universe())
    try:
        for t, i in rp.fetch_nasdaq_sector_map().items():
            if t in META: META[t].update(sector=i["sector"], industry=i["industry"])
    except Exception as ex:
        print("[VER] sector map failed", ex)
    for t in O:
        m = META.get(t)
        if m: REC.append({"cik": m.get("cik"), "ticker": t, "name": m.get("name", t), "sector": m.get("sector", "Unknown"), "exchange": m.get("exchange", "NASDAQ"), "security_type": "COMMON", "eps_ttm": 1.0})
    B = [r for r in ROWS if r["app"] and r["calm"]]
    # 1. names the app would never list
    why = {}
    for t in {r["t"] for r in ROWS}:
        rec = next((x for x in REC if x["ticker"] == t), None)
        why[t] = "NOT_IN_SEC_LIST" if rec is None else classify_universe_candidate({**rec, "history_days": 999, "avg_dollar_vol_50d": 1e9, "price": 100}, DEFAULT_CONFIG["universe"])[1]
    c = collections.Counter(why[r["t"]] for r in B); print("[VER] universe reason of 4108", dict(c))
    print("[VER] excluded", [(t, META.get(t, {}).get("name"), w) for t, w in sorted(why.items()) if w != "ELIGIBLE"][:250])
    # same company, several share classes, same day
    k = collections.Counter((META.get(r["t"], {}).get("cik"), r["d"]) for r in B if r["t"] in META); print("[VER] same company same day extra", sum(v - 1 for v in k.values()))
    # 2. pinned takeover prices as of the day
    pins = [r for r in B if find_price_pin(O[r["t"]]["Close"][:r["d"]].tail(252).tolist(), ["x"] * 252)]
    print("[VER] deal-pinned", len(pins), [(r["t"], r["d"], r["ret"]) for r in pins[:40]])
    json_ex = {"excluded": [t for t, w in why.items() if w != "ELIGIBLE"], "pinned": [(r["t"], r["d"]) for r in pins]}
    print("[JSON1]", json.dumps(json_ex))
    # 3. the live tracker on every row
    t0 = time.time(); reg = [d for d in ("2025-01-09",)]; register_closures(reg)
    idx = list(enumerate(ROWS)); parts = [idx[i::16] for i in range(16)]
    with ProcessPoolExecutor(4) as ex: res = [x for p in ex.map(replay, parts) for x in p]
    bad = []; stat = collections.Counter()
    for n, s, v, xd, delay in res:
        r = ROWS[n]
        if not r["closed"]: stat["open"] += 1; continue
        if v is None or not s.startswith("CLOSED"): stat["other:" + s] += 1; bad.append((r["t"], r["d"], r["ret"], s, delay)); continue
        good = abs(v - r["ret"]) < 0.15; stat["same" if good else "differs"] += 1
        if not good: bad.append((r["t"], r["d"], r["ret"], round(v, 2), xd))
    print("[VER] tracker replay", dict(stat), round(time.time() - t0), "s", bad[:60], flush=True)
    # 4. the live screen on random days
    t0 = time.time(); random.seed(20261223)
    pool = [d for d in DAYS[260:-120] if HIST.get(d) and HIST[d] != "RISK_OFF"]
    days = sorted(random.sample(pool, 80)); by = collections.defaultdict(set)
    for r in B: by[r["d"]].add(r["t"])
    tot = collections.Counter(); miss = []; extra = []
    with ProcessPoolExecutor(4) as ex:
        for day, reg, live, held in ex.map(one_day, days):
            i = DAYS.index(day); live2 = set()
            for t in live:
                d = O[t]; nx = d[d.index > day].iloc[:1]; piv = float(d[d.index <= day]["High"].iloc[-61:-1].max())
                if t in held or nx.empty or not (piv * .97 <= float(nx["Open"].iloc[0]) <= piv * 1.05): tot["live skipped (held or gap)"] += 1; continue
                live2.add(t)
            tot["both"] += len(live2 & by[day]); tot["live only"] += len(live2 - by[day]); tot["list only"] += len(by[day] - live2)
            miss += [(day, t, len(O[t])) for t in live2 - by[day]]; extra += [(day, t, why[t]) for t in by[day] - live2]
    print("[VER] live screen, 80 days", dict(tot), round(time.time() - t0), "s"); print("[VER] live only", miss); print("[VER] list only", extra, flush=True)
    # 5. splits: the price a buyer saw that day
    import yfinance as yf
    names = sorted({r["t"] for r in ROWS}); fac = {}
    for i in range(0, len(names), 150):
        try:
            h = yf.download(names[i:i + 150], period="5y", actions=True, auto_adjust=False, group_by="ticker", progress=False, threads=True)
            for t in names[i:i + 150]:
                try:
                    s = h[t]["Stock Splits"].dropna(); s = s[s > 0]; s.index = pd.DatetimeIndex(s.index).tz_localize(None); fac[t] = (s, h[t]["Close"].dropna())
                except Exception: pass
        except Exception as ex: print("[VER] split batch failed", ex)
    low = []; n = 0
    for r in B:
        if r["t"] not in fac or fac[r["t"]][1].empty: continue
        s, cl = fac[r["t"]]; cl = cl[cl.index <= pd.Timestamp(r["d"]) + pd.Timedelta(hours=23)]
        if cl.empty: continue
        n += 1; f = float(s[s.index > r["d"]].prod()) if len(s) else 1.0; real = float(cl.iloc[-1]) * f
        if real < 15: low.append((r["t"], r["d"], round(real, 2), r["ret"]))
    print("[VER] splits checked", n, "real price under 15:", len(low), low[:60])


if __name__ == "__main__":
    main()
