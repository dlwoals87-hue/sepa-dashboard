"""Research only: past breakouts traded with the tracker's own rules, split by the scorecard's conditions."""
import gzip, json, pickle, sys, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from config import DEFAULT_CONFIG
from fundamentals import align_quarters, analyze_fundamentals
from pattern_engine import detect_vcp_pattern
from sec_quarters import latest_periods, quarterly_series
from signal_tracker import _apply_intraday_targets
from vcp_swing import assess

TAIL = 120  # newest entries need time to finish
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasic", "IncomeLossFromContinuingOperationsPerDilutedShare", "IncomeLossFromContinuingOperationsPerBasicShare"]
REV_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax", "Revenues", "SalesRevenueNet"]
SHARES, NET = "WeightedAverageNumberOfDilutedSharesOutstanding", "NetIncomeLoss"


def simulate(o, h, l, c, sma20, i, pivot):
    """The live tracker's rules bar by bar. Returns (return on entry price, exit bar, entry, closed) or None when it would skip."""
    e = round(o[i + 1], 2)
    if o[i + 1] > pivot * 1.05 or o[i + 1] < pivot * 0.97:
        return None
    stop = round(e * 0.93, 2)
    unit = max(0.01, round(e - stop, 4))
    s = {"stop_price": stop, "rem_weight": 1.0, "realized_r_sum": 0.0}
    if l[i + 1] <= stop:
        return -unit / e, i + 1, e, True
    _apply_intraday_targets(s, "", h[i + 1], e, unit, [])
    for k in range(i + 2, len(c)):
        px = None
        if o[k] <= s["stop_price"]:
            px = round(o[k], 2)
        elif l[k] <= s["stop_price"]:
            px = round(s["stop_price"], 2)
        if px is None:
            _apply_intraday_targets(s, "", h[k], e, unit, [])
            if s.get("hit_2r") and c[k] < sma20[k]:
                px = round(c[k], 2)
        if px is not None:
            return (s["realized_r_sum"] + (px - e) / unit * s["rem_weight"]) * unit / e, k, e, True
    k = len(c) - 1
    return (s["realized_r_sum"] + (c[k] - e) / unit * s["rem_weight"]) * unit / e, k, e, False


def other_exits(o, h, l, c, s50, i, e):
    """Same entry, three other ways out. Fixed in advance, not tuned. Returns {name: (return, exit bar)}."""
    N, out, unit = len(c), {}, e * 0.07
    def run(rule, cap):
        stop = e * 0.93
        for k in range(i + 1, min(N, i + 1 + cap)):
            if l[k] <= stop:
                return (min(o[k], stop) if k > i + 1 else stop) / e - 1, k
            if rule == "raise":
                g = (c[k] - e) / unit
                stop = max(stop, e + 2 * unit if g >= 3 else e + unit if g >= 2 else e if g >= 1 else stop)
            if rule == "sma50" and c[k] < s50[k] and k + 1 < N:
                return o[k + 1] / e - 1, k + 1
        k = min(N - 1, i + cap)
        return c[k] / e - 1, k
    return {"raise": run("raise", 250), "sma50": run("sma50", 250), "d60": run("d60", 60)}


def fetch_facts(cik):
    for attempt in range(3):
        try:
            req = urllib.request.Request(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                                         headers={"User-Agent": "QuantResearchApp/2.0 (contact@quant-local.org)", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read()
                raw = gzip.decompress(raw) if r.headers.get("Content-Encoding") == "gzip" else raw
            f = json.loads(raw).get("facts", {}).get("us-gaap", {})
            out = {}
            for t in EPS_TAGS + REV_TAGS + [SHARES, NET]:
                u = f.get(t, {}).get("units", {})
                out[t] = [x for x in (u.get("USD/shares") or u.get("USD") or u.get("shares") or []) if str(x.get("end", "")) >= "2020-06-01"]
            time.sleep(0.35)
            return out
        except urllib.error.HTTPError as ex:
            if ex.code == 404:
                return {}
            time.sleep(2 + 3 * attempt)
        except Exception:
            time.sleep(1 + attempt)
    return None


def badge_on(facts, day):
    """The app's earnings verdict using only what had been filed BEFORE that day. None = no usable filing."""
    if not facts:
        return None
    per = lambda t: latest_periods([x for x in facts.get(t, []) if str(x.get("filed") or "9999") < day])
    sh, net = per(SHARES), per(NET)

    def pick(tags, build):
        best = None
        for t in tags:
            s = build(per(t))[0]
            if len(s) >= 4 and (best is None or max(s) > max(best)):
                best = s
        return best or {}
    e, r = pick(EPS_TAGS, lambda p: quarterly_series(p, True, sh, net)), pick(REV_TAGS, quarterly_series)
    keys = sorted(set(e) | set(r))[-8:]
    if not keys:
        return None
    # a company that stopped filing long ago has no current earnings
    y, q = keys[-1].split("-Q")
    if (int(day[:4]) - int(y)) * 4 + (int(day[5:7]) - 1) // 3 + 1 - int(q) > 3:
        return None
    qe, qr = ([] if not m or max(m) < keys[0] else align_quarters(m) for m in (e, r))
    res = analyze_fundamentals({"quarterly_eps": qe if len(qe) >= 5 else None, "quarterly_sales": qr if len(qr) >= 5 else None})
    eg, sg = res["eps_growth_yoy"], res["sales_growth_yoy"]
    num = lambda v: isinstance(v, (int, float))
    if not num(eg) and not num(sg):
        return None
    last3 = [v for v in (res["eps_yoy_history"] or [])[-3:] if num(v) and v >= 15]
    return bool(num(sg) and sg >= 15 and (len(last3) >= 3 or (num(eg) and eg >= 15)))


def collect(ohlcv):
    spy = ohlcv["SPY"]; idx = spy.index; N = len(idx)
    names = [t for t, d in ohlcv.items() if t not in ("SPY", "QQQ", "IWM") and d is not None and len(d) >= 330]
    m = {f: pd.DataFrame({t: ohlcv[t][f] for t in names}).reindex(idx).astype("float64") for f in ("Open", "High", "Low", "Close", "Volume")}
    c = m["Close"]
    rs = sum(w * (c / c.shift(n) - 1).rank(axis=1, pct=True) for w, n in ((0.4, 63), (0.3, 126), (0.3, 252)))
    rank = (rs.rank(axis=1, pct=True) * 98 + 1).round()
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    tt = ((c > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(20)) & (rank >= 70)
          & (c >= m["Low"].rolling(252).min() * 1.30) & (c >= m["High"].rolling(252).max() * 0.75))
    liquid = ((c * m["Volume"]).rolling(50).mean() >= 10e6) & (c >= 15)
    vr = m["Volume"] / m["Volume"].shift(1).rolling(50).mean()
    piv = m["High"].shift(1).rolling(60).max()
    hit = tt & liquid & (vr >= 1.40) & (c > piv) & (c <= piv * 1.05)
    qqq = ohlcv["QQQ"]["Close"].reindex(idx)
    off = ((spy["Close"] < spy["Close"].rolling(200).mean()) & (qqq < qqq.rolling(200).mean())).values
    line = c.div(spy["Close"], axis=0); line6 = line / line.shift(30) - 1
    so, sc = spy["Open"].values, spy["Close"].values
    vcp, rows, days_s = DEFAULT_CONFIG["vcp"], [], [d.strftime("%Y-%m-%d") for d in idx]
    for t in names:
        days = np.flatnonzero(hit[t].values)
        if not len(days): continue
        a = {f: m[f][t].values for f in m}; sma20 = c[t].rolling(20).mean().values; s50v = s50[t].values; full, free = None, -1
        for i in days:
            if i < 260 or i >= N - TAIL or i <= free: continue
            if any(np.isnan(a[f][i - 260:]).any() for f in a): continue
            seg = a["Close"][i:]; st = seg[1:] / seg[:-1]
            if st.max() > 3 or st.min() < .25: continue
            p = float(piv[t].iloc[i]); r = simulate(a["Open"], a["High"], a["Low"], a["Close"], sma20, i, p)
            if r is None: continue
            ret, k, e, closed = r; free = k
            if full is None: full = pd.DataFrame(a, index=idx)
            cand = [{"time": days_s[j], "open": a["Open"][j], "high": a["High"][j], "low": a["Low"][j], "close": a["Close"][j], "volume": a["Volume"][j]} for j in range(i - 251, i + 1)]
            rows.append({"t": t, "d": days_s[i], "ret": ret * 100, "spy": (sc[k] / so[i + 1] - 1) * 100, "hold": k - i, "closed": closed,
                         "rs90": bool(rank[t].iloc[i] >= 90), "line": bool(line6[t].iloc[i] > 0), "calm": not off[i], "above": bool(e >= p),
                         "ex": [(100 * r2, (sc[k2] / so[i + 1] - 1) * 100, k2 - i) for r2, k2 in other_exits(a["Open"], a["High"], a["Low"], a["Close"], s50v, i, e).values()],
                         "app": detect_vcp_pattern(full.iloc[i - 260:i + 1], vcp)["pattern_status"] in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED"),
                         "chart": (assess(cand, p) or {}).get("status") == "VCP_TRUE"})
    return rows


def main(path):
    rows = collect(pickle.load(open(path, "rb"))["ohlcv_map"])
    print(f"[REF] 매매 {len(rows)}건, 종목 {len({r['t'] for r in rows})}개", flush=True)
    # compact rows so the numbers can be checked outside: one line per 60 trades
    f = lambda v: "-" if v is None else str(int(v))
    rows.sort(key=lambda r: (r["d"], r["t"]))
    for j in range(0, len(rows), 40):
        print("[ROW] " + ";".join(f"{r['t']},{r['d'][2:].replace('-', '')},{r['ret']:.2f},{r['spy']:.2f},{r['hold']}," + "".join(f(r[k]) for k in ("closed", "app", "chart", "rs90", "calm")) + "," + "/".join(f"{x:.2f}:{y:.2f}:{z}" for x, y, z in r["ex"]) for r in rows[j:j + 40]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ohlcv_cache.pkl")
