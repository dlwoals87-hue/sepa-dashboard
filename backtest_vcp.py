"""Research only: compares VCP definitions on past breakouts. Same universe, trend rules, entry and exit for every method."""

import pickle
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from config import DEFAULT_CONFIG
from pattern_engine import detect_vcp_pattern
from vcp_swing import chart_status, extract_waves, strict_checks

HOLD, STOP, TARGET, CHASE, VOL_MULT, COST, COOLDOWN = 60, 0.07, 0.20, 1.05, 1.40, 0.002, 20
VARIANTS = {
    "수축 0.65": {"shrink": 0.65}, "수축 0.85": {"shrink": 0.85}, "수축 1.0": {"shrink": 1.0},
    "깊이 8": {"final_depth": 8.0}, "깊이 12": {"final_depth": 12.0},
    "거래량 0.75": {"final_volume": 0.75}, "거래량 1.0": {"final_volume": 1.0}, "거래량 무시": {"final_volume": 99.0},
    "안착 3일": {"settle_bars": 3}, "안착 무시": {"settle_bars": 0},
}


def build(ohlcv):
    spy = ohlcv["SPY"]
    idx = spy.index
    names = [t for t, d in ohlcv.items() if t not in ("SPY", "QQQ", "IWM") and d is not None and len(d) >= 330]
    m = {f: pd.DataFrame({t: ohlcv[t][f] for t in names}).reindex(idx).astype("float64") for f in ("Open", "High", "Low", "Close", "Volume")}
    c = m["Close"]
    rs = sum(w * (c / c.shift(n) - 1).rank(axis=1, pct=True) for w, n in ((0.4, 63), (0.3, 126), (0.3, 252)))
    rank = (rs.rank(axis=1, pct=True) * 98 + 1).round()
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    tt = ((c > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(20)) & (rank >= 70)
          & (c >= m["Low"].rolling(252).min() * 1.30) & (c >= m["High"].rolling(252).max() * 0.75))
    liquid = ((c * m["Volume"]).rolling(50).mean() >= 10e6) & (c >= 15)
    vol_ratio = m["Volume"] / m["Volume"].shift(1).rolling(50).mean()
    qqq = ohlcv["QQQ"]["Close"].reindex(idx)
    risk_off = (spy["Close"] < spy["Close"].rolling(200).mean()) & (qqq < qqq.rolling(200).mean())
    setup = tt & liquid & (vol_ratio >= VOL_MULT) & (c > c.shift(1))
    return m, setup, risk_off, idx, names


def trade(o, h, l, c, i, pivot, low_stop=None):
    """Buy next open (only between pivot and pivot +5%), 7% stop, otherwise sell after HOLD sessions."""
    if i + HOLD >= len(c):
        return None
    entry = o[i + 1]
    seg = c[i + 1:i + 1 + HOLD]
    if not np.isfinite(entry) or np.isnan(seg).any() or entry < pivot or entry > pivot * CHASE:
        return None
    step = seg[1:] / seg[:-1]
    if step.max() > 3 or step.min() < 0.25:  # unadjusted split or bad print
        return None
    stop, hit = entry * (1 - STOP), False
    if low_stop is not None:
        stop = min(max(stop, low_stop * 0.995), entry * 0.98)  # below the last contraction low, 2% to 7% away
    for k in range(i + 1, i + 1 + HOLD):
        if l[k] <= stop:
            px = min(o[k], stop) if k > i + 1 else stop
            return px / entry - 1 - COST, True, k - i, hit
        if h[k] >= entry * (1 + TARGET):
            hit = True
    return c[i + HOLD] / entry - 1 - COST, False, HOLD, hit


def run(ohlcv):
    m, setup, risk_off, idx, names = build(ohlcv)
    print(f"[BT] 종목 {len(names)}개, 기간 {idx[252].date()} ~ {idx[-1].date()}, 돌파 검사일 {int(setup.values.sum())}건", flush=True)
    vcp = DEFAULT_CONFIG["vcp"]
    trades, last = defaultdict(list), {}
    for t in names:
        days = np.flatnonzero(setup[t].values)
        if not len(days):
            continue
        a = {f: m[f][t].values for f in m}
        full = None
        for i in days:
            if i < 260:
                continue
            j0 = i - 252
            win = {f: a[f][j0:i] for f in a}  # everything BEFORE the breakout day
            if any(np.isnan(x).any() for x in win.values()):
                continue
            o, h, l, c, v = (win[f].tolist() for f in ("Open", "High", "Low", "Close", "Volume"))
            close, prev = a["Close"][i], c[-1]
            hi60 = max(h[-60:])

            def add(method, pivot, low_stop=None):
                if not (prev <= pivot < close <= pivot * CHASE) or i - last.get((method, t), -999) < COOLDOWN:
                    return
                res = trade(a["Open"], a["High"], a["Low"], a["Close"], i, pivot, low_stop)
                if res:
                    last[(method, t)] = i
                    trades[method].append((idx[i], bool(risk_off.iloc[i])) + res)

            add("0 패턴 없이 60일 돌파", hi60)
            if prev <= hi60 < close <= hi60 * CHASE:
                if full is None:
                    full = pd.DataFrame(a, index=idx)
                if detect_vcp_pattern(full.iloc[i - 260:i + 1], vcp)["pattern_status"] in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED"):
                    add("A 현재 앱(20일 3등분)", hi60)
            res = extract_waves(o, h, l, c, v, sum(v[-50:]) / 50)
            if len(res["waves"]) < 2:
                continue
            piv = res["waves"][-1]["high"]
            add("0b 수축 무관 스윙고점 돌파", piv)
            if chart_status(res, l, c, hi60) == "VCP_TRUE":
                add("B 차트(60일 피벗)", hi60)
                add("B2 차트(스윙 피벗)", piv)
                add("B3 차트(스윙 피벗+저점 손절)", piv, res["waves"][-1]["low"])
            ok = strict_checks(res, l, c)
            if all(ok.values()):
                add("C 제안", piv)
                add("C2 제안(저점 손절)", piv, res["waves"][-1]["low"])
            for name, rule in VARIANTS.items():
                if all(strict_checks(res, l, c, rule).values()):
                    add("C~" + name, piv)
            for miss in ok:
                if all(x for k, x in ok.items() if k != miss):
                    add("C-" + miss + " 빼기", piv)
    return trades


def stats(rows):
    r = np.array([x[2] for x in rows])
    if not len(r):
        return "없음"
    loss = -r[r < 0].sum()
    stop20 = np.mean([x[3] and x[4] <= 20 for x in rows])
    return (f"n={len(r):5d} 평균{r.mean()*100:+6.2f}% 중앙{np.median(r)*100:+6.2f}% 승률{(r > 0).mean()*100:5.1f}% "
            f"20일내손절{stop20*100:5.1f}% +20%도달{np.mean([x[5] for x in rows])*100:5.1f}% PF{r[r > 0].sum()/loss if loss else 0:5.2f}")


def diff_ci(x, y, seed=7):
    """95% range of the average-return gap, resampling whole months because trades in one month move together."""
    rng, by = np.random.default_rng(seed), []
    months = sorted({r[0].strftime("%Y-%m") for r in x + y})
    for rows in (x, y):
        g = defaultdict(list)
        for r in rows:
            g[r[0].strftime("%Y-%m")].append(r[2])
        by.append(np.array([[sum(g[k]), len(g[k])] for k in months], dtype=float))
    out = []
    for _ in range(4000):
        p = rng.integers(0, len(months), len(months))
        s = [b[p].sum(axis=0) for b in by]
        if s[0][1] and s[1][1]:
            out.append(s[0][0] / s[0][1] - s[1][0] / s[1][1])
    return f"{np.percentile(out, 2.5)*100:+.2f}% ~ {np.percentile(out, 97.5)*100:+.2f}%"


def report(tr):
    dates = sorted(r[0] for r in tr["0 패턴 없이 60일 돌파"])
    mid = dates[len(dates) // 2]
    main = [k for k in sorted(tr) if not k.startswith(("C~", "C-"))]
    for title, f in (("전체", lambda r: True), (f"전반(~{mid.date()})", lambda r: r[0] < mid), (f"후반({mid.date()}~)", lambda r: r[0] >= mid),
                     ("하락장 제외", lambda r: not r[1])):
        print(f"[BT] == {title}")
        for k in main + ([x for x in sorted(tr) if x not in main] if title in ("전체", "전반(~%s)" % mid.date(), "후반(%s~)" % mid.date()) else []):
            print(f"[BT] {k:28s} {stats([r for r in tr[k] if f(r)])}")
    base = "C 제안"
    for other in main:
        if other != base and tr[base] and tr[other]:
            print(f"[BT] 평균수익 차이 {base} - {other}: 95% 범위 {diff_ci(tr[base], tr[other])}")
    a, b = "B2 차트(스윙 피벗)", "A 현재 앱(20일 3등분)"
    if tr[a] and tr[b]:
        print(f"[BT] 평균수익 차이 {a} - {b}: 95% 범위 {diff_ci(tr[a], tr[b])}")


if __name__ == "__main__":
    with open(sys.argv[1] if len(sys.argv) > 1 else "ohlcv_cache.pkl", "rb") as fh:
        report(run(pickle.load(fh)["ohlcv_map"]))
