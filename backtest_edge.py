"""Research only: do the app's breakouts beat simply holding SPY over the same days? Three fixed exits, no tuning."""
import pickle, sys
from collections import defaultdict
import numpy as np
import pandas as pd
from config import DEFAULT_CONFIG
from pattern_engine import detect_vcp_pattern
from vcp_swing import chart_status, extract_waves
from backtest_vcp import build, CHASE, COST, COOLDOWN, STOP

MAXH = 250


def exits(o, h, l, c, s50, i):
    e = o[i + 1]
    out, stop, r = {}, e * (1 - STOP), e * STOP
    # 1) 7% stop, else 60 sessions
    for k in range(i + 1, i + 61):
        if l[k] <= stop:
            out["60일"] = ((min(o[k], stop) if k > i + 1 else stop) / e - 1 - COST, k); break
    else:
        out["60일"] = (c[i + 60] / e - 1 - COST, i + 60)
    # 2) app: stop to break-even at +1R, +1R at +2R, +2R at +3R (raised on closes)
    s = stop
    for k in range(i + 1, i + 1 + MAXH):
        if l[k] <= s:
            out["앱 손절상향"] = ((min(o[k], s) if k > i + 1 else s) / e - 1 - COST, k); break
        g = (c[k] - e) / r
        s = max(s, e + 2 * r if g >= 3 else e + r if g >= 2 else e if g >= 1 else s)
    else:
        out["앱 손절상향"] = (c[i + MAXH] / e - 1 - COST, i + MAXH)
    # 3) 7% stop, sell next open after a close under the 50-day line
    for k in range(i + 1, i + 1 + MAXH):
        if l[k] <= stop:
            out["50일선 이탈"] = ((min(o[k], stop) if k > i + 1 else stop) / e - 1 - COST, k); break
        if c[k] < s50[k]:
            out["50일선 이탈"] = (o[k + 1] / e - 1 - COST, k + 1); break
    else:
        out["50일선 이탈"] = (c[i + MAXH] / e - 1 - COST, i + MAXH)
    return out


def main(path):
    ohlcv = pickle.load(open(path, "rb"))["ohlcv_map"]
    m, setup, risk_off, idx, names = build(ohlcv)
    c = m["Close"]
    rs = sum(w * (c / c.shift(n) - 1).rank(axis=1, pct=True) for w, n in ((0.4, 63), (0.3, 126), (0.3, 252)))
    rank = (rs.rank(axis=1, pct=True) * 98 + 1).round()
    spy_o, spy_c = ohlcv["SPY"]["Open"].reindex(idx).values, ohlcv["SPY"]["Close"].reindex(idx).values
    vcp, T, last = DEFAULT_CONFIG["vcp"], defaultdict(list), {}
    N = len(idx)
    for t in names:
        days = np.flatnonzero(setup[t].values)
        if not len(days): continue
        a = {f: m[f][t].values for f in m}; s50 = c[t].rolling(50).mean().values; full = None
        for i in days:
            if i < 260 or i + 2 >= N: continue
            win = {f: a[f][i - 252:i] for f in a}
            if any(np.isnan(x).any() for x in win.values()): continue
            hi60 = win["High"][-60:].max(); close, prev = a["Close"][i], win["Close"][-1]
            if not (prev <= hi60 < close <= hi60 * CHASE): continue
            e = a["Open"][i + 1]
            if not np.isfinite(e) or e < hi60 or e > hi60 * CHASE: continue
            if i + 1 + MAXH + 1 >= N: continue
            seg = a["Close"][i + 1:i + 2 + MAXH]
            if np.isnan(seg).any() or np.isnan(a["Open"][i+1:i+3+MAXH]).any(): continue
            st = seg[1:] / seg[:-1]
            if st.max() > 3 or st.min() < .25: continue
            res = extract_waves(*(win[f].tolist() for f in ("Open", "High", "Low", "Close", "Volume")), win["Volume"][-50:].mean())
            tags = ["전체 돌파"]
            if full is None: full = pd.DataFrame(a, index=idx)
            if detect_vcp_pattern(full.iloc[i - 260:i + 1], vcp)["pattern_status"] in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED"): tags.append("현재 앱 판정")
            if len(res["waves"]) >= 2 and chart_status(res, win["Low"].tolist(), win["Close"].tolist(), hi60) == "VCP_TRUE": tags.append("차트 판정(2단계)")
            ex = None
            for tag in tags:
                if i - last.get((tag, t), -999) < COOLDOWN: continue
                last[(tag, t)] = i
                ex = ex or exits(a["Open"], a["High"], a["Low"], a["Close"], s50, i)
                for name, (ret, k) in ex.items():
                    bench = spy_c[min(k, N - 1)] / spy_o[i + 1] - 1
                    T[(tag, name)].append((idx[i], ret, bench, k - i, bool(risk_off.iloc[i]), rank[t].iloc[i]))
    s = pd.Series(spy_c, idx)
    print(f"[EDGE] 기간 {idx[260].date()} ~ {idx[N-1-MAXH-2].date()} 진입, SPY 60일 평균 {(s.shift(-60)/s-1).iloc[260:N-252].mean()*100:+.2f}%", flush=True)
    rng = np.random.default_rng(3)

    def show(label, D):
        if len(D) < 20: print(f"[EDGE] {label} n={len(D)}"); return
        x = D.r - D.b; g = [v.values for _, v in x.groupby(D.d.dt.to_period("M"))]
        S = np.array([[v.sum(), len(v)] for v in g]); bs = []
        for _ in range(3000):
            p = S[rng.integers(0, len(S), len(S))].sum(0); bs.append(p[0] / p[1])
        w, lo = D.r[D.r > 0], D.r[D.r <= 0]
        print(f"[EDGE] {label:34s} n={len(D):5d} 평균{D.r.mean()*100:+6.2f}% 승률{(D.r>0).mean()*100:4.0f}% 이익{w.mean()*100:+5.1f}% 손실{lo.mean()*100:+5.1f}% 보유{D.h.mean():4.0f}일 | 같은 기간 SPY{D.b.mean()*100:+6.2f}% 초과{x.mean()*100:+6.2f}% (95% {np.percentile(bs,2.5)*100:+.2f}~{np.percentile(bs,97.5)*100:+.2f})", flush=True)
    for key in sorted(T):
        D = pd.DataFrame(T[key], columns="d r b h off rs".split()); show(" / ".join(key), D)
        if key[0] != "전체 돌파":
            show("   RS 90 이상", D[D.rs >= 90]); show("   RS 70~89", D[D.rs < 90])
            mid = D.d.sort_values().iloc[len(D) // 2]; show("   전반", D[D.d < mid]); show("   후반", D[D.d >= mid])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ohlcv_cache.pkl")
