"""Swing-based VCP detection: the chart's wave extraction (index.html) as one stored verdict with a readable checklist."""

from typing import Dict, List, Optional

def _depth(hi: float, lo: float) -> float:
    return round((hi - lo) / hi * 100.0, 1) if hi > 0 else 0.0


def _window_start(o: List[float], h: List[float], c: List[float]) -> int:
    """Last 120 bars, restarted after a big gap up (>= 20%, or >= 15% clear of the previous base)."""
    base = max(0, len(c) - 120)
    n = len(c) - base
    for i in range(n - 30, 0, -1):
        k = base + i
        prev = c[k - 1]
        if prev <= 0:
            continue
        gap = (o[k] - prev) / prev * 100.0
        if gap < 15.0:
            continue
        prior_hi = max(h[base + max(0, i - 40):k])
        if gap >= 20.0 or o[k] > prior_hi * 1.05:
            return k
    return base


def extract_waves(o, h, l, c, v, avg_vol: float) -> Dict:
    """Returns {"waves": [...], "deeper": bool}. Wave bar numbers are absolute positions in the input lists."""
    if len(c) < 30:
        return {"waves": [], "deeper": False}
    s0 = _window_start(o, h, c)
    H, L, C, V = h[s0:], l[s0:], c[s0:], v[s0:]
    n = len(C)
    trs = [max(H[i] - L[i], abs(H[i] - C[i - 1]), abs(L[i] - C[i - 1])) for i in range(max(1, n - 14), n)]
    atr = (sum(trs) / len(trs)) / (C[-1] or 1) * 100.0 if trs else 3.0
    rev = max(4.0, min(8.5, atr * 1.55)) / 100.0

    swings = []  # (is_high, bar, price, forming)
    d, hi_i, hi, lo_i, lo = 0, 0, H[0], 0, L[0]
    for i in range(1, n):
        hh, ll = H[i], L[i]
        if d == 0:
            if hh > hi:
                hi, hi_i = hh, i
            if ll < lo:
                lo, lo_i = ll, i
            if (hi - ll) / hi >= rev and i - hi_i >= 3:
                swings.append((True, hi_i, hi, False)); d, lo, lo_i = -1, ll, i
            elif lo > 0 and (hh - lo) / lo >= rev and i - lo_i >= 3:
                swings.append((False, lo_i, lo, False)); d, hi, hi_i = 1, hh, i
        elif d == 1:
            if hh >= hi:
                hi, hi_i = hh, i
            if (hi - ll) / hi >= rev and i - hi_i >= 3:
                swings.append((True, hi_i, hi, False)); d, lo, lo_i = -1, ll, i
        else:
            if ll <= lo:
                lo, lo_i = ll, i
            if lo > 0 and (hh - lo) / lo >= rev and i - lo_i >= 3:
                swings.append((False, lo_i, lo, False)); d, hi, hi_i = 1, hh, i
    if d == -1 and lo_i > hi_i and (hi - lo) / hi >= 0.02:
        swings += [(True, hi_i, hi, False), (False, lo_i, lo, True)]
    elif d == 1 and hi_i < n - 1:
        p = min(range(hi_i + 1, n), key=lambda i: L[i])
        if (hi - L[p]) / hi >= 0.02:
            swings += [(True, hi_i, hi, False), (False, p, L[p], True)]

    merged = []
    for a, b in zip(swings, swings[1:]):
        if not (a[0] and not b[0]):
            continue
        merged.append({"high": round(a[2], 2), "low": round(b[2], 2), "hi_bar": a[1], "lo_bar": b[1], "depth": _depth(a[2], b[2]), "forming": b[3]})
        while len(merged) >= 2 and merged[-1]["low"] <= merged[-2]["low"] * 1.005 and merged[-1]["high"] <= merged[-2]["high"] * 1.03:
            x = merged.pop()
            merged[-1].update(low=x["low"], lo_bar=x["lo_bar"], forming=x["forming"], depth=_depth(merged[-1]["high"], x["low"]))
    if not merged:
        return {"waves": [], "deeper": False}

    def deepest(frm):
        return max(range(frm, len(merged)), key=lambda i: (merged[i]["depth"], -i))
    start = deepest(0)
    for i in range(start + 1, len(merged)):
        if merged[i]["high"] >= merged[start]["high"] * 1.25 and len(merged) - i >= 2:
            start = deepest(i)
            break
    b = merged[start]
    deeper = any(m["depth"] >= 8.0 and b["high"] <= m["high"] * 1.08 and b["low"] < m["low"] * 0.99 for m in merged[:start])

    waves = merged[start:]
    changed = True
    while changed and len(waves) >= 3:
        changed = False
        for i in range(1, len(waves) - 1):
            p, q, r = waves[i - 1], waves[i], waves[i + 1]
            if q["low"] > p["low"] and r["high"] > q["high"] * 1.015 and r["depth"] > q["depth"]:
                waves = waves[:i] + waves[i + 1:]
                changed = True
                break
    if len(waves) > 4:
        waves = [waves[0]] + waves[-3:]
    ref = avg_vol if avg_vol > 0 else sum(V) / n
    out = []
    for w in waves:
        seg = V[w["hi_bar"]:w["lo_bar"] + 1]
        out.append({**w, "hi_bar": w["hi_bar"] + s0, "lo_bar": w["lo_bar"] + s0,
                    "vol_ratio": round(sum(seg) / len(seg) / ref, 2) if ref > 0 and seg else None})
    return {"waves": out, "deeper": deeper}


def _below_sma50(l, c, lo_bar: int) -> bool:
    if len(c) < 100:
        return False
    now = sum(c[-50:]) / 50
    then = sum(c[lo_bar - 49:lo_bar + 1]) / 50 if lo_bar >= 49 else None
    return round((c[-1] - now) / now * 100, 1) < 0 or (then is not None and round((l[lo_bar] - then) / then * 100, 1) < -3.0)


def chart_status(res: Dict, l, c, pivot_ref: float) -> str:
    """Same verdict as the chart badge."""
    w = res["waves"]
    if not w:
        return "VCP_FAIL"
    t1, last = w[0]["depth"], w[-1]
    mono = all(b["depth"] <= a["depth"] * 1.08 for a, b in zip(w, w[1:]))
    flags = (res["deeper"] or (pivot_ref > 0 and round((last["high"] - pivot_ref) / pivot_ref * 100, 1) < -5.0)
             or _below_sma50(l, c, last["lo_bar"]))
    if len(w) < 2:
        return "VCP_FAIL"
    if t1 < 8.0 and last["depth"] <= 6.0 and mono:
        return "VCP_FORMING" if flags else "FLAT_BASE"
    if mono and last["depth"] < t1 and last["depth"] <= 12.0 and t1 >= 8.0:
        if flags:
            return "VCP_FORMING"
        return "VCP_TRUE" if last["vol_ratio"] is None or last["vol_ratio"] < 1.0 else "VCP_PRICE_ONLY"
    return "VCP_FAIL"


def assess(candles: List[Dict], pivot: Optional[float]) -> Optional[Dict]:
    """
    Verdict and checklist from the SAME daily candles the chart draws, prepared exactly as the chart does.
    Informational for now: ranking, scores and breakout lists do not read it.
    """
    k = candles[-252:]
    if len(k) < 61 or not pivot:
        return None
    o, h, l, c, v = ([x[f] for x in k] for f in ("open", "high", "low", "close", "volume"))
    avg50, prev50 = sum(v[-50:]) / 50, sum(v[-51:-1]) / 50
    if c[-1] > max(h[-60:-1]) and prev50 > 0 and v[-1] / prev50 >= 1.40:  # breakout day: judge the base before it
        o, h, l, c, v, k = o[:-1], h[:-1], l[:-1], c[:-1], v[:-1], k[:-1]
    res = extract_waves(o, h, l, c, v, avg50)
    w = res["waves"]
    out = {"status": chart_status(res, l, c, float(pivot)), "waves": [
        {"hi_date": k[x["hi_bar"]]["time"], "lo_date": k[x["lo_bar"]]["time"], "high": x["high"], "low": x["low"],
         "depth_pct": x["depth"], "vol_ratio": x["vol_ratio"], "forming": x["forming"]} for x in w]}
    if w:
        first, last = w[0]["depth"], w[-1]
        flat = first < 8.0 and last["depth"] <= 6.0
        below = _below_sma50(l, c, last["lo_bar"])
        far = round((last["high"] - pivot) / pivot * 100, 1) < -5.0
        out["days_since_high"] = len(c) - 1 - last["hi_bar"]
        out["checks"] = {
            "count": len(w) >= 2,
            "shrink": len(w) >= 2 and all(b["depth"] <= a["depth"] * 1.08 for a, b in zip(w, w[1:])) and (flat or last["depth"] < first),
            "final": flat or (first >= 8.0 and last["depth"] <= 12.0),
            "volume": last["vol_ratio"] is None or last["vol_ratio"] < 1.0,
            "structure": not (res["deeper"] or below or far),
        }
        out["flags"] = [n for n, bad in (("deeper", res["deeper"]), ("below50", below), ("far", far)) if bad]
    return out
