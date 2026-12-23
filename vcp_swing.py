"""Swing-based VCP detection: the chart's wave extraction (index.html) plus stricter completion rules."""

from typing import Dict, List, Optional

RULES = {"shrink": 0.75, "final_depth": 10.0, "final_volume": 0.85, "settle_bars": 5, "min_base_bars": 15, "max_waves": 4, "min_first_depth": 8.0}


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
    if mono and last["depth"] < t1 <= 1000 and last["depth"] <= 12.0 and t1 >= 8.0:
        if flags:
            return "VCP_FORMING"
        return "VCP_TRUE" if last["vol_ratio"] is None or last["vol_ratio"] < 1.0 else "VCP_PRICE_ONLY"
    return "VCP_FAIL"


def strict_checks(res: Dict, l, c, rules: Optional[Dict] = None) -> Dict[str, bool]:
    """Every completion rule by name, so the app can say exactly what is missing."""
    r = {**RULES, **(rules or {})}
    w = res["waves"]
    if len(w) < 2:
        return {"waves": False}
    last, n = w[-1], len(c)
    return {
        "waves": len(w) <= r["max_waves"] and w[0]["depth"] >= r["min_first_depth"],
        "base_length": n - 1 - w[0]["hi_bar"] >= r["min_base_bars"],
        "settled": (not last["forming"]) or n - 1 - last["hi_bar"] >= r["settle_bars"],
        "shrink": all(b["depth"] <= a["depth"] * r["shrink"] for a, b in zip(w, w[1:])),
        "final_depth": last["depth"] <= r["final_depth"],
        "volume": last["vol_ratio"] is not None and last["vol_ratio"] <= r["final_volume"],
        "structure": not res["deeper"] and not _below_sma50(l, c, last["lo_bar"]),
    }
