"""Automated Forward Signal Tracker & Strategy Win-Rate Verifier."""

import json
import os
from typing import Dict, List, Optional


def _summarize_closed(signals: List[Dict]) -> Dict:
    closed = [s for s in signals if s.get("status") in ("CLOSED_WIN", "CLOSED_LOSS") and isinstance(s.get("final_r"), (int, float))]
    if not closed:
        return {
            "closed_count": 0,
            "win_rate_pct": None,
            "avg_win_r": None,
            "avg_loss_r": None,
            "expectancy_r": None,
            "profit_factor": None,
        }
    r_vals = [float(s["final_r"]) for s in closed]
    wins = [r for r in r_vals if r > 0]
    losses = [r for r in r_vals if r <= 0]
    wr = len(wins) / len(r_vals)
    avg_w = sum(wins) / len(wins) if wins else 0.0
    avg_l = sum(losses) / len(losses) if losses else 0.0
    exp = (wr * avg_w) + ((1.0 - wr) * avg_l)
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else ("INF" if gross_win > 0 else None)
    return {
        "closed_count": len(closed),
        "win_rate_pct": round(wr * 100.0, 1),
        "avg_win_r": round(avg_w, 2),
        "avg_loss_r": round(avg_l, 2),
        "expectancy_r": round(exp, 2),
        "profit_factor": pf,
    }


def update_signal_tracker(
    tracker_path: str,
    analyzed_stocks: List[Dict],
    ohlcv_map: Dict,
    regime: Dict,
    trade_date: str,
) -> Dict:
    os.makedirs(os.path.dirname(tracker_path) or ".", exist_ok=True)
    if os.path.exists(tracker_path):
        try:
            with open(tracker_path, "r", encoding="utf-8") as f:
                tracker = json.load(f)
        except Exception:
            tracker = {"signals": []}
    else:
        tracker = {"signals": []}

    signals: List[Dict] = tracker.get("signals", [])
    reg_name = (regime or {}).get("regime", "CAUTION")

    # 1. Update PENDING_ENTRY and OPEN signals using bars strictly after signal_date
    for sig in signals:
        status = sig.get("status")
        if status not in ("PENDING_ENTRY", "OPEN"):
            continue
        sym = sig.get("ticker")
        df = ohlcv_map.get(sym)
        if df is None or df.empty:
            continue

        sig_dt = sig.get("signal_date", "")
        last_proc = sig.get("last_updated_date", sig_dt)
        # Filter bars strictly after last_updated_date
        new_bars = df[df.index.strftime("%Y-%m-%d") > last_proc]
        if new_bars.empty:
            continue

        for bar_idx, row in new_bars.iterrows():
            bar_dt = bar_idx.strftime("%Y-%m-%d")
            o_px = float(row["Open"])
            h_px = float(row["High"])
            l_px = float(row["Low"])
            c_px = float(row["Close"])

            if sig.get("status") == "PENDING_ENTRY":
                piv = float(sig.get("pivot") or 0)
                if piv <= 0:
                    sig["status"] = "SKIPPED_INVALID_PIVOT"
                    sig["last_updated_date"] = bar_dt
                    break
                if o_px > piv * 1.05:
                    sig["status"] = "SKIPPED_GAP_UP"
                    sig["note"] = f"익일 시가(${o_px:.2f}) 피벗 +5% 초과로 추격 미진입"
                    sig["last_updated_date"] = bar_dt
                    break
                if o_px < piv * 0.97:
                    sig["status"] = "SKIPPED_WEAK_OPEN"
                    sig["note"] = f"익일 시가(${o_px:.2f}) 피벗 -3% 하회로 미진입"
                    sig["last_updated_date"] = bar_dt
                    break

                entry_px = round(o_px, 2)
                stop_px = round(entry_px * 0.93, 2)
                r_unit = max(0.01, round(entry_px - stop_px, 4))
                sig["status"] = "OPEN"
                sig["entry_date"] = bar_dt
                sig["entry_price"] = entry_px
                sig["initial_stop"] = stop_px
                sig["stop_price"] = stop_px
                sig["r_unit"] = r_unit
                sig["peak_price"] = round(h_px, 2)
                sig["current_price"] = round(c_px, 2)
                sig["max_r"] = round((h_px - entry_px) / r_unit, 2)
                sig["current_r"] = round((c_px - entry_px) / r_unit, 2)
                sig["hit_2r"] = h_px >= (entry_px + r_unit * 2)
                # Same-day stop check after open
                if l_px <= stop_px:
                    sig["exit_date"] = bar_dt
                    sig["exit_price"] = stop_px
                    sig["final_r"] = -1.0
                    sig["status"] = "CLOSED_LOSS"
                    sig["note"] = "진입 당일 -7% 손절"
                    sig["last_updated_date"] = bar_dt
                    break
                if h_px >= (entry_px + r_unit * 2):
                    sig["hit_2r"] = True
                    sig["stop_price"] = round(entry_px + r_unit, 2)
                elif h_px >= (entry_px + r_unit):
                    sig["stop_price"] = round(entry_px, 2)
                sig["last_updated_date"] = bar_dt
                continue

            # Already OPEN
            entry_px = float(sig["entry_price"])
            stop_px = float(sig["stop_price"])
            r_unit = float(sig["r_unit"])

            # Conservative gap-down or intraday stop check
            if o_px <= stop_px:
                exit_px = round(o_px, 2)
                final_r = round((exit_px - entry_px) / r_unit, 2)
                sig["exit_date"] = bar_dt
                sig["exit_price"] = exit_px
                sig["final_r"] = final_r
                sig["status"] = "CLOSED_WIN" if final_r > 0 else "CLOSED_LOSS"
                sig["note"] = f"시가 갭하락 손절/보호선 청산 (${exit_px:.2f})"
                sig["last_updated_date"] = bar_dt
                break
            if l_px <= stop_px:
                exit_px = round(stop_px, 2)
                final_r = round((exit_px - entry_px) / r_unit, 2)
                sig["exit_date"] = bar_dt
                sig["exit_price"] = exit_px
                sig["final_r"] = final_r
                sig["status"] = "CLOSED_WIN" if final_r > 0 else "CLOSED_LOSS"
                sig["note"] = f"장중 손절/보호선 도달 (${exit_px:.2f})"
                sig["last_updated_date"] = bar_dt
                break

            # Update peak & R
            peak_px = max(float(sig.get("peak_price") or entry_px), h_px)
            sig["peak_price"] = round(peak_px, 2)
            sig["current_price"] = round(c_px, 2)
            sig["max_r"] = round((peak_px - entry_px) / r_unit, 2)
            sig["current_r"] = round((c_px - entry_px) / r_unit, 2)

            if h_px >= (entry_px + r_unit * 2):
                sig["hit_2r"] = True
                new_stop = round(entry_px + r_unit, 2)
                if new_stop > stop_px:
                    sig["stop_price"] = new_stop
            elif h_px >= (entry_px + r_unit):
                new_stop = round(entry_px, 2)
                if new_stop > stop_px:
                    sig["stop_price"] = new_stop

            # Trend exit after hitting +2R: close below 20D SMA
            if sig.get("hit_2r"):
                sub_df = df.loc[:bar_idx]
                if len(sub_df) >= 20:
                    sma20 = float(sub_df["Close"].tail(20).mean())
                    if c_px < sma20:
                        exit_px = round(c_px, 2)
                        final_r = round((exit_px - entry_px) / r_unit, 2)
                        sig["exit_date"] = bar_dt
                        sig["exit_price"] = exit_px
                        sig["final_r"] = final_r
                        sig["status"] = "CLOSED_WIN" if final_r > 0 else "CLOSED_LOSS"
                        sig["note"] = f"+2R 달성 후 20일선(${sma20:.2f}) 이탈 익절"
                        sig["last_updated_date"] = bar_dt
                        break

            sig["last_updated_date"] = bar_dt

    # 2. Capture NEW qualifying signals today (Minervini TT PASS + RS>=70 + VCP + EOD CONFIRMED/ACTIONABLE)
    active_tickers = {s.get("ticker") for s in signals if s.get("status") in ("PENDING_ENTRY", "OPEN")}
    for st in analyzed_stocks:
        sym = st.get("ticker")
        if not sym or sym in active_tickers:
            continue
        if (
            st.get("universe_status") == "ACTIONABLE"
            and st.get("tt_status") == "PASS"
            and (st.get("system_rs_rank") or 0) >= 70
            and st.get("pattern_status") in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED")
            and st.get("entry_status") in ("EOD CONFIRMED", "ACTIONABLE")
        ):
            signals.insert(0, {
                "signal_id": f"SIG-{trade_date.replace('-', '')}-{sym}",
                "signal_date": trade_date,
                "ticker": sym,
                "name": st.get("name", sym),
                "sector": st.get("sector", ""),
                "regime": reg_name,
                "rs": st.get("system_rs_rank"),
                "pattern_status": st.get("pattern_status"),
                "pivot": st.get("pivot"),
                "vol_ratio": st.get("vol_ratio"),
                "status": "PENDING_ENTRY",
                "last_updated_date": trade_date,
                "note": "VCP + 피벗 돌파 확인 자동 포착 (익일 시가 진입 대기)",
            })
            active_tickers.add(sym)

    # Keep latest 500 signals
    signals = signals[:500]
    summary = _summarize_closed(signals)
    by_regime = {}
    for rk in ("RISK_ON", "CAUTION", "DEFENSIVE", "RISK_OFF"):
        sub = [s for s in signals if s.get("regime") == rk]
        if sub:
            st_sum = _summarize_closed(sub)
            st_sum["total"] = len(sub)
            by_regime[rk] = st_sum

    payload = {
        "updated_at": trade_date,
        "total_signals": len(signals),
        "open_count": sum(1 for s in signals if s.get("status") in ("PENDING_ENTRY", "OPEN")),
        "skipped_count": sum(1 for s in signals if str(s.get("status", "")).startswith("SKIPPED")),
        "summary": summary,
        "by_regime": by_regime,
        "signals": signals,
    }
    with open(tracker_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload
