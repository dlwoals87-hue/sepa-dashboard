"""Automated Forward Signal Tracker & Strategy Win-Rate Verifier with Step-by-Step Event Log."""

import json
import os
from typing import Dict, List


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
        new_bars = df[df.index.strftime("%Y-%m-%d") > last_proc]
        if new_bars.empty:
            continue

        events = sig.setdefault("events", [])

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
                if sig.get("regime") == "RISK_OFF" and (sig.get("rs") or 0) < 90:
                    sig["status"] = "SKIPPED_RISK_OFF"
                    sig["note"] = "시장 상태 RISK_OFF(매수 중단)로 자동 패스"
                    events.append({"date": bar_dt, "action": "SKIP", "price": round(o_px, 2), "note": sig["note"]})
                    sig["last_updated_date"] = bar_dt
                    break
                if o_px > piv * 1.05:
                    sig["status"] = "SKIPPED_GAP_UP"
                    sig["note"] = f"익일 시가(${o_px:.2f}) 피벗 +5% 초과로 추격 미진입"
                    events.append({"date": bar_dt, "action": "SKIP", "price": round(o_px, 2), "note": sig["note"]})
                    sig["last_updated_date"] = bar_dt
                    break
                if o_px < piv * 0.97:
                    sig["status"] = "SKIPPED_WEAK_OPEN"
                    sig["note"] = f"익일 시가(${o_px:.2f}) 피벗 -3% 하회로 미진입"
                    events.append({"date": bar_dt, "action": "SKIP", "price": round(o_px, 2), "note": sig["note"]})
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
                sig["rem_weight"] = 1.0
                sig["realized_r_sum"] = 0.0
                sig["hit_1r"] = False
                sig["hit_2r"] = False
                sig["hit_3r"] = False
                sig["peak_price"] = round(h_px, 2)
                sig["current_price"] = round(c_px, 2)
                sig["max_r"] = round((h_px - entry_px) / r_unit, 2)
                sig["current_r"] = round((c_px - entry_px) / r_unit, 2)
                events.append({"date": bar_dt, "action": "BUY", "price": entry_px, "note": f"익일 시가 진입 (손절선 ${stop_px:.2f}, 1R=${r_unit:.2f})"})

                if l_px <= stop_px:
                    sig["exit_date"] = bar_dt
                    sig["exit_price"] = stop_px
                    sig["final_r"] = -1.0
                    sig["status"] = "CLOSED_LOSS"
                    sig["note"] = "진입 당일 -7% 손절"
                    events.append({"date": bar_dt, "action": "STOP_LOSS", "price": stop_px, "note": "진입 당일 -7% 손절 (-1.00R)"})
                    sig["last_updated_date"] = bar_dt
                    break

                if h_px >= (entry_px + r_unit * 3):
                    sig["hit_1r"] = True
                    sig["hit_2r"] = True
                    sig["hit_3r"] = True
                    sig["stop_price"] = round(entry_px + r_unit * 2, 2)
                elif h_px >= (entry_px + r_unit * 2):
                    sig["hit_1r"] = True
                    sig["hit_2r"] = True
                    sig["stop_price"] = round(entry_px + r_unit, 2)
                elif h_px >= (entry_px + r_unit):
                    sig["hit_1r"] = True
                    sig["stop_price"] = round(entry_px, 2)
                sig["last_updated_date"] = bar_dt
                continue

            # Already OPEN
            entry_px = float(sig["entry_price"])
            stop_px = float(sig["stop_price"])
            r_unit = float(sig["r_unit"])
            rem_w = float(sig.get("rem_weight", 1.0))
            real_r = float(sig.get("realized_r_sum", 0.0))

            if o_px <= stop_px:
                exit_px = round(o_px, 2)
                leg_r = ((exit_px - entry_px) / r_unit) * rem_w
                final_r = round(real_r + leg_r, 2)
                sig["exit_date"] = bar_dt
                sig["exit_price"] = exit_px
                sig["final_r"] = final_r
                sig["status"] = "CLOSED_WIN" if final_r > 0 else "CLOSED_LOSS"
                sig["note"] = f"시가 갭하락 손절/보호선 청산 (${exit_px:.2f})"
                events.append({"date": bar_dt, "action": "EXIT_STOP", "price": exit_px, "note": f"{sig['note']} → 최종 {final_r:+.2f}R"})
                sig["last_updated_date"] = bar_dt
                break
            if l_px <= stop_px:
                exit_px = round(stop_px, 2)
                leg_r = ((exit_px - entry_px) / r_unit) * rem_w
                final_r = round(real_r + leg_r, 2)
                sig["exit_date"] = bar_dt
                sig["exit_price"] = exit_px
                sig["final_r"] = final_r
                sig["status"] = "CLOSED_WIN" if final_r > 0 else "CLOSED_LOSS"
                sig["note"] = f"손절/보호선 도달 청산 (${exit_px:.2f})"
                events.append({"date": bar_dt, "action": "EXIT_STOP", "price": exit_px, "note": f"{sig['note']} → 최종 {final_r:+.2f}R"})
                sig["last_updated_date"] = bar_dt
                break

            peak_px = max(float(sig.get("peak_price") or entry_px), h_px)
            sig["peak_price"] = round(peak_px, 2)
            sig["current_price"] = round(c_px, 2)
            sig["max_r"] = round((peak_px - entry_px) / r_unit, 2)
            sig["current_r"] = round(real_r + (((c_px - entry_px) / r_unit) * rem_w), 2)

            if not sig.get("hit_1r") and h_px >= (entry_px + r_unit):
                sig["hit_1r"] = True
                if entry_px > sig["stop_price"]:
                    sig["stop_price"] = round(entry_px, 2)
                events.append({"date": bar_dt, "action": "MOVE_STOP_1R", "price": round(entry_px + r_unit, 2), "note": f"+1R 도달 → 보호선 본전(${entry_px:.2f}) 이동"})

            if not sig.get("hit_2r") and h_px >= (entry_px + r_unit * 2):
                sig["hit_2r"] = True
                p2r = round(entry_px + r_unit * 2, 2)
                sell_w = round(rem_w / 3.0, 4)
                real_r += 2.0 * sell_w
                rem_w = round(rem_w - sell_w, 4)
                sig["realized_r_sum"] = real_r
                sig["rem_weight"] = rem_w
                new_stop = round(entry_px + r_unit, 2)
                if new_stop > sig["stop_price"]:
                    sig["stop_price"] = new_stop
                events.append({"date": bar_dt, "action": "PARTIAL_2R", "price": p2r, "note": f"+2R 도달 → 1/3 분할익절 + 보호선 +1R(${new_stop:.2f}) 상향"})

            if not sig.get("hit_3r") and h_px >= (entry_px + r_unit * 3):
                sig["hit_3r"] = True
                p3r = round(entry_px + r_unit * 3, 2)
                sell_w = round(rem_w / 2.0, 4) if rem_w > 0.3 else 0.0
                if sell_w > 0:
                    real_r += 3.0 * sell_w
                    rem_w = round(rem_w - sell_w, 4)
                    sig["realized_r_sum"] = real_r
                    sig["rem_weight"] = rem_w
                new_stop = round(entry_px + r_unit * 2, 2)
                if new_stop > sig["stop_price"]:
                    sig["stop_price"] = new_stop
                events.append({"date": bar_dt, "action": "PARTIAL_3R", "price": p3r, "note": f"+3R 도달 → 추가 분할익절 + 보호선 +2R(${new_stop:.2f}) 상향"})

            if sig.get("hit_2r"):
                sub_df = df.loc[:bar_idx]
                if len(sub_df) >= 20:
                    sma20 = float(sub_df["Close"].tail(20).mean())
                    if c_px < sma20:
                        exit_px = round(c_px, 2)
                        leg_r = ((exit_px - entry_px) / r_unit) * float(sig.get("rem_weight", rem_w))
                        final_r = round(float(sig.get("realized_r_sum", real_r)) + leg_r, 2)
                        sig["exit_date"] = bar_dt
                        sig["exit_price"] = exit_px
                        sig["final_r"] = final_r
                        sig["status"] = "CLOSED_WIN" if final_r > 0 else "CLOSED_LOSS"
                        sig["note"] = f"+2R 달성 후 20일선(${sma20:.2f}) 이탈 최종 익절"
                        events.append({"date": bar_dt, "action": "EXIT_20SMA", "price": exit_px, "note": f"{sig['note']} → 최종 {final_r:+.2f}R"})
                        sig["last_updated_date"] = bar_dt
                        break

            sig["last_updated_date"] = bar_dt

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
                "events": [{"date": trade_date, "action": "SIGNAL", "price": st.get("pivot"), "note": f"VCP + 피벗(${st.get('pivot')}) 돌파 확인 (거래량 {st.get('vol_ratio')}x)"}],
                "note": "VCP + 피벗 돌파 확인 자동 포착 (익일 시가 진입 대기)",
            })
            active_tickers.add(sym)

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
