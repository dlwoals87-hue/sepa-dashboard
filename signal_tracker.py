"""Automated Forward Signal Tracker & Strategy Win-Rate Verifier (Step 3-B Hardened v3).

Key guarantees:
  - Policy A (User-defined conservative rule, NOT official Minervini rule):
    RISK_OFF blocks ALL new entries (even RS >= 90), while existing OPEN positions
    continue to be tracked and managed normally.
  - Strict causal regime resolution:
    Entry at day D Open uses ONLY the confirmed regime of the exact prior US trading day,
    never D's Close regime and never a future/stale regime applied retroactively.
  - US market calendar & DST-aware freshness verification (America/New_York, NYSE/NASDAQ holidays).
  - Trading-day continuity guard:
    Missing trading days or corrupted bars halt `last_updated_date` progression so they are
    never permanently skipped and are reprocessed in chronological order once data recovers.
  - Strict OHLCV & pivot integrity:
    Rejects 0/negative volume, <=0 prices, NaN/Inf, invalid OHLC, incomplete bars,
    duplicate/non-monotonic dates, stale individual-stock bars, analysis_trade_date mismatch,
    and unconfirmed pivot breakouts on trade_date.
  - Atomic JSON writes (`tmp` + `os.fsync` + `os.replace`) and corrupted-JSON backup.
  - Permanent retention of ALL historical signals without retroactive mutation.
"""

import json
import math
import os
import shutil
from datetime import date, datetime, time as dt_time, timedelta, timezone
from typing import Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo


ENGINE_VERSION = "pattern_engine_v73"  # entry and exit rules; the scorecard fields do not change them
US_EASTERN = ZoneInfo("America/New_York")
US_MARKET_CLOSE_CUTOFF = dt_time(16, 15)
BACKFILL_SESSIONS = 10  # how far back a session no run evaluated is still made up for

# Closures the holiday rules cannot know (national mourning, storms). Add new ones through register_closures().
UNSCHEDULED_CLOSURES: Set[str] = {"2018-12-05", "2025-01-09"}


def register_closures(days) -> None:
    UNSCHEDULED_CLOSURES.update(days)


def _gregorian_easter(year: int) -> date:
    """Computes Easter Sunday using the Meeus/Jones/Butcher Gregorian algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_holiday(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    offset = (weekday - d.weekday()) % 7
    return d + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        d = date(year, 12, 31)
    else:
        d = date(year, month + 1, 1) - timedelta(days=1)
    offset = (d.weekday() - weekday) % 7
    return d - timedelta(days=offset)


def us_market_holidays(year: int) -> Set[date]:
    """Returns standard NYSE/NASDAQ full-day market holidays for a given year."""
    holidays = {
        _observed_holiday(date(year, 1, 1)),       # New Year's Day
        _nth_weekday(year, 1, 0, 3),               # MLK Jr. Day (3rd Mon Jan)
        _nth_weekday(year, 2, 0, 3),               # Presidents' Day (3rd Mon Feb)
        _gregorian_easter(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),                 # Memorial Day (last Mon May)
        _observed_holiday(date(year, 7, 4)),       # Independence Day
        _nth_weekday(year, 9, 0, 1),               # Labor Day (1st Mon Sep)
        _nth_weekday(year, 11, 3, 4),              # Thanksgiving (4th Thu Nov)
        _observed_holiday(date(year, 12, 25)),     # Christmas Day
    }
    if year >= 2022:
        holidays.add(_observed_holiday(date(year, 6, 19)))  # Juneteenth
    return holidays


def is_us_trading_day(d: date) -> bool:
    if d.weekday() >= 5 or d.strftime("%Y-%m-%d") in UNSCHEDULED_CLOSURES:
        return False
    hols = us_market_holidays(d.year - 1) | us_market_holidays(d.year) | us_market_holidays(d.year + 1)
    return d not in hols


def next_us_trading_day(d_str: str) -> str:
    d = datetime.strptime(d_str, "%Y-%m-%d").date() + timedelta(days=1)
    for _ in range(15):
        if is_us_trading_day(d):
            return d.strftime("%Y-%m-%d")
        d += timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def prev_us_trading_day(d_str: str) -> str:
    d = datetime.strptime(d_str, "%Y-%m-%d").date() - timedelta(days=1)
    for _ in range(15):
        if is_us_trading_day(d):
            return d.strftime("%Y-%m-%d")
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _has_trading_day_strictly_between(d1_str: str, d2_str: str) -> bool:
    d1 = datetime.strptime(d1_str, "%Y-%m-%d").date() + timedelta(days=1)
    d2 = datetime.strptime(d2_str, "%Y-%m-%d").date()
    while d1 < d2:
        if is_us_trading_day(d1):
            return True
        d1 += timedelta(days=1)
    return False


def get_latest_completed_us_trading_day(now_utc: Optional[datetime] = None) -> str:
    """Returns the latest US market trading day (YYYY-MM-DD) whose regular close has completed (EST/EDT aware)."""
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now_et = now_utc.astimezone(US_EASTERN)
    cur_d = now_et.date()
    if is_us_trading_day(cur_d) and now_et.time() >= US_MARKET_CLOSE_CUTOFF:
        return cur_d.strftime("%Y-%m-%d")
    d = cur_d - timedelta(days=1)
    for _ in range(15):
        if is_us_trading_day(d):
            return d.strftime("%Y-%m-%d")
        d -= timedelta(days=1)
    return cur_d.strftime("%Y-%m-%d")


def is_bar_complete_us(bar_date_str: str, now_utc: Optional[datetime] = None) -> bool:
    """Returns True if bar_date_str is <= latest completed US trading day."""
    if not bar_date_str:
        return False
    completed = get_latest_completed_us_trading_day(now_utc)
    return bar_date_str <= completed


def _validate_ohlcv_df(df) -> Tuple[bool, str]:
    if df is None or getattr(df, "empty", True):
        return False, "EMPTY_OHLCV"
    req_cols = ("Open", "High", "Low", "Close", "Volume")
    if any(col not in df.columns for col in req_cols):
        return False, "MISSING_OHLCV_COLUMN"
    idx = df.index
    if getattr(idx, "has_duplicates", False):
        return False, "DUPLICATE_DATES"
    if not getattr(idx, "is_monotonic_increasing", True):
        return False, "NON_MONOTONIC_DATES"
    return True, ""


def _validate_bar_row(row) -> Tuple[bool, str]:
    req_cols = ("Open", "High", "Low", "Close", "Volume")
    try:
        vals = [float(row[c]) for c in req_cols]
    except Exception:
        return False, "MISSING_OHLCV_COLUMN"
    o_px, h_px, l_px, c_px, v_px = vals
    if any(not math.isfinite(v) for v in vals):
        return False, "NAN_OR_INF_VALUE"
    if o_px <= 0 or h_px <= 0 or l_px <= 0 or c_px <= 0:
        return False, "NON_POSITIVE_PRICE"
    if v_px <= 0:
        return False, "NON_POSITIVE_VOLUME"
    if h_px < l_px or not (l_px <= o_px <= h_px and l_px <= c_px <= h_px):
        return False, "INVALID_OHLC_RELATION"
    return True, ""


def _is_valid_bar(o_px: float, h_px: float, l_px: float, c_px: float, v_px: float) -> bool:
    ok, _ = _validate_bar_row({"Open": o_px, "High": h_px, "Low": l_px, "Close": c_px, "Volume": v_px})
    return ok


def validate_index_freshness(index_df, expected_completed_day: str, symbol: str = "SPY") -> Tuple[bool, str, str]:
    """Validates an index (SPY/QQQ) OHLCV integrity and exactness against expected_completed_day."""
    df_ok, df_err = _validate_ohlcv_df(index_df)
    if not df_ok:
        return False, expected_completed_day, f"{symbol} 데이터 이상({df_err})"
    df_done = index_df[index_df.index.strftime("%Y-%m-%d") <= expected_completed_day]
    if df_done.empty:
        return False, expected_completed_day, f"{symbol} 완료 거래일 일봉 없음"
    last_row = df_done.iloc[-1]
    last_dt_str = df_done.index[-1].strftime("%Y-%m-%d")
    bar_ok, bar_err = _validate_bar_row(last_row)
    if not bar_ok:
        return False, last_dt_str, f"{symbol} 최신 일봉 오류({bar_err})"
    if last_dt_str != expected_completed_day:
        return False, last_dt_str, f"{symbol} 최신 일봉({last_dt_str})이 최근 완료 거래일({expected_completed_day})과 불일치"
    return True, last_dt_str, ""


def validate_spy_freshness(spy_df, now_utc: Optional[datetime] = None) -> Tuple[bool, str, str]:
    """Validates SPY OHLCV integrity and exactness against latest completed US trading day."""
    expected_dt = get_latest_completed_us_trading_day(now_utc)
    return validate_index_freshness(spy_df, expected_dt, "SPY")


def validate_index_sufficiency(index_df, min_bars: int = 200, symbol: str = "SPY") -> Tuple[bool, str]:
    """Validates that an index DataFrame has >= min_bars valid Close prices (e.g. 200-SMA)."""
    df_ok, df_err = _validate_ohlcv_df(index_df)
    if not df_ok:
        return False, f"{symbol} 데이터 이상({df_err})"
    if len(index_df) < min_bars:
        return False, f"{symbol} 데이터 부족({len(index_df)}/{min_bars}봉 미만)"
    tail_closes = index_df["Close"].tail(min_bars)
    for v in tail_closes:
        try:
            fv = float(v)
        except Exception:
            return False, f"{symbol} 종가 파싱 오류"
        if not math.isfinite(fv) or fv <= 0:
            return False, f"{symbol} 200일선 계산 구간 내 비정상 종가 존재"
    return True, "" 


def _summarize_closed(signals: List[Dict]) -> Dict:
    closed = [
        s for s in signals
        if s.get("status") in ("CLOSED_WIN", "CLOSED_LOSS")
        and isinstance(s.get("final_r"), (int, float))
    ]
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


def _atomic_write_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _load_tracker_safe(tracker_path: str) -> Dict:
    if not os.path.exists(tracker_path):
        return {"signals": []}
    try:
        with open(tracker_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("signals"), list):
            raise ValueError("Invalid signal_tracker schema")
        return data
    except Exception as exc:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak_path = f"{tracker_path}.corrupt.{ts}.bak"
        try:
            shutil.copyfile(tracker_path, bak_path)
        except Exception:
            pass
        raise RuntimeError(f"signal_tracker JSON 손상 — 원본 백업({bak_path}) 후 중단: {exc}") from exc


def _resolve_entry_regime(
    sig: Dict,
    bar_dt: str,
    prev_bar_dt: Optional[str],
    regime: Optional[Dict],
    trade_date: str,
) -> Tuple[Optional[str], str]:
    """Resolves the market regime actually available at `bar_dt` Open without lookahead or stale fallback."""
    if sig.get("regime") == "RISK_OFF":
        return "RISK_OFF", f"신호일({sig.get('signal_date')}) 시장 상태 RISK_OFF"

    expected_prev_td = prev_us_trading_day(bar_dt)
    sig_dt = sig.get("signal_date", "")
    reg_dict = regime or {}
    reg_hist = reg_dict.get("regime_history")

    if isinstance(reg_hist, dict) and reg_hist:
        if expected_prev_td in reg_hist:
            eff = reg_hist[expected_prev_td]
            return eff, f"진입 직전 거래일({expected_prev_td} 종가 확정) 시장 상태: {eff}"
        if (
            prev_bar_dt is not None
            and prev_bar_dt == sig_dt
            and not _has_trading_day_strictly_between(sig_dt, bar_dt)
            and sig_dt in reg_hist
        ):
            eff = reg_hist[sig_dt]
            return eff, f"직전 영업일({sig_dt} 종가 확정) 시장 상태: {eff}"
        return None, f"진입 직전 완료 거래일({expected_prev_td}) 시장 상태 이력 누락으로 안전 보류/차단"

    if bar_dt == trade_date and reg_dict.get("prior_regime"):
        pr_dt = reg_dict.get("prior_regime_date")
        if pr_dt is None or str(pr_dt) == expected_prev_td or (
            str(pr_dt) < bar_dt and not _has_trading_day_strictly_between(str(pr_dt), bar_dt)
        ):
            eff = reg_dict["prior_regime"]
            return eff, f"진입 직전일 확정 시장 상태: {eff}"
        return None, f"prior_regime 기준일({pr_dt})이 직전 완료 거래일({expected_prev_td})과 불일치"

    if (
        prev_bar_dt is not None
        and prev_bar_dt == sig_dt
        and (prev_bar_dt == expected_prev_td or not _has_trading_day_strictly_between(sig_dt, bar_dt))
        and sig.get("regime")
    ):
        eff = sig["regime"]
        return eff, f"신호일({sig_dt} 종가 확정) 시장 상태: {eff}"

    return None, f"{bar_dt} 진입 시점의 직전 완료 거래일({expected_prev_td}) 시장 상태 이력 미확보로 안전 차단"


def _apply_intraday_targets(sig: Dict, bar_dt: str, h_px: float, entry_px: float, r_unit: float, events: List[Dict]) -> None:
    """Applies +1R breakeven and +2R/+3R partial profit executions without duplicate triggers."""
    rem_w = float(sig.get("rem_weight", 1.0))
    real_r = float(sig.get("realized_r_sum", 0.0))

    if not sig.get("hit_1r") and h_px >= (entry_px + r_unit):
        sig["hit_1r"] = True
        if entry_px > float(sig.get("stop_price", 0.0)):
            sig["stop_price"] = round(entry_px, 2)
        events.append({
            "date": bar_dt,
            "action": "MOVE_STOP_1R",
            "price": round(entry_px + r_unit, 2),
            "note": f"+1R 도달 → 본전 보호선(${entry_px:.2f}) 상향 (갭하락 시 슬리피지 가능)",
        })

    if not sig.get("hit_2r") and h_px >= (entry_px + r_unit * 2):
        sig["hit_2r"] = True
        p2r = round(entry_px + r_unit * 2, 2)
        sell_w = round(rem_w / 3.0, 4)
        if sell_w > 0:
            real_r = round(real_r + 2.0 * sell_w, 4)
            rem_w = round(rem_w - sell_w, 4)
            sig["realized_r_sum"] = real_r
            sig["rem_weight"] = rem_w
        new_stop = round(entry_px + r_unit, 2)
        if new_stop > float(sig.get("stop_price", 0.0)):
            sig["stop_price"] = new_stop
        events.append({
            "date": bar_dt,
            "action": "PARTIAL_2R",
            "price": p2r,
            "sell_weight": sell_w,
            "note": f"+2R 도달 → 1/3 분할익절 + 보호선 +1R(${new_stop:.2f}) 상향",
        })

    if not sig.get("hit_3r") and h_px >= (entry_px + r_unit * 3):
        sig["hit_3r"] = True
        p3r = round(entry_px + r_unit * 3, 2)
        sell_w = round(rem_w / 2.0, 4) if rem_w > 0.3 else 0.0
        if sell_w > 0:
            real_r = round(real_r + 3.0 * sell_w, 4)
            rem_w = round(rem_w - sell_w, 4)
            sig["realized_r_sum"] = real_r
            sig["rem_weight"] = rem_w
        new_stop = round(entry_px + r_unit * 2, 2)
        if new_stop > float(sig.get("stop_price", 0.0)):
            sig["stop_price"] = new_stop
        events.append({
            "date": bar_dt,
            "action": "PARTIAL_3R",
            "price": p3r,
            "sell_weight": sell_w,
            "note": f"+3R 도달 → 추가 분할익절 + 보호선 +2R(${new_stop:.2f}) 상향",
        })


def sessions_to_backfill(tracker: Dict, session_days: List[str], trade_date: str) -> List[str]:
    """Recent sessions before trade_date whose breakouts were never looked at, oldest first.

    A tracker without the list predates it: nothing is known to be missing, so nothing is invented.
    """
    done = tracker.get("evaluated_sessions")
    if not done:
        return []
    recent = [d for d in session_days if d < trade_date][-BACKFILL_SESSIONS:]
    return [d for d in recent if d not in done and d > min(done)]


def update_signal_tracker(
    tracker_path: str,
    analyzed_stocks: List[Dict],
    ohlcv_map: Dict,
    regime: Dict,
    trade_date: str,
    allow_new_signals: bool = True,
    now_utc: Optional[datetime] = None,
    missed_sessions: Optional[List[Dict]] = None,
) -> Dict:
    """missed_sessions: [{"date", "regime", "stocks"}] for days no run evaluated, oldest first (see signal_backfill)."""
    tracker = _load_tracker_safe(tracker_path)
    prev_last_success = tracker.get("last_success_date") or tracker.get("updated_at")
    signals: List[Dict] = tracker.get("signals", [])
    reg_name = (regime or {}).get("regime", "CAUTION")
    reg_status = (regime or {}).get("status")
    run_date = trade_date
    td_date_obj = datetime.strptime(trade_date, "%Y-%m-%d").date()
    effective_td = trade_date if is_us_trading_day(td_date_obj) else prev_us_trading_day(trade_date)
    data_quality_warnings: List[Dict] = []

    def _process_signal_list(sig_list: List[Dict], block_risk_off_entry: bool, stage_prefix: str) -> None:
        for sig in sig_list:
            status = sig.get("status")
            if status not in ("PENDING_ENTRY", "OPEN"):
                continue
            sym = sig.get("ticker")
            sig_dt = sig.get("signal_date", "")
            last_proc = sig.get("last_updated_date", sig_dt)
            df = ohlcv_map.get(sym)
            df_ok, df_err = _validate_ohlcv_df(df)
            if not df_ok:
                if last_proc and last_proc < effective_td:
                    sig["tracking_delayed"] = True
                    sig["tracking_delay_reason"] = f"{sym} 일봉 데이터 누락/이상({df_err})으로 {last_proc} 이후 추적 보류"
                    data_quality_warnings.append({"ticker": sym, "date": effective_td, "stage": f"{stage_prefix}_OPEN", "reason": f"MISSING_OHLCV({df_err})"})
                elif df is not None:
                    data_quality_warnings.append({"ticker": sym, "date": trade_date, "stage": f"{stage_prefix}_OPEN", "reason": df_err})
                continue

            df_upto = df[df.index.strftime("%Y-%m-%d") <= trade_date]
            if now_utc is not None:
                completed_dt = get_latest_completed_us_trading_day(now_utc)
                df_upto = df_upto[df_upto.index.strftime("%Y-%m-%d") <= completed_dt]
            if df_upto.empty:
                if last_proc and last_proc < effective_td:
                    sig["tracking_delayed"] = True
                    sig["tracking_delay_reason"] = f"{sym} 기준일({effective_td})까지 유효 일봉 없음 — 추적 보류"
                    data_quality_warnings.append({"ticker": sym, "date": effective_td, "stage": f"{stage_prefix}_OPEN", "reason": "NO_BAR_UPTO_TRADE_DATE"})
                continue

            all_dates = [d.strftime("%Y-%m-%d") for d in df_upto.index]
            new_bars = df_upto[df_upto.index.strftime("%Y-%m-%d") > last_proc]
            if new_bars.empty:
                if last_proc and last_proc < effective_td:
                    expected_next_td = next_us_trading_day(last_proc)
                    if expected_next_td <= effective_td:
                        sig["tracking_delayed"] = True
                        sig["tracking_delay_reason"] = f"{expected_next_td}~{effective_td} 일봉 누락으로 추적 보류"
                        data_quality_warnings.append({
                            "ticker": sym,
                            "date": effective_td,
                            "stage": f"{stage_prefix}_OPEN",
                            "reason": f"MISSING_LATEST_BAR(last_updated={last_proc}, expected={effective_td})",
                        })
                continue

            events = sig.setdefault("events", [])

            for bar_idx, row in new_bars.iterrows():
                bar_dt = bar_idx.strftime("%Y-%m-%d")
                if now_utc is not None and not is_bar_complete_us(bar_dt, now_utc):
                    data_quality_warnings.append({"ticker": sym, "date": bar_dt, "stage": f"{stage_prefix}_OPEN", "reason": "INCOMPLETE_BAR"})
                    break

                cur_last_proc = sig.get("last_updated_date", sig_dt)
                if cur_last_proc:
                    expected_next_td = next_us_trading_day(cur_last_proc)
                    if bar_dt > expected_next_td:
                        reason = f"MISSING_TRADING_DAY(expected={expected_next_td}, got={bar_dt})"
                        data_quality_warnings.append({"ticker": sym, "date": expected_next_td, "stage": f"{stage_prefix}_CONTINUITY", "reason": reason})
                        sig.setdefault("data_warnings", []).append({"date": expected_next_td, "reason": reason})
                        sig["tracking_delayed"] = True
                        sig["tracking_delay_reason"] = f"{expected_next_td} 거래일 일봉 누락으로 추적 보류 (데이터 복구 시 순차 재처리)"
                        break

                bar_ok, bar_err = _validate_bar_row(row)
                if not bar_ok:
                    data_quality_warnings.append({"ticker": sym, "date": bar_dt, "stage": f"{stage_prefix}_OPEN", "reason": bar_err})
                    sig.setdefault("data_warnings", []).append({"date": bar_dt, "reason": bar_err})
                    sig["tracking_delayed"] = True
                    sig["tracking_delay_reason"] = f"{bar_dt} 일봉 오류({bar_err})로 추적 보류"
                    break

                sig.pop("tracking_delayed", None)
                sig.pop("tracking_delay_reason", None)

                o_px = float(row["Open"])
                h_px = float(row["High"])
                l_px = float(row["Low"])
                c_px = float(row["Close"])

                pos_i = all_dates.index(bar_dt)
                prev_bar_dt = all_dates[pos_i - 1] if pos_i > 0 else None

                if sig.get("status") == "PENDING_ENTRY":
                    piv = float(sig.get("pivot") or 0)
                    if piv <= 0:
                        sig["status"] = "SKIPPED_INVALID_PIVOT"
                        sig["last_updated_date"] = bar_dt
                        break

                    eff_reg, reg_note = _resolve_entry_regime(sig, bar_dt, prev_bar_dt, regime, trade_date)
                    if block_risk_off_entry and eff_reg == "RISK_OFF":
                        sig["status"] = "SKIPPED_RISK_OFF"
                        sig["note"] = f"시장 상태 RISK_OFF(사용자 정의 보수적 전면 매수 차단)로 자동 패스 ({reg_note})"
                        events.append({"date": bar_dt, "action": "SKIP", "price": round(o_px, 2), "note": sig["note"]})
                        sig["last_updated_date"] = bar_dt
                        break
                    if eff_reg is None:
                        sig["status"] = "SKIPPED_REGIME_UNAVAILABLE"
                        sig["note"] = f"시장 상태 이력 미확보로 안전 차단 ({reg_note})"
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
                    sig["entry_regime"] = eff_reg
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
                    events.append({
                        "date": bar_dt,
                        "action": "BUY",
                        "price": entry_px,
                        "note": f"익일 시가 진입 ({eff_reg}, 손절선 ${stop_px:.2f}, 1R=${r_unit:.2f})",
                    })

                    if l_px <= stop_px:
                        sig["exit_date"] = bar_dt
                        sig["exit_price"] = stop_px
                        sig["final_r"] = -1.0
                        sig["status"] = "CLOSED_LOSS"
                        sig["note"] = "진입 당일 -7% 손절 (일봉 보수적 가정: 저가 손절 우선)"
                        events.append({"date": bar_dt, "action": "STOP_LOSS", "price": stop_px, "note": "진입 당일 -7% 손절 (-1.00R)"})
                        sig["last_updated_date"] = bar_dt
                        break

                    _apply_intraday_targets(sig, bar_dt, h_px, entry_px, r_unit, events)
                    rem_w = float(sig.get("rem_weight", 1.0))
                    real_r = float(sig.get("realized_r_sum", 0.0))
                    sig["current_r"] = round(real_r + (((c_px - entry_px) / r_unit) * rem_w), 2)
                    sig["last_updated_date"] = bar_dt
                    continue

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
                    sig["note"] = f"손절/보호선 도달 청산 (${exit_px:.2f}, 일봉 보수적 저가 우선)"
                    events.append({"date": bar_dt, "action": "EXIT_STOP", "price": exit_px, "note": f"{sig['note']} → 최종 {final_r:+.2f}R"})
                    sig["last_updated_date"] = bar_dt
                    break

                peak_px = max(float(sig.get("peak_price") or entry_px), h_px)
                sig["peak_price"] = round(peak_px, 2)
                sig["current_price"] = round(c_px, 2)
                sig["max_r"] = round((peak_px - entry_px) / r_unit, 2)

                _apply_intraday_targets(sig, bar_dt, h_px, entry_px, r_unit, events)
                rem_w = float(sig.get("rem_weight", 1.0))
                real_r = float(sig.get("realized_r_sum", 0.0))
                sig["current_r"] = round(real_r + (((c_px - entry_px) / r_unit) * rem_w), 2)

                if sig.get("hit_2r"):
                    sub_df = df_upto.loc[:bar_idx]
                    if len(sub_df) >= 20:
                        sma20 = float(sub_df["Close"].tail(20).mean())
                        if c_px < sma20:
                            exit_px = round(c_px, 2)
                            leg_r = ((exit_px - entry_px) / r_unit) * rem_w
                            final_r = round(real_r + leg_r, 2)
                            sig["exit_date"] = bar_dt
                            sig["exit_price"] = exit_px
                            sig["final_r"] = final_r
                            sig["status"] = "CLOSED_WIN" if final_r > 0 else "CLOSED_LOSS"
                            sig["note"] = f"+2R 달성 후 20일선(${sma20:.2f}) 이탈 최종 익절"
                            events.append({"date": bar_dt, "action": "EXIT_20SMA", "price": exit_px, "note": f"{sig['note']} → 최종 {final_r:+.2f}R"})
                            sig["last_updated_date"] = bar_dt
                            break

                sig["last_updated_date"] = bar_dt

            if sig.get("status") in ("PENDING_ENTRY", "OPEN") and not sig.get("tracking_delayed"):
                final_last = sig.get("last_updated_date", sig_dt)
                if final_last and final_last < effective_td:
                    expected_next_td = next_us_trading_day(final_last)
                    if expected_next_td <= effective_td:
                        sig["tracking_delayed"] = True
                        sig["tracking_delay_reason"] = f"{expected_next_td}~{effective_td} 일봉 누락으로 추적 보류"
                        data_quality_warnings.append({
                            "ticker": sym,
                            "date": effective_td,
                            "stage": f"{stage_prefix}_OPEN",
                            "reason": f"MISSING_LATEST_BAR(last_updated={final_last}, expected={effective_td})",
                        })

    def _held_on(target_list: List[Dict], day: str) -> Set[str]:
        """Tickers that are held now or were still held at the close of `day`."""
        return {s.get("ticker") for s in target_list if s.get("status") in ("PENDING_ENTRY", "OPEN")
                or (s.get("entry_date") and s.get("signal_date", "") <= day < s.get("exit_date", ""))}

    def _late_fields(st: Dict, day: str) -> Dict:
        return {} if day == run_date else {"late_capture": True, "captured_on": run_date, "tags": st.get("late_tags") or {}}

    def _collect_control_signals(target_list: List[Dict], analyzed_stocks: List[Dict], trade_date: str, reg_name: str) -> None:
        """Same trend, RS and volume breakout as a real signal, but WITHOUT the VCP verdict: shows whether VCP adds anything."""
        existing_ids = {s.get("signal_id") for s in target_list}
        active = _held_on(target_list, trade_date)
        for st in analyzed_stocks:
            sym, rs_val = st.get("ticker"), st.get("system_rs_rank") or 0
            sig_id = f"CTRL-{trade_date.replace('-', '')}-{sym}"
            if (not sym or sym in active or sig_id in existing_ids or st.get("universe_status") != "ACTIONABLE" or st.get("deal_status")
                    or st.get("tt_status") != "PASS" or rs_val < 70 or st.get("pattern_status") in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED")
                    or st.get("analysis_trade_date", trade_date) != trade_date):
                continue
            df = ohlcv_map.get(sym)
            if not _validate_ohlcv_df(df)[0]:
                continue
            df = df[df.index.strftime("%Y-%m-%d") <= trade_date]
            if df.empty or df.index[-1].strftime("%Y-%m-%d") != trade_date or not _validate_bar_row(df.iloc[-1])[0]:
                continue
            try:
                piv, vol_r, close = float(st.get("pivot") or 0), float(st.get("vol_ratio") or 0), float(df["Close"].iloc[-1])
            except (TypeError, ValueError):
                continue
            # RISK_OFF shadow signals have no 5% chase limit on the breakout day, so the control group has none there either
            if not piv > 0 or not close > piv or not vol_r >= 1.40 or (reg_name != "RISK_OFF" and close > piv * 1.05):
                continue
            target_list.insert(0, {
                "signal_id": sig_id, "track_mode": "CONTROL", "signal_date": trade_date, "ticker": sym,
                "name": st.get("name", sym), "sector": st.get("sector", ""), "engine_version": ENGINE_VERSION,
                "universe_status": "ACTIONABLE", "tt_status": "PASS", "entry_status": st.get("entry_status"),
                "selection_reason": f"비교군(VCP 판정 미통과) + TT PASS + RS {rs_val} (거래량 {vol_r}x)",
                "regime": reg_name, "rs": rs_val, "pattern_status": st.get("pattern_status"), "pivot": st.get("pivot"), "vol_ratio": vol_r,
                "status": "PENDING_ENTRY", "last_updated_date": trade_date,
                "events": [{"date": trade_date, "action": "SIGNAL", "price": st.get("pivot"), "note": f"VCP 없이 피벗(${st.get('pivot')}) 돌파 (거래량 {vol_r}x, {reg_name})"}],
                "note": "VCP 효과를 재기 위한 비교군 (매수 후보 아님 · 익일 시가 가상 진입 대기)",
                **_late_fields(st, trade_date),
            })

    def _collect_qualifying_signals(target_list: List[Dict], id_prefix: str, track_mode: str, note_text: str,
                                    analyzed_stocks: List[Dict], trade_date: str, reg_name: str) -> None:
        existing_ids = {s.get("signal_id") for s in target_list}
        active_tickers = _held_on(target_list, trade_date)
        for st in analyzed_stocks:
            sym = st.get("ticker")
            if not sym or sym in active_tickers:
                continue
            sig_id = f"{id_prefix}-{trade_date.replace('-', '')}-{sym}"
            if sig_id in existing_ids:
                continue

            if not (
                st.get("universe_status") == "ACTIONABLE"
                and st.get("tt_status") == "PASS"
                and (st.get("system_rs_rank") or 0) >= 70
                and st.get("pattern_status") in ("VCP_VALIDATED", "VCP_REVIEW_REQUIRED")
                and (
                    st.get("entry_status") in ("EOD CONFIRMED", "ACTIONABLE")
                    or (track_mode == "SHADOW_RISK_OFF" and st.get("entry_status") == "BLOCKED BY MARKET")
                )
            ):
                continue

            analysis_td = st.get("analysis_trade_date")
            if analysis_td is not None and analysis_td != trade_date:
                data_quality_warnings.append({
                    "ticker": sym,
                    "date": trade_date,
                    "stage": "NEW_SIGNAL",
                    "reason": f"ANALYSIS_DATE_MISMATCH(analysis={analysis_td}, tracker={trade_date})",
                })
                continue

            _df_st = ohlcv_map.get(sym)
            _df_ok, _df_err = _validate_ohlcv_df(_df_st)
            if not _df_ok:
                data_quality_warnings.append({"ticker": sym, "date": trade_date, "stage": "NEW_SIGNAL", "reason": _df_err})
                continue

            _df_st_upto = _df_st[_df_st.index.strftime("%Y-%m-%d") <= trade_date]
            if _df_st_upto.empty:
                data_quality_warnings.append({"ticker": sym, "date": trade_date, "stage": "NEW_SIGNAL", "reason": "NO_BAR_UPTO_TRADE_DATE"})
                continue

            _last_dt_str = _df_st_upto.index[-1].strftime("%Y-%m-%d")
            if _last_dt_str != trade_date:
                data_quality_warnings.append({
                    "ticker": sym,
                    "date": trade_date,
                    "stage": "NEW_SIGNAL",
                    "reason": f"STALE_STOCK_DATA(last={_last_dt_str}, expected={trade_date})",
                })
                continue

            _last_bar = _df_st_upto.iloc[-1]
            _bar_ok, _bar_err = _validate_bar_row(_last_bar)
            if not _bar_ok:
                data_quality_warnings.append({"ticker": sym, "date": trade_date, "stage": "NEW_SIGNAL", "reason": _bar_err})
                continue

            piv_v = st.get("pivot")
            try:
                piv_f = float(piv_v)
            except Exception:
                piv_f = 0.0
            c_last = float(_last_bar["Close"])
            h_last = float(_last_bar["High"])
            if piv_f <= 0 or c_last <= piv_f or h_last <= piv_f:
                data_quality_warnings.append({
                    "ticker": sym,
                    "date": trade_date,
                    "stage": "NEW_SIGNAL",
                    "reason": f"PIVOT_NOT_BROKEN_ON_TRADE_DATE(close={c_last}, high={h_last}, pivot={piv_f})",
                })
                continue

            vol_r = st.get("vol_ratio")
            if vol_r is None or not math.isfinite(float(vol_r)) or float(vol_r) <= 0:
                data_quality_warnings.append({"ticker": sym, "date": trade_date, "stage": "NEW_SIGNAL", "reason": "INVALID_VOL_RATIO"})
                continue
            if track_mode == "SHADOW_RISK_OFF" and st.get("entry_status") == "BLOCKED BY MARKET" and float(vol_r) < 1.40:
                continue

            pat_st = st.get("pattern_status")
            rs_val = st.get("system_rs_rank")
            sel_reason = f"{pat_st} + TT PASS + RS {rs_val} + {st.get('entry_status')} (거래량 {vol_r}x)"
            target_list.insert(0, {
                "signal_id": sig_id,
                "track_mode": track_mode,
                "signal_date": trade_date,
                "ticker": sym,
                "name": st.get("name", sym),
                "sector": st.get("sector", ""),
                "engine_version": ENGINE_VERSION,
                "universe_status": st.get("universe_status"),
                "tt_status": st.get("tt_status"),
                "entry_status": st.get("entry_status"),
                "selection_reason": sel_reason,
                "regime": reg_name,
                "rs": rs_val,
                "pattern_status": pat_st,
                "pivot": piv_v,
                "vol_ratio": vol_r,
                "status": "PENDING_ENTRY",
                "last_updated_date": trade_date,
                "events": [{"date": trade_date, "action": "SIGNAL", "price": piv_v, "note": f"VCP + 피벗(${piv_v}) 돌파 확인 (거래량 {vol_r}x, {reg_name})"}],
                "note": note_text,
                **_late_fields(st, trade_date),
            })
            existing_ids.add(sig_id)
            active_tickers.add(sym)

    shadow_signals: List[Dict] = tracker.get("shadow_signals", [])
    control_signals: List[Dict] = tracker.get("control_signals", [])
    live_args = {"id_prefix": "SIG", "track_mode": "LIVE_FORWARD", "note_text": "VCP + 피벗 돌파 확인 자동 포착 (익일 시가 진입 대기)"}
    # Shadow Tracking: record RISK_OFF qualifying leaders separately without touching live Forward account
    shadow_args = {"id_prefix": "SHADOW", "track_mode": "SHADOW_RISK_OFF",
                   "note_text": "하락장(RISK_OFF) 강세주 Shadow 관찰 포착 (실계좌 미투입 · 익일 시가 가상 진입 대기)"}

    # Missed sessions first, so the bars after them are processed in this same run like any other open signal.
    evaluated = set(tracker.get("evaluated_sessions") or [])
    for missed in missed_sessions or []:
        day, day_regime, day_stocks = missed["date"], missed["regime"], missed["stocks"]
        if day_regime == "RISK_OFF":
            _collect_qualifying_signals(shadow_signals, **shadow_args, analyzed_stocks=day_stocks, trade_date=day, reg_name=day_regime)
        else:
            _collect_qualifying_signals(signals, **live_args, analyzed_stocks=day_stocks, trade_date=day, reg_name=day_regime)
        _collect_control_signals(control_signals, day_stocks, day, day_regime)
        evaluated.add(day)
    if missed_sessions:
        for sig_list in (signals, shadow_signals, control_signals):
            sig_list.sort(key=lambda s: s.get("signal_date", ""), reverse=True)

    _process_signal_list(signals, block_risk_off_entry=True, stage_prefix="TRACK")
    _process_signal_list(shadow_signals, block_risk_off_entry=False, stage_prefix="SHADOW")
    _process_signal_list(control_signals, block_risk_off_entry=False, stage_prefix="CONTROL")

    trade_date_complete = True if now_utc is None else is_bar_complete_us(trade_date, now_utc)
    regime_unconfirmed = (reg_status is not None and reg_status != "OK")
    new_signals_blocked = (not allow_new_signals) or (reg_name == "RISK_OFF") or (not trade_date_complete) or regime_unconfirmed
    block_reason = ""
    if reg_name == "RISK_OFF":
        block_reason = "시장 상태 RISK_OFF (정책 A 전면 차단 — Shadow 관찰 추적만 기록)"
    elif regime_unconfirmed:
        block_reason = f"시장 상태 미확정({reg_status}) — 200일선 데이터 충분성 미달로 신규 포착 중단"
    elif not allow_new_signals:
        block_reason = "시장 기준 데이터(SPY/QQQ) 부재 또는 최신성·충분성 미달"
    elif not trade_date_complete:
        block_reason = f"기준 거래일({trade_date}) 미국 정규장 미완성 일봉"

    # Policy A: Block ALL live Forward entries during RISK_OFF or unreliable data
    if not new_signals_blocked:
        _collect_qualifying_signals(signals, **live_args, analyzed_stocks=analyzed_stocks, trade_date=trade_date, reg_name=reg_name)
    elif allow_new_signals and trade_date_complete and not regime_unconfirmed and reg_name == "RISK_OFF":
        _collect_qualifying_signals(shadow_signals, **shadow_args, analyzed_stocks=analyzed_stocks, trade_date=trade_date, reg_name=reg_name)

    if allow_new_signals and trade_date_complete and not regime_unconfirmed:
        _collect_control_signals(control_signals, analyzed_stocks, trade_date, reg_name)
        evaluated.add(trade_date)

    summary = _summarize_closed(signals)
    shadow_summary = _summarize_closed(shadow_signals)
    shadow_summary["total"] = len(shadow_signals)
    shadow_summary["open_count"] = sum(1 for s in shadow_signals if s.get("status") in ("PENDING_ENTRY", "OPEN"))
    shadow_summary["skipped_count"] = sum(1 for s in shadow_signals if str(s.get("status", "")).startswith("SKIPPED"))

    all_combined = signals + shadow_signals
    all_strategy_summary = _summarize_closed(all_combined)
    all_strategy_summary["total"] = len(all_combined)
    all_strategy_summary["open_count"] = sum(1 for s in all_combined if s.get("status") in ("PENDING_ENTRY", "OPEN"))
    all_strategy_summary["skipped_count"] = sum(1 for s in all_combined if str(s.get("status", "")).startswith("SKIPPED"))

    by_regime = {}
    for rk in ("RISK_ON", "CAUTION", "DEFENSIVE", "RISK_OFF"):
        sub = [s for s in signals if s.get("regime") == rk]
        if sub:
            st_sum = _summarize_closed(sub)
            st_sum["total"] = len(sub)
            by_regime[rk] = st_sum

    delayed_cnt = sum(1 for s in signals if s.get("tracking_delayed"))
    payload = {
        "updated_at": trade_date,
        "last_run_date": trade_date,
        "last_success_date": prev_last_success if (delayed_cnt > 0 and prev_last_success) else (None if delayed_cnt > 0 else trade_date),
        "update_status": "STALE_WARNING" if delayed_cnt > 0 else "OK",
        "stale_warning": f"보유 종목 {delayed_cnt}건 일봉 누락으로 추적 지연 중" if delayed_cnt > 0 else False,
        "new_signals_blocked": new_signals_blocked,
        "new_signals_block_reason": block_reason,
        "tracking_delayed_count": delayed_cnt,
        "engine_version": ENGINE_VERSION,
        "risk_off_policy": "POLICY_A_BLOCK_ALL_NEW_ENTRIES",
        "total_signals": len(signals),
        "open_count": sum(1 for s in signals if s.get("status") in ("PENDING_ENTRY", "OPEN")),
        "skipped_count": sum(1 for s in signals if str(s.get("status", "")).startswith("SKIPPED")),
        "shadow_count": len(shadow_signals),
        "shadow_open_count": shadow_summary["open_count"],
        "summary": summary,
        "shadow_summary": shadow_summary,
        "all_strategy_summary": all_strategy_summary,
        "by_regime": by_regime,
        "data_quality_warnings": data_quality_warnings[:50],
        "signals": signals,
        "shadow_signals": shadow_signals,
        "control_signals": control_signals,
        "evaluated_sessions": sorted(evaluated)[-30:],
    }
    _atomic_write_json(tracker_path, payload)
    return payload
