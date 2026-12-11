"""Market Regime Engine: Market -> Leadership -> Stock."""

from typing import Dict, List, Optional, Tuple
import pandas as pd
from config import MarketRegimeConfig


POLICY_MAP = {
    "RISK_ON": "NORMAL",
    "CAUTION": "SELECTIVE",
    "DEFENSIVE": "RESTRICTED",
    "RISK_OFF": "PAUSE",
}


def compute_index_trend(df: Optional[pd.DataFrame]) -> Dict:
    if df is None or len(df) < 200:
        return {"status": "INSUFFICIENT_DATA", "above_50": None, "above_200": None, "close": None, "sma50": None, "sma200": None}
    close = float(df["Close"].iloc[-1])
    sma50 = float(df["Close"].rolling(50).mean().iloc[-1])
    sma200 = float(df["Close"].rolling(200).mean().iloc[-1])
    return {
        "status": "OK",
        "close": round(close, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        "above_50": close > sma50,
        "above_200": close > sma200,
    }


def evaluate_ftd_and_distribution_proxy(df: Optional[pd.DataFrame], label: str = "SPY") -> Dict:
    """
    Deterministic SYSTEM_FTD_PROXY & SYSTEM_DISTRIBUTION_PROXY (not official IBD data):
      - Distribution Day: Close down <= -0.20% on higher volume than prior day (last 25 sessions).
      - FTD Proxy: Within last 30 sessions, find swing low -> Day 4+ gain >= +1.25% on higher volume.
      - Quality Check: Count distribution days AFTER the FTD proxy or close below FTD low.
    """
    if df is None or len(df) < 35:
        return {"index": label, "dist_25d": None, "ftd_status": "UNAVAILABLE", "ftd_date": None, "ftd_quality_note": "데이터 부족"}

    recent = df.tail(35).copy()
    closes = recent["Close"].tolist()
    lows = recent["Low"].tolist()
    vols = recent["Volume"].tolist()
    dates = [d.strftime("%Y-%m-%d") for d in recent.index]

    # Distribution days in last 25 sessions
    dist_25d = 0
    start_25 = max(1, len(closes) - 25)
    for i in range(start_25, len(closes)):
        ret = (closes[i] / closes[i - 1]) - 1.0
        if ret <= -0.002 and vols[i] > vols[i - 1]:
            dist_25d += 1

    # Find lowest close/low in first 25 sessions of window as Rally Attempt Day 1
    swing_idx = int(pd.Series(lows[:25]).idxmin())
    rally_day = (len(closes) - 1) - swing_idx
    last_ret_pct = round(((closes[-1] / closes[-2]) - 1.0) * 100.0, 2) if len(closes) >= 2 and closes[-2] else None
    last_vol_ratio = round(vols[-1] / vols[-2], 2) if len(vols) >= 2 and vols[-2] else None
    ftd_idx = None
    for i in range(swing_idx + 3, len(closes)):
        ret = (closes[i] / closes[i - 1]) - 1.0
        if ret >= 0.0125 and vols[i] > vols[i - 1]:
            ftd_idx = i
            break

    if ftd_idx is None:
        return {
            "index": label,
            "dist_25d": dist_25d,
            "ftd_status": "NO_FTD_PROXY",
            "ftd_date": None,
            "rally_day": rally_day,
            "last_ret_pct": last_ret_pct,
            "last_vol_ratio": last_vol_ratio,
            "ftd_quality_note": f"최근 반등 시도 중 거래량 동반 +1.25%↑ FTD 유사 신호 미발생 (최근 25일 분산일 {dist_25d}일)",
        }

    ftd_low = lows[ftd_idx]
    ftd_date = dates[ftd_idx]
    dist_after = 0
    undercut = False
    for j in range(ftd_idx + 1, len(closes)):
        if closes[j] < ftd_low:
            undercut = True
        ret = (closes[j] / closes[j - 1]) - 1.0
        if ret <= -0.002 and vols[j] > vols[j - 1]:
            dist_after += 1

    if undercut:
        status = "FTD_UNDERCUT_FAILED"
        note = f"{ftd_date} FTD 유사 신호 발생 후 저점(${ftd_low:.2f}) 종가 이탈 → 신호 무효화(약세)"
    elif dist_after >= 2:
        status = "FTD_WEAKENING"
        note = f"{ftd_date} FTD 유사 신호 이후 분산일 {dist_after}회 출현 → 신호 품질 약화 (선별/주의)"
    else:
        status = "FTD_HOLDING"
        note = f"{ftd_date} FTD 유사 신호 유지 중 (저점 방어 · 이후 분산일 {dist_after}회, 25일 누적 {dist_25d}일)"

    return {
        "index": label,
        "dist_25d": dist_25d,
        "ftd_status": status,
        "ftd_date": ftd_date,
        "dist_after_ftd": dist_after,
        "rally_day": rally_day,
        "last_ret_pct": last_ret_pct,
        "last_vol_ratio": last_vol_ratio,
        "ftd_quality_note": note,
    }


def evaluate_market_regime(
    spy_df: Optional[pd.DataFrame],
    qqq_df: Optional[pd.DataFrame],
    iwm_df: Optional[pd.DataFrame],
    pct_above_50_sma: Optional[float],
    pct_above_200_sma: Optional[float],
    leader_tt_pass_pct: Optional[float],
    cfg: MarketRegimeConfig,
) -> Dict:
    spy = compute_index_trend(spy_df)
    qqq = compute_index_trend(qqq_df)
    iwm = compute_index_trend(iwm_df)

    if spy["status"] != "OK" or qqq["status"] != "OK":
        return {
            "regime": "CAUTION",
            "policy": POLICY_MAP["CAUTION"],
            "status": "INSUFFICIENT_DATA",
            "spy": spy,
            "qqq": qqq,
            "iwm": iwm,
            "pct_above_50_sma": pct_above_50_sma,
            "pct_above_200_sma": pct_above_200_sma,
            "leader_tt_pass_pct": leader_tt_pass_pct,
            "ftd_proxy": "UNAVAILABLE",
            "distribution_proxy": "UNAVAILABLE",
            "reason": "INDEX_DATA_INSUFFICIENT",
        }

    breadth_healthy = (
        pct_above_50_sma is not None
        and pct_above_200_sma is not None
        and pct_above_50_sma >= cfg.breadth_healthy_pct
        and pct_above_200_sma >= cfg.breadth_healthy_pct
    )
    leader_healthy = (
        True
        if not cfg.use_leader_health_hard_rule
        else (leader_tt_pass_pct is not None and leader_tt_pass_pct >= cfg.leader_health_healthy_pct)
    )

    if not spy["above_200"] and not qqq["above_200"]:
        regime = "RISK_OFF"
        reason = "SPY와 QQQ 모두 200일선 아래"
    elif (
        not spy["above_200"]
        or not qqq["above_200"]
        or (not spy["above_50"] and not qqq["above_50"])
        or (not breadth_healthy and not leader_healthy)
    ):
        regime = "DEFENSIVE"
        reason = "주요 지수 200일선 이탈 또는 50일선 동시 하회 / 시장 폭 약화"
    elif spy["above_50"] and spy["above_200"] and qqq["above_50"] and qqq["above_200"] and breadth_healthy and leader_healthy:
        regime = "RISK_ON"
        reason = "SPY/QQQ 완전 상승추세 및 시장 폭 건전"
    else:
        regime = "CAUTION"
        reason = "지수 및 시장 폭 혼조 상태 (선별적 접근 필요)"

    # SYSTEM_DISTRIBUTION_PROXY: last 5 days count of SPY down >0.2% on higher volume
    dist_days = 0
    if len(spy_df) >= 6:
        recent = spy_df.tail(6)
        for i in range(1, len(recent)):
            ret = (recent["Close"].iloc[i] / recent["Close"].iloc[i - 1]) - 1.0
            if ret <= -0.002 and recent["Volume"].iloc[i] > recent["Volume"].iloc[i - 1]:
                dist_days += 1

    spy_ftd = evaluate_ftd_and_distribution_proxy(spy_df, "SPY")
    qqq_ftd = evaluate_ftd_and_distribution_proxy(qqq_df, "QQQ")

    return {
        "regime": regime,
        "policy": POLICY_MAP[regime],
        "status": "OK",
        "spy": spy,
        "qqq": qqq,
        "iwm": iwm,
        "pct_above_50_sma": round(pct_above_50_sma, 1) if pct_above_50_sma is not None else None,
        "pct_above_200_sma": round(pct_above_200_sma, 1) if pct_above_200_sma is not None else None,
        "leader_tt_pass_pct": round(leader_tt_pass_pct, 1) if leader_tt_pass_pct is not None else None,
        "SYSTEM_DISTRIBUTION_PROXY": f"SPY 최근5일 {dist_days}일 · 25일 {spy_ftd['dist_25d']}일 / QQQ 25일 {qqq_ftd['dist_25d']}일",
        "SYSTEM_FTD_PROXY": qqq_ftd["ftd_status"],
        "spy_ftd_proxy": spy_ftd,
        "qqq_ftd_proxy": qqq_ftd,
        "reason": reason,
    }


def build_regime_history(
    spy_df: Optional[pd.DataFrame],
    qqq_df: Optional[pd.DataFrame],
    market_history_list: Optional[List[Dict]] = None,
    current_regime: Optional[str] = None,
    current_trade_date: Optional[str] = None,
    lookback_days: int = 90,
    expected_completed_day: Optional[str] = None,
    current_confirmed: bool = True,
) -> Dict[str, str]:
    """Builds a causal date->regime map (each date represents regime confirmed at that date's Close)."""
    history: Dict[str, str] = {}
    if isinstance(market_history_list, list):
        for row in market_history_list:
            if isinstance(row, dict) and row.get("date") and row.get("regime"):
                history[str(row["date"])] = str(row["regime"])

    if spy_df is not None and qqq_df is not None and len(spy_df) >= 200 and len(qqq_df) >= 200:
        spy_s200 = spy_df["Close"].rolling(200).mean()
        qqq_s200 = qqq_df["Close"].rolling(200).mean()
        spy_s50 = spy_df["Close"].rolling(50).mean()
        qqq_s50 = qqq_df["Close"].rolling(50).mean()
        qqq_map = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(qqq_df.index)}

        tail_idx = spy_df.index[-lookback_days:] if len(spy_df) > lookback_days else spy_df.index
        for idx in tail_idx:
            dt_str = idx.strftime("%Y-%m-%d")
            qi = qqq_map.get(dt_str)
            if qi is None or pd.isna(spy_s200.loc[idx]) or pd.isna(qqq_s200.iloc[qi]):
                continue
            s_c = float(spy_df.loc[idx, "Close"])
            q_c = float(qqq_df["Close"].iloc[qi])
            s_200 = float(spy_s200.loc[idx])
            q_200 = float(qqq_s200.iloc[qi])
            s_50 = float(spy_s50.loc[idx]) if not pd.isna(spy_s50.loc[idx]) else s_200
            q_50 = float(qqq_s50.iloc[qi]) if not pd.isna(qqq_s50.iloc[qi]) else q_200
            if s_c <= s_200 and q_c <= q_200:
                history[dt_str] = "RISK_OFF"
            elif dt_str not in history:
                if s_c <= s_200 or q_c <= q_200 or (s_c <= s_50 and q_c <= q_50):
                    history[dt_str] = "DEFENSIVE"
                else:
                    history[dt_str] = "CAUTION"

    if expected_completed_day:
        history = {k: v for k, v in history.items() if k <= str(expected_completed_day)}
    if current_confirmed and current_trade_date and current_regime:
        if not expected_completed_day or str(current_trade_date) <= str(expected_completed_day):
            history[str(current_trade_date)] = str(current_regime)
    return dict(sorted(history.items()))


def compute_prior_regime(regime_history: Dict[str, str], trade_date: str) -> Tuple[Optional[str], Optional[str]]:
    """Returns (prior_regime, prior_regime_date) for the latest confirmed date strictly before trade_date."""
    if not regime_history or not trade_date:
        return None, None
    prev_dates = [d for d in regime_history.keys() if d < trade_date]
    if not prev_dates:
        return None, None
    latest_prev = max(prev_dates)
    return regime_history[latest_prev], latest_prev
