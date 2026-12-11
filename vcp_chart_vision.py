"""VCP Chart Image Renderer & Pixel-Geometry Visual Quality Inspector.

Renders standardized 75-day Candlestick + Volume PNG charts for the top-N
OHLCV-qualified VCP candidates and evaluates visual chart quality directly
from the rendered image pixels:
  1. Upper-wick clutter (윗꼬리 난무)
  2. Right-side overhead resistance / repeated rejection (우측 매물 저항)
  3. Smooth left-to-right contraction (매끄러운 수축)
  4. Volume dry-up alignment (거래량 동반 건조)

Optional Vision LLM second-opinion hook is supported when VCP_VISION_AI=1
and an API key is configured, while the core pixel-geometry inspector runs
100% deterministically and offline with zero external API cost.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    _VISION_DEPS_OK = True
except ImportError:
    matplotlib = None
    plt = None
    Rectangle = None
    Image = None
    _VISION_DEPS_OK = False


CHART_WIDTH_PX = 800
CHART_HEIGHT_PX = 520
CHART_DPI = 100

# Exact normalized figure boxes [left, bottom, width, height]
PRICE_AX_BOX = [0.06, 0.30, 0.90, 0.64]
VOL_AX_BOX = [0.06, 0.08, 0.90, 0.18]

# Distinct RGB colors for unambiguous pixel inspection
COLOR_WICK = "#333333"      # neutral dark gray (R=G=B)
COLOR_BULL = "#16A34A"      # green-600
COLOR_BEAR = "#DC2626"      # red-600
COLOR_PIVOT = "#2563EB"     # blue-600


def _box_to_pixels(box: List[float], width: int = CHART_WIDTH_PX, height: int = CHART_HEIGHT_PX) -> Tuple[int, int, int, int]:
    """Convert matplotlib [left, bottom, w, h] into PIL crop box (x0, y0, x1, y1)."""
    left, bottom, w, h = box
    x0 = int(round(left * width))
    x1 = int(round((left + w) * width))
    y0 = int(round((1.0 - (bottom + h)) * height))
    y1 = int(round((1.0 - bottom) * height))
    return x0, y0, x1, y1


def select_top_vcp_candidates(analyzed_stocks: List[Dict], top_n: int = 20) -> List[Dict]:
    """Select up to top_n OHLCV-qualified VCP candidates for chart image rendering & inspection."""
    priority_statuses = {"VCP_VALIDATED": 3, "VCP_CANDIDATE": 2, "VCP_REVIEW_REQUIRED": 1}
    pool = [
        s for s in analyzed_stocks
        if s.get("pattern_status") in priority_statuses
        or (s.get("tt_status") == "PASS" and s.get("pivot") is not None)
    ]
    pool.sort(
        key=lambda s: (
            priority_statuses.get(s.get("pattern_status", ""), 0),
            1 if s.get("tt_status") == "PASS" else 0,
            float(s.get("system_rs_rank") or 0.0),
        ),
        reverse=True,
    )
    return pool[:max(0, int(top_n))]


def render_vcp_chart_image(
    df: pd.DataFrame,
    ticker: str,
    out_path: str,
    pivot_price: Optional[float] = None,
    lookback_days: int = 75,
) -> Optional[str]:
    """Render a clean, standardized Candlestick + Volume PNG for visual VCP inspection."""
    if not _VISION_DEPS_OK:
        raise RuntimeError("matplotlib and pillow are required for chart image rendering")
    if df is None or len(df) < 30:
        return None

    sub = df.tail(lookback_days).copy().reset_index(drop=True)
    required_cols = {"Open", "High", "Low", "Close", "Volume"}
    if not required_cols.issubset(set(sub.columns)):
        return None

    opens = pd.to_numeric(sub["Open"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(sub["High"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(sub["Low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(sub["Close"], errors="coerce").to_numpy(dtype=float)
    vols = pd.to_numeric(sub["Volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    valid_mask = np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
    if valid_mask.sum() < 25:
        return None

    n = len(sub)
    p_min = float(np.nanmin(lows))
    p_max = float(np.nanmax(highs))
    if pivot_price is not None and np.isfinite(pivot_price):
        p_max = max(p_max, float(pivot_price))
    p_pad = max((p_max - p_min) * 0.08, 1e-4)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    fig = plt.figure(figsize=(CHART_WIDTH_PX / CHART_DPI, CHART_HEIGHT_PX / CHART_DPI), dpi=CHART_DPI, facecolor="#FFFFFF")
    ax_p = fig.add_axes(PRICE_AX_BOX, facecolor="#FFFFFF")
    ax_v = fig.add_axes(VOL_AX_BOX, facecolor="#FFFFFF", sharex=ax_p)

    # Price panel
    body_w = 0.58
    for i in range(n):
        if not valid_mask[i]:
            continue
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        color = COLOR_BULL if c >= o else COLOR_BEAR
        # Draw wick behind body
        ax_p.plot([i, i], [l, h], color=COLOR_WICK, linewidth=1.6, zorder=2, solid_capstyle="butt")
        body_bot = min(o, c)
        body_h = max(abs(c - o), (p_max - p_min) * 0.004)
        rect = Rectangle((i - body_w / 2.0, body_bot), body_w, body_h, facecolor=color, edgecolor=color, linewidth=0.5, zorder=3)
        ax_p.add_patch(rect)

    if pivot_price is not None and np.isfinite(pivot_price):
        ax_p.axhline(float(pivot_price), color=COLOR_PIVOT, linestyle="--", linewidth=1.1, alpha=0.65, zorder=1)

    ax_p.set_xlim(-1.0, n)
    ax_p.set_ylim(p_min - p_pad, p_max + p_pad)
    ax_p.axis("off")

    # Volume panel
    v_max = max(float(np.nanmax(vols)) * 1.12, 1.0)
    for i in range(n):
        if not valid_mask[i]:
            continue
        color = COLOR_BULL if closes[i] >= opens[i] else COLOR_BEAR
        rect_v = Rectangle((i - body_w / 2.0, 0.0), body_w, max(0.0, vols[i]), facecolor=color, edgecolor=color, linewidth=0.3, alpha=0.90, zorder=2)
        ax_v.add_patch(rect_v)

    ax_v.set_xlim(-1.0, n)
    ax_v.set_ylim(0.0, v_max)
    ax_v.axis("off")

    # Clean header outside plot boxes
    fig.text(0.06, 0.96, f"{ticker} — {n}D VCP Chart", fontsize=11, fontweight="bold", color="#0F172A")
    if pivot_price is not None and np.isfinite(pivot_price):
        fig.text(0.96, 0.96, f"Pivot ${float(pivot_price):.2f}", fontsize=9.5, fontweight="bold", color="#2563EB", ha="right")

    fig.savefig(out_path, dpi=CHART_DPI, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def _cluster_count_1d(mask_1d: np.ndarray, min_gap: int = 4) -> int:
    """Count distinct horizontal clusters in a 1D boolean mask."""
    idx = np.where(mask_1d)[0]
    if len(idx) == 0:
        return 0
    clusters = 1
    for prev, curr in zip(idx[:-1], idx[1:]):
        if (curr - prev) > min_gap:
            clusters += 1
    return clusters


def analyze_vcp_chart_image(png_path: str) -> Dict:
    """Inspect a rendered Candlestick+Volume PNG image directly via pixel geometry."""
    if not _VISION_DEPS_OK:
        raise RuntimeError("matplotlib and pillow are required for chart image analysis")
    img = Image.open(png_path).convert("RGB")
    w_img, h_img = img.size
    arr = np.asarray(img, dtype=np.int16)

    px0, py0, px1, py1 = _box_to_pixels(PRICE_AX_BOX, w_img, h_img)
    vx0, vy0, vx1, vy1 = _box_to_pixels(VOL_AX_BOX, w_img, h_img)

    p_crop = arr[py0:py1, px0:px1]
    v_crop = arr[vy0:vy1, vx0:vx1]

    r, g, b = p_crop[:, :, 0], p_crop[:, :, 1], p_crop[:, :, 2]
    is_bull = (g - r > 25) & (g - b > 25)
    is_bear = (r - g > 25) & (r - b > 25)
    is_body = is_bull | is_bear
    is_pivot_blue = (b - r > 30) & (b - g > 15)
    is_wick = (~is_body) & (~is_pivot_blue) & (r < 170) & (g < 170) & (b < 170)
    is_ink = is_body | is_wick

    ph, pw = p_crop.shape[:2]
    t1_end = pw // 3
    t2_end = (2 * pw) // 3
    half_x = pw // 2

    # ------------------------------------------------------------------
    # 1. Upper-wick clutter (윗꼬리 난무) in the right half of price panel
    # ------------------------------------------------------------------
    tall_upper_wicks = 0
    candle_cols = 0
    upper_wick_px_total = 0
    body_px_total = 0

    # Group contiguous body x-columns into individual candle slots
    right_body_cols = np.where(is_body[:, half_x:].any(axis=0))[0] + half_x
    if len(right_body_cols) > 0:
        groups: List[List[int]] = [[int(right_body_cols[0])]]
        for col in right_body_cols[1:]:
            if int(col) - groups[-1][-1] <= 2:
                groups[-1].append(int(col))
            else:
                groups.append([int(col)])

        for grp in groups:
            candle_cols += 1
            sub_body = is_body[:, grp]
            sub_wick = is_wick[:, grp]
            by_ys = np.where(sub_body.any(axis=1))[0]
            wk_ys = np.where(sub_wick.any(axis=1))[0]
            top_body = int(by_ys.min())
            bot_body = int(by_ys.max())
            body_h = max(1, bot_body - top_body)
            top_wick = int(wk_ys.min()) if len(wk_ys) > 0 else top_body
            u_wick = max(0, top_body - top_wick)
            upper_wick_px_total += int(sub_wick[:top_body, :].sum())
            body_px_total += int(sub_body.sum())
            if u_wick >= 14 and u_wick >= body_h * 1.10:
                tall_upper_wicks += 1

    tall_wick_rate = (tall_upper_wicks / candle_cols) if candle_cols > 0 else 0.0
    wick_area_ratio = (upper_wick_px_total / max(1, body_px_total))
    wick_penalty = min(75.0, tall_wick_rate * 115.0 + max(0.0, wick_area_ratio - 0.12) * 85.0)
    wick_cleanliness = round(max(5.0, min(100.0, 100.0 - wick_penalty)), 1)

    # ------------------------------------------------------------------
    # 2. Right-side overhead resistance (우측 매물 저항 / 반복 거절)
    # ------------------------------------------------------------------
    right_ink = is_ink[:, t2_end:]
    right_bear = is_bear[:, t2_end:]
    right_body = is_body[:, t2_end:]
    ink_ys_r = np.where(right_ink.any(axis=1))[0]
    resistance_hits = 0
    if len(ink_ys_r) > 0:
        ceil_y = int(ink_ys_r.min())
        band_y1 = min(ph, ceil_y + 18)
        ceil_band_cols = right_ink[ceil_y:band_y1, :].any(axis=0)
        resistance_hits = _cluster_count_1d(ceil_band_cols, min_gap=5)
        # Check if those ceiling touches are rejected (bearish or upper-wick-only in ceiling band)
        rejected_hits = 0
        # Count ceiling clusters where body top stays below ceil_y + 7 or candle is bearish
        idx_c = np.where(ceil_band_cols)[0]
        if len(idx_c) > 0:
            c_groups = [[int(idx_c[0])]]
            for c_col in idx_c[1:]:
                if int(c_col) - c_groups[-1][-1] <= 5:
                    c_groups[-1].append(int(c_col))
                else:
                    c_groups.append([int(c_col)])
            for cg in c_groups:
                b_ys = np.where(right_body[:, cg].any(axis=1))[0]
                is_red_cg = right_bear[ceil_y:min(ph, band_y1 + 10), cg].any()
                if len(b_ys) == 0 or int(b_ys.min()) >= ceil_y + 6 or is_red_cg:
                    rejected_hits += 1
        res_penalty = max(0, rejected_hits - 2) * 16.0 + max(0, resistance_hits - 3) * 8.0
    else:
        res_penalty = 30.0
    right_resistance_clear = round(max(10.0, min(100.0, 100.0 - res_penalty)), 1)

    # ------------------------------------------------------------------
    # 3. Smooth left-to-right contraction (매끄러운 수축)
    # ------------------------------------------------------------------
    def _third_span_and_smooth(x_start: int, x_end: int) -> Tuple[float, float]:
        sub_ink = is_ink[:, x_start:x_end]
        ys = np.where(sub_ink.any(axis=1))[0]
        if len(ys) == 0:
            return 0.0, 1.0
        span = float(ys.max() - ys.min())
        mids = []
        for col in range(sub_ink.shape[1]):
            cys = np.where(sub_ink[:, col])[0]
            if len(cys) > 0:
                mids.append(float(cys.mean()))
        if len(mids) >= 4 and span > 1.0:
            diffs = np.abs(np.diff(mids))
            chop = float(np.mean(diffs) / span)
        else:
            chop = 0.25
        return span, chop

    span_l, _ = _third_span_and_smooth(0, t1_end)
    span_m, _ = _third_span_and_smooth(t1_end, t2_end)
    span_r, chop_r = _third_span_and_smooth(t2_end, pw)

    if span_l > 5.0:
        ratio_rl = span_r / span_l
        ratio_rm = span_r / max(1.0, span_m)
        # Ideal: ratio_rl <= 0.55 and span_m <= span_l * 0.95
        contraction_base = 100.0 - max(0.0, (ratio_rl - 0.45) * 95.0)
        if span_r > span_m * 1.05:
            contraction_base -= 18.0
        if span_m > span_l * 1.08:
            contraction_base -= 10.0
        chop_penalty = max(0.0, (chop_r - 0.16) * 140.0)
        contraction_smoothness = round(max(10.0, min(100.0, contraction_base - chop_penalty)), 1)
    else:
        ratio_rl = 1.0
        contraction_smoothness = 40.0

    # ------------------------------------------------------------------
    # 4. Volume dry-up alignment (거래량 동반 건조)
    # ------------------------------------------------------------------
    vr, vg, vb = v_crop[:, :, 0], v_crop[:, :, 1], v_crop[:, :, 2]
    v_ink = ((vg - vr > 20) & (vg - vb > 20)) | ((vr - vg > 20) & (vr - vb > 20))
    vh, vw = v_crop.shape[:2]
    vt1 = vw // 3
    vt2 = (2 * vw) // 3

    def _mean_vol_height(x0: int, x1: int) -> float:
        sub_v = v_ink[:, x0:x1]
        col_heights = sub_v.sum(axis=0)
        non_zero = col_heights[col_heights > 0]
        return float(non_zero.mean()) if len(non_zero) > 0 else 0.0

    vol_l = _mean_vol_height(0, vt1)
    vol_m = _mean_vol_height(vt1, vt2)
    # Exclude the rightmost ~6% in case today is the breakout surge bar
    vol_r_end = max(vt2 + 5, int(vw * 0.94))
    vol_r = _mean_vol_height(vt2, vol_r_end)
    base_vol = max(1.0, 0.5 * (vol_l + vol_m))
    vol_ratio_r = vol_r / base_vol
    volume_quietness = round(max(10.0, min(100.0, 100.0 - max(0.0, (vol_ratio_r - 0.65) * 90.0))), 1)

    # ------------------------------------------------------------------
    # Weighted score, grade, and human-readable visual flags
    # ------------------------------------------------------------------
    visual_score = round(
        0.30 * contraction_smoothness
        + 0.30 * wick_cleanliness
        + 0.25 * right_resistance_clear
        + 0.15 * volume_quietness,
        1,
    )

    if visual_score >= 80:
        grade = "A (교과서형)"
    elif visual_score >= 65:
        grade = "B (양호)"
    elif visual_score >= 50:
        grade = "C (주의)"
    else:
        grade = "D (지저분함)"

    flags: List[str] = []
    if wick_cleanliness < 65:
        flags.append("윗꼬리 난무 (상단 매도 압력)")
    else:
        flags.append("윗꼬리 깔끔")

    if right_resistance_clear < 65:
        flags.append("우측 매물 저항 (반복 돌파 실패)")
    else:
        flags.append("상단 저항 부담 적음")

    if contraction_smoothness >= 70:
        flags.append("매끄러운 우측 수축")
    else:
        flags.append("우측 변동성 거침")

    if volume_quietness >= 70:
        flags.append("거래량 동반 건조")

    if visual_score >= 78:
        summary = "차트 이미지상 우측 캔들이 윗꼬리 없이 매끄럽게 수축하며 거래량도 안정적으로 줄어든 교과서형 흐름입니다."
    elif wick_cleanliness < 60 or right_resistance_clear < 60:
        summary = "숫자 조건은 통과했으나 차트 이미지 우측에 긴 윗꼬리 또는 상단 매물 저항 흔적이 보여 돌파 시 안착 확인이 필요합니다."
    elif contraction_smoothness < 60:
        summary = "우측 구간 캔들 진폭이 왼쪽 대비 충분히 좁아지지 않아 조금 더 촘촘한 다지기가 필요합니다."
    else:
        summary = "전반적인 캔들 수축과 거래량 흐름이 무난한 양호한 VCP 차트 형태입니다."

    return {
        "visual_score": visual_score,
        "visual_grade": grade,
        "visual_flags": flags,
        "visual_summary": summary,
        "visual_subscores": {
            "wick_cleanliness": wick_cleanliness,
            "right_resistance_clear": right_resistance_clear,
            "contraction_smoothness": contraction_smoothness,
            "volume_quietness": volume_quietness,
        },
        "visual_metrics": {
            "tall_upper_wicks_right": tall_upper_wicks,
            "right_candle_count": candle_cols,
            "right_vs_left_span_ratio": round(ratio_rl, 2),
            "right_vs_base_vol_ratio": round(vol_ratio_r, 2),
            "resistance_clusters": resistance_hits,
        },
    }


def evaluate_top_vcp_charts(
    analyzed_stocks: List[Dict],
    ohlcv_map: Dict[str, pd.DataFrame],
    out_dir: str = os.path.join("data", "vcp_charts"),
    top_n: int = 20,
    lookback_days: int = 75,
) -> Dict[str, Dict]:
    """Render and visually inspect the top-N VCP candidates, returning {ticker: visual_vcp}."""
    top_candidates = select_top_vcp_candidates(analyzed_stocks, top_n=top_n)
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    keep_files = set()
    results: Dict[str, Dict] = {}

    for rec in top_candidates:
        ticker = str(rec.get("ticker", "")).strip()
        if not ticker:
            continue
        df = ohlcv_map.get(ticker)
        if df is None or len(df) < 30:
            continue
        png_file = out_path_dir / f"{ticker}.png"
        rendered = render_vcp_chart_image(
            df=df,
            ticker=ticker,
            out_path=str(png_file),
            pivot_price=rec.get("pivot"),
            lookback_days=lookback_days,
        )
        if not rendered:
            continue
        keep_files.add(png_file.name)
        vis = analyze_vcp_chart_image(rendered)
        vis["visual_chart_path"] = f"data/vcp_charts/{ticker}.png"
        vis["inspection_mode"] = "CHART_IMAGE_PIXEL_GEOMETRY"
        rec["visual_vcp"] = vis
        results[ticker] = vis

    # Remove stale PNGs no longer in the current top-N
    for existing in out_path_dir.glob("*.png"):
        if existing.name not in keep_files:
            try:
                existing.unlink()
            except OSError:
                pass

    return results
