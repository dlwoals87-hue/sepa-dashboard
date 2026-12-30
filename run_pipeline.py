"""Main SEPA V2.0 Pipeline Runner with Dynamic Delta-Sync Cache (ohlcv_cache.pkl)."""

import copy
import json
import os
import pickle
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import pandas as pd
try:
    import yfinance as yf
except ImportError:
    yf = None

from config import DEFAULT_CONFIG
from deal_filter import deal_status, find_price_pin
from earnings_calendar import earnings_fields, fetch_upcoming_earnings
from data_provider import DATA_POLICY, fetch_finviz_candidates, fetch_yfinance_ohlcv_batch, init_db, normalize_ohlcv_df, save_snapshot
from export_service import export_csv, export_excel, export_json
from fundamentals import align_quarters, analyze_fundamentals, quarters_are_consecutive
from vcp_swing import assess as assess_swing_vcp
from sec_quarters import annual_series, financials_need_refresh, latest_periods, quarter_key, quarterly_series
from market_regime import build_regime_history, compute_prior_regime, evaluate_market_regime
from pattern_engine import detect_vcp_pattern
from pivot_entry import chart_view, evaluate_entry_status
from relative_strength import compute_universe_rs
from sector_trail import build_sector_trail
from signal_backfill import analyze_session, find_unscheduled_closures
from signal_scorecard import enrich_tracker
from signal_tracker import _atomic_write_json, _validate_bar_row, get_latest_completed_us_trading_day, is_us_trading_day, next_us_trading_day, register_closures, sessions_to_backfill, update_signal_tracker, validate_index_freshness, validate_index_sufficiency, validate_spy_freshness
from trend_template import evaluate_trend_template
from universe import filter_universe

SEC_EXCHANGE_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
ALLOWED_SEC_EXCHANGES = {"NASDAQ": "NASDAQ", "NYSE": "NYSE", "NYSE AMERICAN": "AMEX", "CBOE BZX": "AMEX"}
CACHE_FILE = "ohlcv_cache.pkl"


NASDAQ_SCREENER_URL = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25&offset=0&download=true"


NDX100_SET = {
    "ADBE","AMD","ABNB","ALNY","GOOGL","GOOG","AMZN","AEP","AMGN","ADI","AAPL","AMAT","APP","ARM",
    "ASML","ALAB","ADSK","ADP","AXON","BKR","BKNG","AVGO","CDNS","CTAS","CSCO","CCEP","CMCSA","CEG",
    "CPRT","CRWV","COST","CRWD","CSX","DDOG","DXCM","FANG","DASH","EXC","FAST","FER","FTNT","GEHC",
    "GILD","HONA","HON","IDXX","INTC","INTU","ISRG","KDP","KLAC","LRCX","LIN","LITE","MAR","MRVL",
    "MELI","META","MCHP","MU","MSFT","MSTR","MRNA","MDLZ","MPWR","MNST","NBIS","NFLX","NVDA","NXPI",
    "ORLY","ODFL","PCAR","PLTR","PANW","PAYX","PYPL","PDD","PEP","QCOM","REGN","RKLB","ROP","ROST",
    "SNDK","STX","SHOP","SPCX","SBUX","SNPS","TMUS","TTWO","TER","TSLA","TXN","TRI","VRTX","WMT",
    "WDC","WDAY","XEL"
}


def fetch_sp500_set() -> set:
    try:
        req = urllib.request.Request(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            html_txt = resp.read().decode("utf-8", errors="ignore")
        import io
        tables = pd.read_html(io.StringIO(html_txt))
        if tables and "Symbol" in tables[0].columns:
            return {str(x).strip().upper().replace(".", "-") for x in tables[0]["Symbol"].tolist()}
    except Exception:
        pass
    return set()


def fetch_nasdaq_sector_map() -> Dict[str, Dict]:
    """Fetches real Sector & Industry for ALL US stocks in 1 fast request from Nasdaq official API."""
    try:
        req = urllib.request.Request(
            NASDAQ_SCREENER_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("data", {}).get("rows", [])
        out = {}
        for r in rows:
            sym = str(r.get("symbol", "")).strip().upper()
            if sym:
                mc_raw = str(r.get("marketCap") or "").replace(",", "").replace("$", "").strip()
                try:
                    mc_b = round(float(mc_raw) / 1e9, 2) if mc_raw else None
                except Exception:
                    mc_b = None
                out[sym] = {
                    "sector": str(r.get("sector") or "Unknown").strip() or "Unknown",
                    "industry": str(r.get("industry") or "Unknown").strip() or "Unknown",
                    "market_cap_b": mc_b,
                }
        return out
    except Exception:
        return {}


def fetch_sec_all_us_universe() -> Dict[str, Dict]:
    req = urllib.request.Request(
        SEC_EXCHANGE_URL,
        headers={"User-Agent": "SEPA-Dashboard-V2/2.0 (research@example.com)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    fields = data.get("fields", [])
    rows = data.get("data", [])
    idx_cik, idx_name, idx_ticker, idx_exch = fields.index("cik"), fields.index("name"), fields.index("ticker"), fields.index("exchange")

    meta: Dict[str, Dict] = {}
    for row in rows:
        exch_raw = str(row[idx_exch] or "").strip().upper()
        if exch_raw not in ALLOWED_SEC_EXCHANGES:
            continue
        ticker = str(row[idx_ticker] or "").strip().upper()
        name = str(row[idx_name] or ticker).strip()
        if not ticker or "-" in ticker or "." in ticker or len(ticker) > 5:
            continue
        if len(ticker) == 5 and ticker[-1] in ("W", "R", "U", "P"):
            continue
        meta[ticker] = {"cik": str(row[idx_cik]).zfill(10), "ticker": ticker, "name": name, "sector": "Unknown", "industry": "Unknown", "exchange": ALLOWED_SEC_EXCHANGES[exch_raw]}
    return meta


def fetch_yfinance_delta_batch(tickers: List[str], start_date: str) -> Dict[str, pd.DataFrame]:
    all_symbols = list(dict.fromkeys(tickers + ["SPY", "QQQ", "IWM"]))
    raw = yf.download(all_symbols, start=start_date, interval="1d", auto_adjust=True, group_by="ticker", threads=True, progress=False)
    out: Dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    if not isinstance(raw.columns, pd.MultiIndex):
        if len(all_symbols) == 1:
            out[all_symbols[0]] = normalize_ohlcv_df(raw)
        return out
    top_level = set(raw.columns.get_level_values(0))
    for sym in all_symbols:
        if sym in top_level:
            norm = normalize_ohlcv_df(raw[sym])
            if not norm.empty:
                out[sym] = norm
    return out


def load_or_update_ohlcv(tickers: List[str]) -> Dict[str, pd.DataFrame]:
    ohlcv_map: Dict[str, pd.DataFrame] = {}
    last_date_str = None

    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                cached = pickle.load(f)
            ohlcv_map = cached.get("ohlcv_map", {})
            last_date_str = cached.get("last_date")
        except Exception:
            ohlcv_map = {}

    today_utc = datetime.now(timezone.utc).date()
    if ohlcv_map and last_date_str:
        last_dt = datetime.strptime(last_date_str, "%Y-%m-%d").date()
        delta_days = (today_utc - last_dt).days
        if delta_days <= 0:
            print(f"      로컬 캐시({last_date_str})가 이미 최신입니다. 네트워크 다운로드를 건너뜁니다.")
            return ohlcv_map
        start_str = (last_dt - timedelta(days=2)).strftime("%Y-%m-%d")
        print(f"      증분 업데이트 모드: {last_date_str} 이후 {delta_days}일치만 유동적으로 수집합니다 (start={start_str})...")
        chunk_size = 300
        total_chunks = (len(tickers) + chunk_size - 1) // chunk_size
        for i in range(0, len(tickers), chunk_size):
            chunk = tickers[i : i + chunk_size]
            print(f"      증분 배치 {(i // chunk_size) + 1}/{total_chunks} 수집 중...")
            try:
                delta_map = fetch_yfinance_delta_batch(chunk, start_str)
                for sym, new_df in delta_map.items():
                    if sym in ohlcv_map and not ohlcv_map[sym].empty:
                        merged = pd.concat([ohlcv_map[sym], new_df])
                        merged = merged.loc[~merged.index.duplicated(keep="last")].sort_index().tail(1300)
                        ohlcv_map[sym] = merged
                    else:
                        ohlcv_map[sym] = new_df
            except Exception as exc:
                print(f"      증분 배치 일부 오류(계속 진행): {exc}")
            time.sleep(0.2)
    else:
        print(f"      최초 실행: 총 {len(tickers)}개 종목 5년치 일봉 분할 다운로드 중...")
        chunk_size = 200
        total_chunks = (len(tickers) + chunk_size - 1) // chunk_size
        for i in range(0, len(tickers), chunk_size):
            chunk = tickers[i : i + chunk_size]
            print(f"      배치 {(i // chunk_size) + 1}/{total_chunks} ({len(chunk)}개 종목) 수집 중...")
            try:
                ohlcv_map.update(fetch_yfinance_ohlcv_batch(chunk, period="5y"))
            except Exception as exc:
                print(f"      배치 {(i // chunk_size) + 1} 일부 오류(계속 진행): {exc}")
            time.sleep(0.3)

    spy_df = ohlcv_map.get("SPY")
    latest_dt = spy_df.index[-1].strftime("%Y-%m-%d") if (spy_df is not None and not spy_df.empty) else today_utc.strftime("%Y-%m-%d")
    # A run during market hours stores a half-finished bar: date the cache by the last finished session so the next run fetches it again.
    latest_dt = min(latest_dt, get_latest_completed_us_trading_day(datetime.now(timezone.utc)))
    with open(CACHE_FILE, "wb") as f:
        pickle.dump({"last_date": latest_dt, "ohlcv_map": ohlcv_map}, f)
    return ohlcv_map



def build_breadth_history(history, spy_df, eligible_set, sp500_set, ndx100_set, analyzed_stocks, regime, trade_date):
    hist_path = os.path.join("data", "market_history.json")
    os.makedirs("data", exist_ok=True)
    records = {}
    if os.path.exists(hist_path):
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                for row in loaded:
                    if isinstance(row, dict) and row.get("date"):
                        records[row["date"]] = row
        except Exception:
            records = {}

    date_strs = []
    if spy_df is not None and not spy_df.empty:
        date_strs = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10] for d in spy_df.tail(252).index]
    # Sessions no run captured (a late or failed job) are recomputed from prices.
    if any(ds not in records and ds < trade_date for ds in date_strs):
        # The recomputed 50/80 share uses a different rule than the daily one, so it
        # may start a new history but must not be mixed into an existing one.
        new_history = len(records) < 60
        elig_b50_cnt = [0] * len(date_strs)
        elig_b50_tot = [0] * len(date_strs)
        elig_b200_cnt = [0] * len(date_strs)
        elig_b200_tot = [0] * len(date_strs)
        sp_risk_cnt = [0] * len(date_strs)
        sp_tot_cnt = [0] * len(date_strs)
        ndx_risk_cnt = [0] * len(date_strs)
        ndx_tot_cnt = [0] * len(date_strs)

        date_to_pos = {ds: idx for idx, ds in enumerate(date_strs)}
        target_tickers = set(eligible_set) | set(sp500_set) | set(ndx100_set)

        for t in target_tickers:
            df = history.get(t)
            if df is None or df.empty or "Close" not in df.columns:
                continue
            close_obj = df["Close"]
            if isinstance(close_obj, pd.DataFrame):
                close_obj = close_obj.iloc[:, 0]
            closes = pd.to_numeric(close_obj, errors="coerce").dropna()
            sma50 = closes.rolling(50).mean()
            sma200 = closes.rolling(200).mean()
            roll_peak = closes.rolling(504, min_periods=20).max()
            roll_low = closes.rolling(504, min_periods=20).min()

            is_elig = t in eligible_set
            is_sp = t in sp500_set
            is_ndx = t in ndx100_set

            for dt, c_val, s50, s200, pk, lw in zip(closes.index, closes, sma50, sma200, roll_peak, roll_low):
                ds = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)[:10]
                pos = date_to_pos.get(ds)
                if pos is None:
                    continue
                if is_elig:
                    if pd.notna(s50):
                        elig_b50_tot[pos] += 1
                        if c_val > s50:
                            elig_b50_cnt[pos] += 1
                    if pd.notna(s200):
                        elig_b200_tot[pos] += 1
                        if c_val > s200:
                            elig_b200_cnt[pos] += 1
                if is_sp or is_ndx:
                    in_5080 = False
                    if pd.notna(pk) and pd.notna(lw) and lw > 0 and pk > 0:
                        runup = (pk / lw - 1.0) * 100.0
                        dd = (c_val / pk - 1.0) * 100.0
                        if runup >= 100.0 and dd <= -10.0:
                            in_5080 = True
                    if is_sp:
                        sp_tot_cnt[pos] += 1
                        if in_5080:
                            sp_risk_cnt[pos] += 1
                    if is_ndx:
                        ndx_tot_cnt[pos] += 1
                        if in_5080:
                            ndx_risk_cnt[pos] += 1

        for pos, ds in enumerate(date_strs):
            if ds in records:
                continue
            row = {"date": ds}
            if elig_b50_tot[pos] > 0:
                row["b50"] = round((elig_b50_cnt[pos] / elig_b50_tot[pos]) * 100.0, 1)
            if elig_b200_tot[pos] > 0:
                row["b200"] = round((elig_b200_cnt[pos] / elig_b200_tot[pos]) * 100.0, 1)
            if new_history and sp_tot_cnt[pos] > 0:
                row["sp500_5080_pct"] = round((sp_risk_cnt[pos] / sp_tot_cnt[pos]) * 100.0, 1)
            if new_history and ndx_tot_cnt[pos] > 0:
                row["ndx100_5080_pct"] = round((ndx_risk_cnt[pos] / ndx_tot_cnt[pos]) * 100.0, 1)
            records[ds] = row

    sp_risk_now = sum(1 for x in analyzed_stocks if x.get("in_sp500") and x.get("rule_50_80_status") in ("고위험 (50/80 경보)", "진행중 (-50% 도달)", "초기 이탈 관찰"))
    ndx_risk_now = sum(1 for x in analyzed_stocks if x.get("in_ndx100") and x.get("rule_50_80_status") in ("고위험 (50/80 경보)", "진행중 (-50% 도달)", "초기 이탈 관찰"))
    sp_tot_now = len(sp500_set) if sp500_set else 500
    ndx_tot_now = len(ndx100_set) if ndx100_set else 101

    records[trade_date] = {
        "date": trade_date,
        "b50": regime.get("pct_above_50_sma"),
        "b200": regime.get("pct_above_200_sma"),
        "leader_pct": regime.get("leader_tt_pass_pct"),
        "sp500_5080_pct": round((sp_risk_now / sp_tot_now) * 100.0, 1) if sp_tot_now else None,
        "ndx100_5080_pct": round((ndx_risk_now / ndx_tot_now) * 100.0, 1) if ndx_tot_now else None,
    }

    ordered = [records[k] for k in sorted(records.keys())][-260:]
    try:
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(ordered, f, ensure_ascii=False)
    except Exception:
        pass
    return ordered


MAX_LATE_SHARE = 0.05


def count_late_stocks(records: List[Dict], ohlcv_map: Dict, trade_date: str) -> int:
    """Stocks still without a bar for trade_date. Yahoo serves many of them hours after the indexes on some nights."""
    late = 0
    for r in records:
        df = ohlcv_map.get(r["ticker"])
        late += df is None or df.empty or df.index[-1].strftime("%Y-%m-%d") < trade_date
    return late


def recover_missing_held_ohlcv(
    tracker_data: Dict,
    ohlcv_map: Dict,
    expected_us_day: str,
    fetch_delta_fn=None,
) -> List[str]:
    """Selectively re-fetches ONLY held OPEN/PENDING_ENTRY tickers with missing/invalid bars and replaces invalid rows safely."""
    if not isinstance(tracker_data, dict):
        return []
    need_recovery: Dict[str, str] = {}
    for sig in (list(tracker_data.get("signals", [])) + list(tracker_data.get("shadow_signals", [])) + list(tracker_data.get("control_signals", []))):
        if sig.get("status") not in ("PENDING_ENTRY", "OPEN"):
            continue
        sym = sig.get("ticker")
        if not sym:
            continue
        last_proc = sig.get("last_updated_date") or sig.get("signal_date") or ""
        if not last_proc or last_proc >= expected_us_day:
            continue
        df = ohlcv_map.get(sym)
        expected_next_td = next_us_trading_day(last_proc)
        missing_any = df is None or df.empty
        missing_gap = False
        has_invalid_bar = False
        if not missing_any:
            df_dates = set(df.index.strftime("%Y-%m-%d"))
            if expected_next_td <= expected_us_day and expected_next_td not in df_dates:
                missing_gap = True
            elif max(df_dates) < expected_us_day:
                missing_gap = True
            for b_idx, b_row in df.iterrows():
                b_dt = b_idx.strftime("%Y-%m-%d")
                if last_proc < b_dt <= expected_us_day:
                    ok_b, _ = _validate_bar_row(b_row)
                    if not ok_b:
                        has_invalid_bar = True
                        break
        if missing_any or missing_gap or has_invalid_bar or sig.get("tracking_delayed"):
            prev = need_recovery.get(sym)
            if prev is None or last_proc < prev:
                need_recovery[sym] = last_proc

    if not need_recovery:
        return []

    earliest_dt = min(need_recovery.values())
    start_dt = (datetime.strptime(earliest_dt, "%Y-%m-%d").date() - timedelta(days=1)).strftime("%Y-%m-%d")
    fetcher = fetch_delta_fn or fetch_yfinance_delta_batch
    recovered_syms: List[str] = []
    try:
        fetched = fetcher(list(need_recovery.keys()), start_dt)
        for sym, new_df in (fetched or {}).items():
            if new_df is None or new_df.empty:
                continue
            new_df = new_df[new_df.index.strftime("%Y-%m-%d") <= expected_us_day]
            if new_df.empty:
                continue

            valid_new_by_dt = {}
            for n_idx, n_row in new_df.iterrows():
                if _validate_bar_row(n_row)[0]:
                    valid_new_by_dt[n_idx.strftime("%Y-%m-%d")] = (n_idx, n_row)

            old_df = ohlcv_map.get(sym)
            if old_df is None or old_df.empty:
                if not valid_new_by_dt:
                    continue
                valid_rows = [v[1] for v in valid_new_by_dt.values()]
                valid_idxs = [v[0] for v in valid_new_by_dt.values()]
                ohlcv_map[sym] = pd.DataFrame(valid_rows, index=pd.DatetimeIndex(valid_idxs)).sort_index()
                recovered_syms.append(sym)
                continue

            merged_rows = {}
            actually_recovered = False
            for o_idx, o_row in old_df.iterrows():
                o_dt = o_idx.strftime("%Y-%m-%d")
                if _validate_bar_row(o_row)[0]:
                    # Preserve existing valid cached bar unconditionally
                    merged_rows[o_dt] = (o_idx, o_row)
                elif o_dt in valid_new_by_dt:
                    # Replace invalid cached bar (e.g. Volume=0) with valid fetched bar
                    merged_rows[o_dt] = valid_new_by_dt[o_dt]
                    actually_recovered = True
                else:
                    merged_rows[o_dt] = (o_idx, o_row)

            for n_dt, (n_idx, n_row) in valid_new_by_dt.items():
                if n_dt not in merged_rows:
                    merged_rows[n_dt] = (n_idx, n_row)
                    actually_recovered = True

            if actually_recovered:
                ordered = sorted(merged_rows.items(), key=lambda kv: kv[0])
                ohlcv_map[sym] = pd.DataFrame(
                    [v[1][1] for v in ordered],
                    index=pd.DatetimeIndex([v[1][0] for v in ordered]),
                ).tail(1300)
                recovered_syms.append(sym)
    except Exception as exc:
        print(f"[WARN] Selective held-stock OHLCV recovery failed (continuing safely): {exc}")
    return recovered_syms

def fetch_sec_submissions(cik_str: str) -> Dict:
    req = urllib.request.Request(
        f"https://data.sec.gov/submissions/CIK{cik_str}.json",
        headers={"User-Agent": "QuantResearchApp/2.0 (contact@quant-local.org)"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def top_up_history(hist: pd.DataFrame, cached: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Yahoo sometimes omits the newest session from a long download. Append sessions the price cache already has,
    scaled to the download's dividend adjustment, so charts never end a day before the ranking data.
    """
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if hist is None or hist.empty or cached is None or cached.empty:
        return hist
    # Ticker.history() dates carry a New York time zone, batch downloads do not: compare plain dates only
    hist, cached = hist.copy(), cached.copy()
    for df in (hist, cached):
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    newer = cached.loc[cached.index > hist.index[-1], cols].dropna()
    if newer.empty or hist.index[-1] not in cached.index:
        return hist
    ratio = float(hist["Close"].iloc[-1]) / float(cached.loc[hist.index[-1], "Close"])
    if not 0.8 < ratio < 1.25:  # split between the two downloads: do not guess
        return hist
    newer = newer.astype("float64")
    newer[cols[:4]] *= ratio
    return pd.concat([hist[cols], newer])


def close_by_date(df: Optional[pd.DataFrame]) -> Dict[str, float]:
    if df is None or df.empty:
        return {}
    return {d.strftime("%Y-%m-%d"): round(float(v), 2) for d, v in df["Close"].items() if pd.notna(v)}


def find_deal_stocks(eligible: List[Dict], ohlcv_map: Dict, fetch_submissions=fetch_sec_submissions) -> Dict[str, Dict]:
    """Stocks pinned to a takeover price. They stay visible in search but leave every candidate list."""
    out: Dict[str, Dict] = {}
    for rec in eligible:
        df = ohlcv_map.get(rec["ticker"])
        if df is None or df.empty:
            continue
        tail = df["Close"].dropna().tail(252)
        pin = find_price_pin(tail.tolist(), [d.strftime("%Y-%m-%d") for d in tail.index])
        if not pin:
            continue
        subs = None
        try:
            time.sleep(0.15)
            subs = fetch_submissions(rec["cik"]) if rec.get("cik") else None
        except Exception:
            pass  # no document check possible: stays SUSPECTED
        status = deal_status(pin, subs, datetime.now(timezone.utc).date())
        out[rec["ticker"]] = {
            "deal_status": status,
            "deal_since": pin["since"],
            "universe_status": "EXCLUDED",
            "universe_reason": "인수·합병 진행 (SEC 서류 확인)" if status == "CONFIRMED" else "인수 진행 추정 (주가가 한 가격에 고정됨)",
        }
    return out


def execute_tracker_update_safe(
    tracker_path: str,
    out_json: str,
    analyzed_stocks: List[Dict],
    ohlcv_map: Dict,
    regime_for_tracker: Dict,
    market_trade_date: str,
    spy_valid: bool,
    index_fresh: bool,
    index_reason: str,
    now_utc: datetime,
    expected_us_day: str,
    fetch_delta_fn=None,
    analyze_missed=None,
) -> Dict:
    signal_tracker_payload = {
        "updated_at": market_trade_date,
        "last_success_date": None,
        "update_status": "INIT",
        "new_signals_blocked": not index_fresh,
        "new_signals_block_reason": index_reason,
        "total_signals": 0,
        "open_count": 0,
        "skipped_count": 0,
        "summary": {},
        "by_regime": {},
        "signals": [],
    }
    _last_valid_tracker = None
    try:
        if os.path.exists(tracker_path):
            with open(tracker_path, "r", encoding="utf-8") as _tf:
                _last_valid_tracker = json.load(_tf)
            recover_missing_held_ohlcv(_last_valid_tracker, ohlcv_map, expected_us_day, fetch_delta_fn=fetch_delta_fn)
        if not spy_valid and _last_valid_tracker is not None:
            signal_tracker_payload = dict(_last_valid_tracker)
            signal_tracker_payload["last_success_date"] = _last_valid_tracker.get("last_success_date") or _last_valid_tracker.get("updated_at")
            signal_tracker_payload["update_status"] = "STALE_WARNING"
            signal_tracker_payload["new_signals_blocked"] = True
            signal_tracker_payload["new_signals_block_reason"] = index_reason or "SPY 데이터 누락으로 신규 포착 보류"
            signal_tracker_payload["stale_warning"] = index_reason or "SPY 데이터 누락으로 신규 포착·갱신 보류"
        else:
            missed = []
            if index_fresh and analyze_missed is not None and _last_valid_tracker is not None:
                sessions = [d.strftime("%Y-%m-%d") for d in ohlcv_map["SPY"].index[-30:]]
                for day in sessions_to_backfill(_last_valid_tracker, sessions, market_trade_date):
                    day_regime = (regime_for_tracker.get("regime_history") or {}).get(day)
                    if day_regime:
                        try:
                            missed.append({"date": day, "regime": day_regime, "stocks": analyze_missed(day, day_regime)})
                        except Exception as _bf_err:
                            print(f"[WARN] {day} 놓친 신호 보충 실패(다음 수집 때 재시도): {_bf_err}")
            signal_tracker_payload = update_signal_tracker(
                tracker_path, analyzed_stocks, ohlcv_map, regime_for_tracker, market_trade_date,
                allow_new_signals=index_fresh, now_utc=now_utc, missed_sessions=missed,
            )
            if not index_fresh:
                signal_tracker_payload["update_status"] = "STALE_WARNING"
                signal_tracker_payload["stale_warning"] = index_reason
    except Exception as _st_err:
        print(f"[WARN] signal_tracker update failed (existing tracker preserved): {_st_err}")
        if _last_valid_tracker is not None:
            signal_tracker_payload = dict(_last_valid_tracker)
        elif os.path.exists(out_json):
            try:
                with open(out_json, "r", encoding="utf-8") as _oj:
                    _prev_dash = json.load(_oj)
                if isinstance(_prev_dash.get("signal_tracker"), dict):
                    signal_tracker_payload = dict(_prev_dash["signal_tracker"])
            except Exception:
                pass
        signal_tracker_payload["last_success_date"] = signal_tracker_payload.get("last_success_date") or signal_tracker_payload.get("updated_at")
        signal_tracker_payload["update_status"] = "FAILED"
        signal_tracker_payload["new_signals_blocked"] = True
        signal_tracker_payload["new_signals_block_reason"] = f"갱신 실패: {_st_err}"
        signal_tracker_payload["error"] = str(_st_err)
        signal_tracker_payload["stale_warning"] = True
    return signal_tracker_payload


def run_sepa_pipeline(finviz_filters: Dict[str, str] = None, max_universe: int = 0, out_json: str = "sepa_dashboard_data.json") -> Dict:
    cfg_u = DEFAULT_CONFIG["universe"]
    cfg_r = DEFAULT_CONFIG["regime"]
    cfg_rs = DEFAULT_CONFIG["rs"]
    cfg_tt = DEFAULT_CONFIG["tt"]
    cfg_vcp = DEFAULT_CONFIG["vcp"]
    cfg_entry = DEFAULT_CONFIG["entry"]

    print("[1/4] Stage 1: SEC EDGAR 미국 전체 상장사(NYSE/NASDAQ/AMEX) 목록 확보 중...")
    try:
        meta_map = fetch_sec_all_us_universe()
        tickers = list(meta_map.keys())
        source_label = "sec_edgar_all_us+yfinance"
        sec_sectors = fetch_nasdaq_sector_map()
        if sec_sectors:
            print(f"      Nasdaq 공식 API에서 {len(sec_sectors)}개 종목 섹터/산업 매핑 완료!")
            for t, info in meta_map.items():
                if t in sec_sectors:
                    info["sector"] = sec_sectors[t]["sector"]
                    info["industry"] = sec_sectors[t]["industry"]
                    info["market_cap_b"] = sec_sectors[t].get("market_cap_b")
    except Exception:
        fv = fetch_finviz_candidates(finviz_filters or {"Index": "NASDAQ 100"}, max_retries=1)
        meta_map = fv.get("meta", {})
        tickers = fv.get("tickers", [])
        source_label = "finviz+yfinance"

    if max_universe > 0:
        tickers = tickers[:max_universe]

    print("[2/4] Stage 2: yfinance 주가 데이터 확보 및 기준 거래일 확정(미래참조 차단) 중...")
    ohlcv_map = load_or_update_ohlcv(tickers)
    now_utc = datetime.now(timezone.utc)
    closures = find_unscheduled_closures(ohlcv_map, is_us_trading_day)
    if closures:
        print(f"      예고 없는 휴장일 확인: {sorted(closures)}")
        register_closures(closures)
    expected_us_day = get_latest_completed_us_trading_day(now_utc)
    for _sym_k, _df_k in list(ohlcv_map.items()):
        if _df_k is not None and not _df_k.empty:
            ohlcv_map[_sym_k] = _df_k[_df_k.index.strftime("%Y-%m-%d") <= expected_us_day]

    spy_df, qqq_df, iwm_df = ohlcv_map.get("SPY"), ohlcv_map.get("QQQ"), ohlcv_map.get("IWM")
    spy_fresh, market_trade_date, spy_reason = validate_spy_freshness(spy_df, now_utc)
    qqq_fresh, _, qqq_reason = validate_index_freshness(qqq_df, expected_us_day, "QQQ")
    spy_suff, spy_suff_reason = validate_index_sufficiency(spy_df, 200, "SPY")
    qqq_suff, qqq_suff_reason = validate_index_sufficiency(qqq_df, 200, "QQQ")
    if market_trade_date < expected_us_day:
        for _sym_k, _df_k in list(ohlcv_map.items()):
            if _df_k is not None and not _df_k.empty:
                ohlcv_map[_sym_k] = _df_k[_df_k.index.strftime("%Y-%m-%d") <= market_trade_date]
        spy_df, qqq_df, iwm_df = ohlcv_map.get("SPY"), ohlcv_map.get("QQQ"), ohlcv_map.get("IWM")

    print("[3/4] Stage 0 유니버스 필터링 및 SEPA 엔진(RS, TT01~TT10, VCP, Regime) 계산 중...")
    raw_records: List[Dict] = []
    for t in tickers:
        df = ohlcv_map.get(t)
        meta = meta_map.get(t, {})
        if df is None or df.empty:
            raw_records.append({"ticker": t, **meta, "history_days": 0})
            continue
        close_now = float(df["Close"].iloc[-1])
        avg_dv50 = float((df["Close"] * df["Volume"]).tail(50).mean())
        raw_records.append({
            "cik": meta.get("cik"),
            "ticker": t,
            "name": meta.get("name", t),
            "sector": meta.get("sector", "Unknown"),
            "industry": meta.get("industry", "Unknown"),
            "market_cap_b": meta.get("market_cap_b"),
            "in_ndx100": t in NDX100_SET,
            "exchange": meta.get("exchange", "NASDAQ"),
            "security_type": "COMMON",
            "history_days": len(df),
            "price": round(close_now, 2),
            "avg_dollar_vol_50d": round(avg_dv50, 0),
            "eps_ttm": 1.0,
        })

    sp500_set = fetch_sp500_set()
    for r in raw_records:
        r["in_sp500"] = r["ticker"] in sp500_set
    uni = filter_universe(raw_records, cfg_u)
    deals = find_deal_stocks(uni["eligible"], ohlcv_map)
    if deals:
        print("      인수 진행 종목 후보 제외: " + ", ".join(f"{t}({d['deal_status']})" for t, d in sorted(deals.items())))
    rs_map = compute_universe_rs(ohlcv_map, spy_df, cfg_rs)

    above_50_cnt, above_200_cnt, total_valid = 0, 0, 0
    leader_total, leader_tt_pass = 0, 0
    analyzed_stocks = []

    for rec in uni["eligible"]:
        t = rec["ticker"]
        df = ohlcv_map.get(t)
        rs_info = rs_map.get(t, {})
        rs_rank = rs_info.get("system_rs_rank")
        tt = evaluate_trend_template(df, rs_rank, cfg_tt)
        pat = detect_vcp_pattern(df, cfg_vcp)
        if df is not None and len(df) >= 200:
            total_valid += 1
            c = df["Close"]
            if float(c.iloc[-1]) > float(c.rolling(50).mean().iloc[-1]):
                above_50_cnt += 1
            if float(c.iloc[-1]) > float(c.rolling(200).mean().iloc[-1]):
                above_200_cnt += 1
        if rs_rank is not None and rs_rank >= cfg_r.leader_rs_threshold and t not in deals:
            leader_total += 1
            if tt["tt_status"] == "PASS":
                leader_tt_pass += 1
        analyzed_stocks.append({**rec, **rs_info, **tt, **pat, "analysis_trade_date": market_trade_date, **deals.get(t, {})})

    pct_50 = (above_50_cnt / total_valid * 100.0) if total_valid > 0 else None
    pct_200 = (above_200_cnt / total_valid * 100.0) if total_valid > 0 else None
    leader_pct = (leader_tt_pass / leader_total * 100.0) if leader_total > 0 else None
    regime = evaluate_market_regime(spy_df, qqq_df, iwm_df, pct_50, pct_200, leader_pct, cfg_r)

    # Enrich ALL TT PASS candidates concurrently (8 threads -> ~10-15s for ~200 stocks)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    tt_pass_items = sorted(
        [x for x in analyzed_stocks if x.get("tt_status") == "PASS" or x.get("in_ndx100")],
        key=lambda x: (x.get("tt_status") == "PASS", x.get("system_rs_rank", 0)),
        reverse=True,
    )
    tt_pass_map = {x["ticker"]: x for x in tt_pass_items}

    def _fetch_sec_financials(cik_str):
        if not cik_str:
            return [], [], None
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_str}.json"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "QuantResearchApp/2.0 (contact@quant-local.org)", "Accept-Encoding": "gzip, deflate"},
        )
        import gzip
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            facts = json.loads(raw.decode("utf-8")).get("facts", {}).get("us-gaap", {})

        def _periods(tag):
            units = facts.get(tag, {}).get("units", {})
            return latest_periods(units.get("USD/shares") or units.get("USD") or units.get("shares") or [])

        share_periods = _periods("WeightedAverageNumberOfDilutedSharesOutstanding")
        net_periods = _periods("NetIncomeLoss")

        def _pick(tag_names, build, min_len):
            """First tag wins, unless a later tag has newer data (companies do switch tags)."""
            best = None
            for tag in tag_names:
                res = build(_periods(tag))
                series = res[0] if isinstance(res, tuple) else res
                if len(series) >= min_len and (best is None or max(series) > best[0]):
                    best = (max(series), res)
            return best[1] if best else None

        eps_tags = ["EarningsPerShareDiluted", "EarningsPerShareBasic", "IncomeLossFromContinuingOperationsPerDilutedShare", "IncomeLossFromContinuingOperationsPerBasicShare"]
        rev_tags = [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
        ]
        net_tags = ["NetIncomeLoss", "ProfitLoss"]

        def _labelled(series):
            return {k: (f"{k[5:]} '{k[2:4]}", v) for k, v in series.items()}

        q_eps_raw, eps_derived = _pick(eps_tags, lambda p: quarterly_series(p, True, share_periods, net_periods), 4) or ({}, set())
        q_eps_map = _labelled(q_eps_raw)
        q_rev_map = _labelled((_pick(rev_tags, quarterly_series, 4) or ({}, set()))[0])
        q_net_map = _labelled((_pick(net_tags, quarterly_series, 4) or ({}, set()))[0])

        q_keys = sorted(set(q_eps_map.keys()) | set(q_rev_map.keys()))[-8:]
        # Drop a series whose tag was abandoned (newest value older than the window shown on screen)
        def _aligned(q_map):
            if not q_map or max(q_map) < q_keys[0]:
                return []
            return align_quarters({k: v[1] for k, v in q_map.items()})
        q_eps = _aligned(q_eps_map)
        q_rev = _aligned(q_rev_map)

        q_labels = [
            (q_eps_map.get(k) or q_rev_map.get(k) or (k, 0))[0]
            for k in q_keys
        ]
        q_rev_b = [round(q_rev_map[k][1] / 1e9, 2) if k in q_rev_map else None for k in q_keys]
        q_net_b = [round(q_net_map[k][1] / 1e9, 2) if k in q_net_map else None for k in q_keys]
        q_eps_vals = [round(q_eps_map[k][1], 2) if k in q_eps_map else None for k in q_keys]
        q_eps_yoy = []
        for idx_q, k in enumerate(q_keys):
            yr_i, qt_i = k.split("-")
            prev_k = f"{int(yr_i) - 1}-{qt_i}"
            cur_v = q_eps_vals[idx_q]
            prev_v = round(q_eps_map[prev_k][1], 2) if prev_k in q_eps_map else None
            if cur_v is not None and prev_v is not None and abs(prev_v) > 1e-6:
                q_eps_yoy.append(round(((cur_v - prev_v) / abs(prev_v)) * 100.0, 1))
            else:
                q_eps_yoy.append(None)

        a_eps_map = _pick(eps_tags, annual_series, 2) or {}
        a_rev_map = _pick(rev_tags, annual_series, 2) or {}
        a_net_map = _pick(net_tags, annual_series, 2) or {}
        a_keys = sorted(set(a_eps_map.keys()) | set(a_rev_map.keys()))[-4:]
        a_labels = list(a_keys)
        a_eps_est = [False] * len(a_labels)
        a_rev_b = [round(a_rev_map[k] / 1e9, 2) if k in a_rev_map else None for k in a_keys]
        a_net_b = [round(a_net_map[k] / 1e9, 2) if k in a_net_map else None for k in a_keys]
        a_eps_vals = [round(a_eps_map[k], 2) if k in a_eps_map else None for k in a_keys]
        # Append TTM if we have at least 4 quarters
        if len(q_keys) >= 4 and quarters_are_consecutive(q_keys[-4:]):
            last4 = q_keys[-4:]
            ttm_rev = sum(q_rev_map[k][1] for k in last4 if k in q_rev_map) if all(k in q_rev_map for k in last4) else None
            ttm_net = sum(q_net_map[k][1] for k in last4 if k in q_net_map) if all(k in q_net_map for k in last4) else None
            ttm_eps = sum(q_eps_map[k][1] for k in last4 if k in q_eps_map) if all(k in q_eps_map for k in last4) else None
            if ttm_rev is not None or ttm_eps is not None:
                a_labels.append("TTM")
                a_eps_est.append(any(k in eps_derived for k in last4))
                a_rev_b.append(round(ttm_rev / 1e9, 2) if ttm_rev is not None else None)
                a_net_b.append(round(ttm_net / 1e9, 2) if ttm_net is not None else None)
                a_eps_vals.append(round(ttm_eps, 2) if ttm_eps is not None else None)

        a_eps_yoy = []
        for idx_a in range(len(a_labels)):
            if idx_a > 0 and a_eps_vals[idx_a] is not None and a_eps_vals[idx_a - 1] is not None and abs(a_eps_vals[idx_a - 1]) > 1e-6:
                a_eps_yoy.append(round(((a_eps_vals[idx_a] - a_eps_vals[idx_a - 1]) / abs(a_eps_vals[idx_a - 1])) * 100.0, 1))
            else:
                a_eps_yoy.append(None)

        sec_prof = {}
        try:
            sub_url = f"https://data.sec.gov/submissions/CIK{cik_str}.json"
            sub_req = urllib.request.Request(
                sub_url,
                headers={"User-Agent": "QuantResearchApp/2.0 (contact@quant-local.org)", "Accept-Encoding": "gzip, deflate"},
            )
            with urllib.request.urlopen(sub_req, timeout=8) as sresp:
                sraw = sresp.read()
                if sresp.headers.get("Content-Encoding") == "gzip":
                    sraw = gzip.decompress(sraw)
                sdata = json.loads(sraw.decode("utf-8"))
                sec_prof = {
                    "sic_desc": sdata.get("sicDescription", ""),
                    "website": sdata.get("website", ""),
                    "state": sdata.get("stateOfIncorporation", ""),
                    "category": sdata.get("category", ""),
                }
        except Exception:
            pass
        fin_payload = {
            "ticker": "",
            "source": "SEC EDGAR XBRL",
            "fetched_on": datetime.now(timezone.utc).date().isoformat(),
            "profile": sec_prof,
            "annual": {"labels": a_labels, "revenueB": a_rev_b, "netIncomeB": a_net_b, "eps": a_eps_vals, "epsYoY": a_eps_yoy, "epsEstimated": a_eps_est},
            "quarterly": {"labels": q_labels, "revenueB": q_rev_b, "netIncomeB": q_net_b, "eps": q_eps_vals, "epsYoY": q_eps_yoy, "epsEstimated": [k in eps_derived for k in q_keys]},
        }
        return q_eps, q_rev, fin_payload

    def _fetch_one_fund(ticker_sym):
        time.sleep(0.15)
        cik_str = tt_pass_map[ticker_sym].get("cik")
        try:
            q_eps, q_rev, fin_payload = _fetch_sec_financials(cik_str)
            if sum(v is not None for v in q_eps) >= 4 or sum(v is not None for v in q_rev) >= 4:
                if fin_payload:
                    fin_payload["ticker"] = ticker_sym
                return ticker_sym, {}, q_eps, q_rev, None, fin_payload
        except Exception:
            pass
        # Fallback to yfinance only if SEC XBRL lacked tags (with gentle handling)
        try:
            tk = yf.Ticker(ticker_sym)
            q_stmt = tk.quarterly_income_stmt
            q_eps, q_sales = {}, {}
            if q_stmt is not None and not q_stmt.empty:
                cols = list(q_stmt.columns)
                eps_row = q_stmt.loc["Diluted EPS"] if "Diluted EPS" in q_stmt.index else (q_stmt.loc["Basic EPS"] if "Basic EPS" in q_stmt.index else None)
                rev_row = q_stmt.loc["Total Revenue"] if "Total Revenue" in q_stmt.index else None
                for c in cols:
                    key = quarter_key(c.date())
                    if eps_row is not None and pd.notna(eps_row[c]):
                        q_eps[key] = float(eps_row[c])
                    if rev_row is not None and pd.notna(rev_row[c]):
                        q_sales[key] = float(rev_row[c])
            return ticker_sym, {}, align_quarters(q_eps), align_quarters(q_sales), None, None
        except Exception:
            return ticker_sym, {}, [], [], None, None

    fund_cache = {}
    if tt_pass_items:
        print(f"      Stage 3: 상승추세 합격 {len(tt_pass_items)}개 종목 분기 실적(EPS·매출) 병렬 조회 중...")
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_fetch_one_fund, t) for t in tt_pass_map]
            for fut in as_completed(futs):
                t_sym, info, qe, qs, ae, ar = fut.result()
                fund_cache[t_sym] = (info, qe, qs, ae, ar)

    ok_fund_cnt = sum(1 for v in fund_cache.values() if v[0] or len(v[1]) >= 5 or len(v[2]) >= 5)
    if tt_pass_items:
        print(f"      Stage 3 완료: 상위 {len(tt_pass_items)}개 중 {ok_fund_cnt}개 종목 실적 확보")

    earnings_calendar = fetch_upcoming_earnings(now_utc.date())
    if earnings_calendar is not None:
        hits = {t: earnings_calendar[t]["date"] for t in tt_pass_map if t in earnings_calendar}
        print(f"      실적 발표일: 3주 내 {len(earnings_calendar)}개 확인, 추세 합격·나스닥100 중 {len(hits)}개 {dict(sorted(hits.items(), key=lambda kv: kv[1])[:12])}")

    for item in analyzed_stocks:
        t = item["ticker"]
        df = ohlcv_map.get(t)
        entry = evaluate_entry_status(df, item["tt_status"], item["pattern_status"], item.get("pivot"), regime["regime"], cfg_entry)
        item.update(entry)
        # The stock's own stage, kept apart from the market: entry_status alone hides it while buying is paused.
        item["setup_status"] = entry["entry_status"] if regime["regime"] != "RISK_OFF" else evaluate_entry_status(
            df, item["tt_status"], item["pattern_status"], item.get("pivot"), "RISK_ON", cfg_entry)["entry_status"]
        if item.get("deal_status"):
            item["setup_status"] = "DEAL PENDING"
            item.update({"entry_status": "DEAL PENDING", "eod_confirmed": False, "d1_open_status": "NOT_TRIGGERED", "reason": item["universe_reason"]})
        # 50/80 Rule Risk Metric
        if df is not None and len(df) >= 60:
            peak_idx = df["High"].idxmax()
            peak_2y = round(float(df["High"].max()), 2)
            prior_slice = df.loc[:peak_idx]
            low_prior = round(float(prior_slice["Low"].min()), 2) if not prior_slice.empty else round(float(df["Low"].min()), 2)
            close_now = float(df["Close"].iloc[-1])
            runup_pct = round(((peak_2y - low_prior) / low_prior) * 100.0, 1) if low_prior > 0 else 0.0
            dd_pct = round(((close_now - peak_2y) / peak_2y) * 100.0, 1) if peak_2y > 0 else 0.0
            if runup_pct >= 100.0 and item.get("tt_status") == "FAIL":
                if dd_pct <= -50.0:
                    r5080 = "진행중 (-50% 도달)"
                elif dd_pct <= -15.0:
                    r5080 = "고위험 (50/80 경보)"
                elif dd_pct <= -10.0:
                    r5080 = "초기 이탈 관찰"
                else:
                    r5080 = "정상"
            else:
                r5080 = "정상"
            item["peak_2y"] = peak_2y
            item["low_prior_2y"] = low_prior
            item["prior_runup_pct"] = runup_pct
            item["drawdown_from_peak_pct"] = dd_pct
            item["rule_50_80_status"] = r5080

        fund_input = {}
        if t in fund_cache:
            info, q_eps, q_sales, ann_e, ann_r = fund_cache[t]
            if info.get("sector") and item.get("sector") in (None, "", "Unknown"):
                item["sector"] = info["sector"]
            if info.get("trailingPE"):
                item["pe"] = round(float(info["trailingPE"]), 1)
            if info.get("returnOnEquity") is not None:
                item["roe"] = round(float(info["returnOnEquity"]) * 100.0, 1)
            fund_input = {
                "quarterly_eps": q_eps if len(q_eps) >= 5 else None,
                "quarterly_sales": q_sales if len(q_sales) >= 5 else None,
                "eps_growth_yoy": round(float(info["earningsGrowth"]) * 100.0, 1) if info.get("earningsGrowth") is not None else ann_e,
                "sales_growth_yoy": round(float(info["revenueGrowth"]) * 100.0, 1) if info.get("revenueGrowth") is not None else ann_r,
            }

        if item["tt_status"] == "PASS":
            fund_input.update(earnings_fields(t, earnings_calendar, now_utc.date()))
        fund_res = analyze_fundamentals(fund_input)
        eg = fund_res.get("eps_growth_yoy")
        sg = fund_res.get("sales_growth_yoy")
        eyoy = fund_res.get("eps_yoy_history") or []
        consec_3q = len([v for v in eyoy[-3:] if isinstance(v, (int, float)) and v >= 15.0]) >= 3
        if consec_3q and isinstance(sg, (int, float)) and sg >= 15.0:
            fund_res["sepa_fund_badge"] = "합격 (3분기↑ 15%+)"
        elif isinstance(eg, (int, float)) and isinstance(sg, (int, float)) and eg >= 15.0 and sg >= 15.0:
            fund_res["sepa_fund_badge"] = "합격 (15%+)"
        elif (isinstance(eg, (int, float)) and eg >= 15.0) or (isinstance(sg, (int, float)) and sg >= 15.0):
            fund_res["sepa_fund_badge"] = "부분충족"
        elif isinstance(eg, (int, float)) or isinstance(sg, (int, float)):
            fund_res["sepa_fund_badge"] = "미달"
        else:
            fund_res["sepa_fund_badge"] = "미수집"
        # True when the latest EPS growth rests on a derived (annual - 9 months) quarter
        q_fin = ((fund_cache[t][4] or {}).get("quarterly") or {}) if t in fund_cache else {}
        rep = [i for i, v in enumerate(q_fin.get("eps") or []) if v is not None]
        est = {l for l, e in zip(q_fin.get("labels") or [], q_fin.get("epsEstimated") or []) if e}
        if rep:
            last_lbl = q_fin["labels"][rep[-1]]
            prev_lbl = f"{last_lbl[:4]}{int(last_lbl[4:]) - 1:02d}"
            fund_res["eps_is_estimated"] = last_lbl in est or prev_lbl in est
        item["fundamentals"] = fund_res

        if df is not None and not df.empty:
            tail_df = df.tail(252)
            item["dates"] = [d.strftime("%Y-%m-%d") for d in tail_df.index]
            item["prices"] = [round(float(x), 2) for x in tail_df["Close"].tolist()]

    # The session the prices belong to, not the day this job happened to run.
    trade_date = market_trade_date or expected_us_day
    eligible_tickers = {rec["ticker"] for rec in uni["eligible"] if isinstance(rec, dict) and rec.get("ticker")}
    try:
        breadth_history = build_breadth_history(ohlcv_map, spy_df, eligible_tickers, sp500_set, NDX100_SET, analyzed_stocks, regime, trade_date)
    except Exception as _bh_err:
        print(f"[WARN] build_breadth_history failed (continuing pipeline): {_bh_err}")
        breadth_history = [{"date": trade_date, "b50": regime.get("pct_above_50_sma"), "b200": regime.get("pct_above_200_sma"), "leader_pct": regime.get("leader_tt_pass_pct")}]
    try:
        sector_trail = build_sector_trail(ohlcv_map, spy_df, analyzed_stocks, trade_date, cfg_rs)
    except Exception as _tr_err:
        print(f"[WARN] build_sector_trail failed (continuing pipeline): {_tr_err}")
        sector_trail = None
    spy_valid = spy_df is not None and not spy_df.empty
    regime_confirmed = spy_fresh and qqq_fresh and spy_suff and qqq_suff and (regime.get("status") == "OK")
    index_fresh = regime_confirmed
    index_reason = spy_reason or qqq_reason or spy_suff_reason or qqq_suff_reason or (
        "" if regime.get("status") == "OK" else f"시장 상태 미확정({regime.get('status')})"
    )
    # Half a session's prices would miss breakouts for good, so the day stays unevaluated until a later run has them.
    late_count = count_late_stocks(uni["eligible"], ohlcv_map, market_trade_date)
    if index_fresh and late_count > len(uni["eligible"]) * MAX_LATE_SHARE:
        index_fresh = False
        index_reason = f"{market_trade_date} 종가가 아직 안 들어온 종목이 {len(uni['eligible']):,}개 중 {late_count:,}개라 신규 포착을 다음 수집으로 미룸"
        print(f"      [WARN] {index_reason}")
    allow_new_signals = index_fresh
    if not allow_new_signals:
        print(f"[WARN] 시장 지수(SPY/QQQ) 최신성·충분성 검증 실패({index_reason}, 기대 완료일={expected_us_day}) — 신규 포착 중단")

    regime_history = build_regime_history(
        spy_df, qqq_df, breadth_history, regime.get("regime"), market_trade_date,
        expected_completed_day=expected_us_day, current_confirmed=regime_confirmed,
    )
    prior_reg, prior_reg_dt = compute_prior_regime(regime_history, market_trade_date)
    regime_for_tracker = {
        **regime,
        "prior_regime": prior_reg,
        "prior_regime_date": prior_reg_dt,
        "regime_history": regime_history,
    }

    tracker_path = os.path.join("data", "signal_tracker.json")
    signal_tracker_payload = execute_tracker_update_safe(
        tracker_path=tracker_path,
        out_json=out_json,
        analyzed_stocks=analyzed_stocks,
        ohlcv_map=ohlcv_map,
        regime_for_tracker=regime_for_tracker,
        market_trade_date=market_trade_date,
        spy_valid=spy_valid,
        index_fresh=index_fresh,
        index_reason=index_reason,
        now_utc=now_utc,
        expected_us_day=expected_us_day,
        analyze_missed=lambda day, day_regime: analyze_session(
            day, raw_records, ohlcv_map, day_regime, deals, {x["ticker"]: x for x in analyzed_stocks}),
    )

    payload = {
        "breadth_history": breadth_history,
        "sector_trail": sector_trail,
        "signal_tracker": signal_tracker_payload,
        "schema_version": "2.0.0",
        "trade_date": trade_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_policy": DATA_POLICY,
        "market_regime": regime,
        "universe_stats": {
            "total_scanned": len(tickers),
            "eligible_count": len(uni["eligible"]),
            "excluded_count": len(uni["excluded"]) + len(uni["errors"]),
            "late_count": late_count,
            "sp500_total": len(sp500_set) if sp500_set else 500,
            "ndx100_total": len(NDX100_SET),
        },
        "spy_dates": [d.strftime("%Y-%m-%d") for d in spy_df.tail(400).index] if (spy_df is not None and not spy_df.empty) else [],
        "spy_prices": [round(float(x), 2) for x in spy_df.tail(400)["Close"].tolist()] if (spy_df is not None and not spy_df.empty) else [],
        "qqq_dates": [d.strftime("%Y-%m-%d") for d in qqq_df.tail(400).index] if (qqq_df is not None and not qqq_df.empty) else [],
        "qqq_prices": [round(float(x), 2) for x in qqq_df.tail(400)["Close"].tolist()] if (qqq_df is not None and not qqq_df.empty) else [],
        "stocks": analyzed_stocks,
        "excluded": uni["excluded"] + uni["errors"],
    }

    print("[4/4] JSON / CSV / Excel 저장 중...")
    conn = init_db()
    save_snapshot(conn, trade_date, source_label, "2.0.0", {"regime": regime["regime"], "count": len(analyzed_stocks)})
    export_json(payload, out_json)
    # Also copy JSON to parent folder if investment_dashboard_v2.html lives there
    parent_json = os.path.join("..", out_json)
    if os.path.exists(os.path.join("..", "investment_dashboard_v2.html")):
        export_json(payload, parent_json)
    # Export static 10Y history & financials JSONs for GitHub Pages (works without .bat!)
    os.makedirs("data/history", exist_ok=True)
    os.makedirs("data/financials", exist_ok=True)
    # Remove any legacy non-prefixed files (e.g., Windows-reserved CON.json)
    for _d in ("data/history", "data/financials"):
        for _fn in os.listdir(_d):
            if _fn.endswith(".json") and not _fn.startswith("t_"):
                try:
                    os.remove(os.path.join(_d, _fn))
                except Exception:
                    pass
    gh_targets = list(dict.fromkeys(["SPY", "QQQ"] + [x["ticker"] for x in analyzed_stocks if x.get("tt_status") == "PASS" or x.get("in_ndx100")]))
    if gh_targets:
        print(f"      GitHub Pages용 정적 10년 차트/실적 파일 생성 중 ({len(gh_targets)}개 주요 종목)...")
        swing_by_sym = {}
        pivot_by_sym = {x["ticker"]: x.get("pivot") or x.get("price") for x in analyzed_stocks}
        spy_10y = yf.Ticker("SPY").history(period="10y", interval="1d", auto_adjust=True)
        if spy_10y is not None and not spy_10y.empty:
            spy_10y = top_up_history(spy_10y.dropna(subset=["Close"]), spy_df)
        spy_map_10y = close_by_date(spy_10y)
        for i in range(0, len(gh_targets), 50):
            chunk = gh_targets[i : i + 50]
            try:
                h10_map = fetch_yfinance_ohlcv_batch(chunk, period="10y")
                for sym in chunk:
                    hdf = h10_map.get(sym)
                    if hdf is None or hdf.empty:
                        continue
                    hdf = top_up_history(hdf.dropna(subset=["Open", "High", "Low", "Close"]), ohlcv_map.get(sym))
                    hdf = hdf[hdf.index.strftime("%Y-%m-%d") <= market_trade_date]  # a run during market hours also gets today's unfinished bar
                    if hdf.empty:
                        continue
                    dts = [d.strftime("%Y-%m-%d") for d in hdf.index]
                    candles = [
                        {
                            "time": dt,
                            "open": round(float(r["Open"]), 2),
                            "high": round(float(r["High"]), 2),
                            "low": round(float(r["Low"]), 2),
                            "close": round(float(r["Close"]), 2),
                            "volume": int(r["Volume"]) if r["Volume"] == r["Volume"] else 0,
                        }
                        for dt, (_, r) in zip(dts, hdf.iterrows())
                    ]
                    sp_list = [spy_map_10y.get(dt) for dt in dts]
                    # allow_nan=False: browsers cannot read NaN, so a bad value must never replace a good file
                    text = json.dumps({"ticker": sym, "dates": dts, "prices": [c["close"] for c in candles], "candles": candles, "spy_prices": sp_list}, separators=(",", ":"), allow_nan=False)
                    with open(f"data/history/t_{sym}.json", "w", encoding="utf-8") as hf:
                        hf.write(text)
                    if sym in pivot_by_sym:
                        try:
                            swing_by_sym[sym] = assess_swing_vcp(candles, pivot_by_sym[sym])
                        except Exception as swing_err:
                            print(f"[WARN] 차트 VCP 판정 실패 {sym}: {swing_err}")
            except Exception as hist_err:
                print(f"[WARN] 차트 파일 저장 실패 ({chunk[0]}~{chunk[-1]}): {hist_err}")
        # Chart verdict, computed from the very candles saved for the chart. Lists and scores use it, the tracker does not.
        for x in analyzed_stocks:
            if swing_by_sym.get(x["ticker"]):
                x["swing_vcp"] = swing_by_sym[x["ticker"]]
                x.update(chart_view(x, ohlcv_map.get(x["ticker"]), regime["regime"], cfg_entry))
        print(f"      차트 VCP 판정 저장 {sum(1 for v in swing_by_sym.values() if v)}개")
        # After the chart verdict, because the signals keep it as a tag. A failure here leaves the tracker as it was.
        if signal_tracker_payload.get("update_status") != "FAILED" and spy_valid:
            try:
                enriched = enrich_tracker(copy.deepcopy(signal_tracker_payload), analyzed_stocks, spy_df)
                _atomic_write_json(tracker_path, enriched)
                payload["signal_tracker"] = enriched
                print(f"      신호 성적표: 전체 {enriched['scorecard']['all']}")
            except Exception as sc_err:
                print(f"[WARN] 신호 성적표 계산 실패(기존 추적 기록 유지): {sc_err}")
        export_json(payload, out_json)
        if os.path.exists(os.path.join("..", "investment_dashboard_v2.html")):
            export_json(payload, parent_json)
        # Also save financials JSON + company profile from fund_cache where available
        analyzed_by_sym = {x["ticker"]: x for x in analyzed_stocks}

        # Stocks that dropped out of the trend list keep an old file that the app still opens: refresh those too.
        def _is_outdated(sym):
            path = f"data/financials/t_{sym}.json"
            if not os.path.exists(path):
                return False
            try:
                with open(path, encoding="utf-8") as of:
                    return financials_need_refresh(json.load(of), datetime.now(timezone.utc).date())
            except (OSError, ValueError):
                return True

        def _refetch(sym):
            time.sleep(0.15)
            try:
                payload = _fetch_sec_financials(analyzed_by_sym[sym].get("cik"))[2]
                if payload:
                    payload["ticker"] = sym
                return sym, payload
            except Exception:
                return sym, None

        fin_payloads = {sym: fund_cache[sym][4] for sym in gh_targets if sym in fund_cache}
        outdated = [sym for sym in analyzed_by_sym if not fin_payloads.get(sym) and _is_outdated(sym)]
        if outdated:
            with ThreadPoolExecutor(max_workers=2) as ex:
                refreshed = {sym: p for sym, p in ex.map(_refetch, outdated) if p}
            fin_payloads.update(refreshed)
            print(f"      오래된 실적 파일 {len(outdated)}개 중 {len(refreshed)}개 갱신")
        for sym, fin_payload in fin_payloads.items():
            if fin_payload and (fin_payload.get("quarterly", {}).get("labels") or fin_payload.get("annual", {}).get("labels")):
                st_info = analyzed_by_sym.get(sym, {})
                prof = fin_payload.get("profile") or {}
                prof.setdefault("name", st_info.get("name", sym))
                prof.setdefault("sector", st_info.get("sector", ""))
                prof.setdefault("industry", st_info.get("industry", ""))
                prof.setdefault("market_cap_b", st_info.get("market_cap_b"))
                prof.setdefault("cik", st_info.get("cik", ""))
                fin_payload["profile"] = prof
                with open(f"data/financials/t_{sym}.json", "w", encoding="utf-8") as ff:
                    json.dump(fin_payload, ff, separators=(",", ":"))

    export_csv(analyzed_stocks, "sepa_candidates.csv")
    export_excel(payload, "sepa_report_v2.xlsx")
    return payload


if __name__ == "__main__":
    res = run_sepa_pipeline()
    print(f"SEPA V2.0 Pipeline Complete: {len(res['stocks'])} eligible stocks, Regime={res['market_regime']['regime']}")
