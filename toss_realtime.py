"""Independent Read-Only Toss Securities Open API Client for SEPA V2.0.

- Strictly read-only: only uses OAuth2 token + GET /api/v1/prices (no order/account calls).
- Never modifies or replaces confirmed daily batch data (yfinance/SEC).
- Gracefully degrades when unconfigured, rate-limited (429), or unreachable.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

TOSS_BASE_URL = os.environ.get("TOSS_BASE_URL", "https://openapi.tossinvest.com").rstrip("/")
TOKEN_PATH = "/oauth2/token"
PRICES_PATH = "/api/v1/prices"
CANDLES_PATH = "/api/v1/candles"

CACHE_TTL_SEC = 5.0
MIN_REQ_INTERVAL_SEC = 0.15  # <= ~6.6 req/s (well under 10/s MARKET_DATA limit)
HTTP_TIMEOUT_SEC = 8.0

_lock = threading.Lock()
_token_cache: Dict[str, Any] = {"access_token": None, "expires_at": 0.0}
_quote_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_candle_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
CANDLE_CACHE_TTL_SEC = 20.0
_last_req_ts: float = 0.0


def _load_env_file() -> Dict[str, str]:
    """Load key=value pairs from local .env or toss_keys.json if present."""
    found: Dict[str, str] = {}
    base_dir = os.path.dirname(os.path.abspath(__file__))
    env_candidates = [
        os.path.join(base_dir, ".env"),
        os.path.join(os.getcwd(), ".env"),
    ]
    for p in env_candidates:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if k and v:
                            found[k] = v
                break
            except Exception:
                pass
    json_p = os.path.join(base_dir, "toss_keys.json")
    if os.path.exists(json_p):
        try:
            with open(json_p, "r", encoding="utf-8") as jf:
                data = json.load(jf)
            if isinstance(data, dict):
                for k in ("TOSS_CLIENT_ID", "TOSS_CLIENT_SECRET"):
                    if data.get(k):
                        found[k] = str(data[k]).strip()
        except Exception:
            pass
    return found


def _get_credentials() -> Tuple[str, str]:
    file_env = _load_env_file()
    cid = (os.environ.get("TOSS_CLIENT_ID") or file_env.get("TOSS_CLIENT_ID") or "").strip()
    csec = (os.environ.get("TOSS_CLIENT_SECRET") or file_env.get("TOSS_CLIENT_SECRET") or "").strip()
    if cid == "your_client_id_here":
        cid = ""
    if csec == "your_client_secret_here":
        csec = ""
    return cid, csec


def get_us_market_session(now_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """Classify current US equity trading session in Eastern Time (DST-aware)."""
    dt_utc = now_utc or datetime.now(timezone.utc)
    et = dt_utc.astimezone(ZoneInfo("America/New_York"))
    kst = dt_utc.astimezone(ZoneInfo("Asia/Seoul"))
    wd = et.weekday()  # 0=Mon .. 6=Sun
    hhmm = et.hour * 60 + et.minute

    if wd >= 5:
        session = "CLOSED"
        label = "주말 휴장"
        is_ext = True
    elif 9 * 60 + 30 <= hhmm < 16 * 60:
        session = "REGULAR"
        label = "정규장"
        is_ext = False
    elif 4 * 60 <= hhmm < 9 * 60 + 30:
        session = "PRE"
        label = "프리마켓 (장외 잠정)"
        is_ext = True
    elif 16 * 60 <= hhmm < 20 * 60:
        session = "AFTER"
        label = "애프터마켓 (장외 잠정)"
        is_ext = True
    else:
        session = "DAY"
        label = "데이마켓 (장외 잠정)"
        is_ext = True

    if session == "REGULAR":
        et_elapsed_min = max(0, hhmm - (9 * 60 + 30))
        market_progress = round(min(1.0, max(15, et_elapsed_min) / 390.0), 4)
    elif session == "AFTER" or (session == "CLOSED" and (wd >= 5 or hhmm >= 20 * 60)):
        et_elapsed_min = 390
        market_progress = 1.0
    else:
        et_elapsed_min = 0
        market_progress = 0.0

    return {
        "session": session,
        "session_label": label,
        "is_extended_hours": is_ext,
        "et_elapsed_min": et_elapsed_min,
        "market_progress": market_progress,
        "kst_time": kst.strftime("%Y-%m-%d %H:%M:%S"),
        "et_time": et.strftime("%Y-%m-%d %H:%M"),
    }


def _throttle() -> None:
    global _last_req_ts
    now = time.monotonic()
    wait = MIN_REQ_INTERVAL_SEC - (now - _last_req_ts)
    if wait > 0:
        time.sleep(wait)
    _last_req_ts = time.monotonic()


def _fetch_access_token(force_refresh: bool = False) -> Optional[str]:
    cid, csec = _get_credentials()
    if not cid or not csec:
        return None

    with _lock:
        now = time.time()
        if not force_refresh and _token_cache["access_token"] and now < (_token_cache["expires_at"] - 60.0):
            return _token_cache["access_token"]

        _throttle()
        body = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "client_id": cid,
            "client_secret": csec,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{TOSS_BASE_URL}{TOKEN_PATH}",
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tok = data.get("access_token")
            exp = float(data.get("expires_in") or 3600)
            if tok:
                _token_cache["access_token"] = tok
                _token_cache["expires_at"] = time.time() + exp
                return tok
        except Exception:
            _token_cache["access_token"] = None
            _token_cache["expires_at"] = 0.0
            return None
    return None


def _parse_quote_item(raw: Dict[str, Any], sess_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    sym = (raw.get("symbol") or raw.get("ticker") or raw.get("code") or "").strip().upper()
    if not sym:
        return None

    def _num(*keys) -> Optional[float]:
        for k in keys:
            v = raw.get(k)
            if v is not None and v != "":
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return None

    price = _num("lastPrice", "price", "currentPrice", "closePrice", "close", "last", "tradePrice")
    if price is None or price <= 0:
        return None

    prev_close = _num("previousClosePrice", "basePrice", "prevClose", "previousClose", "base")
    change_pct = _num("currentChangePercent", "closeChangePercent", "changeRate", "changePct", "fluctuationRate")
    if change_pct is None and prev_close and prev_close > 0:
        change_pct = round(((price - prev_close) / prev_close) * 100.0, 2)

    vol = _num("volume", "accumulatedVolume", "accVolume", "tradeVolume", "tradingVolume", "accTradeVolume")

    return {
        "ticker": sym,
        "price": round(price, 4) if price < 10 else round(price, 2),
        "prev_close": round(prev_close, 2) if prev_close else None,
        "change_pct": round(change_pct, 2) if change_pct is not None else None,
        "volume": int(vol) if vol is not None else None,
        "currency": raw.get("currency") or "USD",
        "session": sess_info["session"],
        "session_label": sess_info["session_label"],
        "is_extended_hours": sess_info["is_extended_hours"],
        "is_provisional": True,
        "updated_at": sess_info["kst_time"],
        "source": "tossinvest_openapi",
    }


def _extract_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for k in ("result", "data", "prices", "items", "list"):
            val = payload.get(k)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
            if isinstance(val, dict):
                if "symbol" in val or "price" in val or "currentPrice" in val:
                    return [val]
                out = []
                for sym_k, item_v in val.items():
                    if isinstance(item_v, dict):
                        cp = dict(item_v)
                        cp.setdefault("symbol", sym_k)
                        out.append(cp)
                if out:
                    return out
    return []



def _fetch_candle_vol_and_prev(sym: str, token: str) -> Dict[str, Any]:
    """Fetch 2 latest daily candles to get live today volume & previous close when /prices omits them."""
    now = time.time()
    cached = _candle_cache.get(sym)
    if cached and (now - cached[0]) < CANDLE_CACHE_TTL_SEC:
        return cached[1]
    _throttle()
    q = urllib.parse.urlencode({"symbol": sym, "interval": "1d", "count": "2", "adjusted": "true"})
    req = urllib.request.Request(
        f"{TOSS_BASE_URL}{CANDLES_PATH}?{q}",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method="GET",
    )
    out: Dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
            c_json = json.loads(resp.read().decode("utf-8"))
        candles = (c_json.get("result") or {}).get("candles") if isinstance(c_json, dict) else None
        if isinstance(candles, list) and candles:
            # Candles may be newest-first or oldest-first; sort by timestamp ascending
            candles_sorted = sorted(candles, key=lambda x: str(x.get("timestamp") or ""))
            latest = candles_sorted[-1]
            if latest.get("volume") is not None:
                try:
                    out["volume"] = int(float(latest["volume"]))
                except (TypeError, ValueError):
                    pass
            if len(candles_sorted) >= 2 and candles_sorted[-2].get("closePrice") is not None:
                try:
                    out["prev_close"] = float(candles_sorted[-2]["closePrice"])
                except (TypeError, ValueError):
                    pass
        _candle_cache[sym] = (time.time(), out)
    except Exception:
        pass
    return out

def get_realtime_status() -> Dict[str, Any]:
    cid, csec = _get_credentials()
    sess = get_us_market_session()
    return {
        "configured": bool(cid and csec),
        "provider": "tossinvest",
        "read_only": True,
        "session": sess["session"],
        "session_label": sess["session_label"],
        "is_extended_hours": sess["is_extended_hours"],
        "et_elapsed_min": sess["et_elapsed_min"],
        "market_progress": sess["market_progress"],
        "kst_time": sess["kst_time"],
    }


def get_realtime_quotes(tickers: List[str]) -> Dict[str, Any]:
    """Fetch real-time quotes for up to 200 US symbols with caching & graceful fallback."""
    clean = []
    seen = set()
    for t in tickers:
        s = (t or "").strip().upper()
        if s and s not in seen:
            seen.add(s)
            clean.append(s)
    clean = clean[:200]

    sess = get_us_market_session()
    cid, csec = _get_credentials()
    if not cid or not csec:
        return {
            "status": "unconfigured",
            "configured": False,
            "quotes": {},
            "session": sess["session"],
            "session_label": sess["session_label"],
            "message": "토스증권 API 키 미설정 (.env 파일에 TOSS_CLIENT_ID / TOSS_CLIENT_SECRET 입력 필요)",
        }

    if not clean:
        return {"status": "ok", "configured": True, "quotes": {}, **sess}

    now = time.time()
    quotes: Dict[str, Any] = {}
    to_fetch: List[str] = []
    for sym in clean:
        cached = _quote_cache.get(sym)
        if cached and (now - cached[0]) < CACHE_TTL_SEC:
            quotes[sym] = cached[1]
        else:
            to_fetch.append(sym)

    if not to_fetch:
        return {"status": "ok", "configured": True, "cached": True, "quotes": quotes, **sess}

    token = _fetch_access_token(force_refresh=False)
    if not token:
        return {
            "status": "auth_error",
            "configured": True,
            "quotes": quotes,
            "message": "토스증권 OAuth 토큰 발급 실패 (키 또는 허용 IP 설정을 확인하세요)",
            **sess,
        }

    for attempt in range(2):
        _throttle()
        query = urllib.parse.urlencode({"symbols": ",".join(to_fetch)})
        req = urllib.request.Request(
            f"{TOSS_BASE_URL}{PRICES_PATH}?{query}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                raw_json = json.loads(resp.read().decode("utf-8"))
            items = _extract_items(raw_json)
            fetched_now = time.time()
            enrich_count = 0
            for item in items:
                parsed = _parse_quote_item(item, sess)
                if parsed:
                    if (parsed["volume"] is None or parsed["prev_close"] is None) and enrich_count < 25:
                        extra = _fetch_candle_vol_and_prev(parsed["ticker"], token)
                        if parsed["volume"] is None and extra.get("volume") is not None:
                            parsed["volume"] = extra["volume"]
                        if parsed["prev_close"] is None and extra.get("prev_close"):
                            pc = extra["prev_close"]
                            parsed["prev_close"] = round(pc, 2)
                            if parsed["change_pct"] is None and pc > 0:
                                parsed["change_pct"] = round(((parsed["price"] - pc) / pc) * 100.0, 2)
                        enrich_count += 1
                    _quote_cache[parsed["ticker"]] = (fetched_now, parsed)
                    quotes[parsed["ticker"]] = parsed
            return {"status": "ok", "configured": True, "cached": False, "quotes": quotes, **sess}
        except urllib.error.HTTPError as he:
            if he.code == 401 and attempt == 0:
                token = _fetch_access_token(force_refresh=True)
                if token:
                    continue
                return {"status": "auth_error", "configured": True, "quotes": quotes, "message": "인증 만료(401)", **sess}
            if he.code == 429:
                retry_after = float(he.headers.get("Retry-After") or 1.0)
                if attempt == 0 and retry_after <= 3.0:
                    time.sleep(retry_after)
                    continue
                return {"status": "rate_limited", "configured": True, "quotes": quotes, "message": "API 호출 한도 초과(429)", **sess}
            return {"status": "unavailable", "configured": True, "quotes": quotes, "message": f"HTTP {he.code}", **sess}
        except Exception as exc:
            return {"status": "unavailable", "configured": True, "quotes": quotes, "message": str(exc), **sess}

    return {"status": "unavailable", "configured": True, "quotes": quotes, **sess}
