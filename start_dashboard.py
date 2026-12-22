"""One-Click Local Server, Auto-Updater & On-Demand OHLCV + Financials API for SEPA V2.0."""

import functools
import http.server
import json
import os
import re
import sys

if "--bg" in sys.argv or sys.stdout is None or sys.stderr is None:
    try:
        _log_f = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sepa_server.log"), "a", encoding="utf-8")
        sys.stdout = _log_f
        sys.stderr = _log_f
    except Exception:
        pass
import socket
import socketserver
import threading
import time
import pickle
import urllib.parse
import sys
import webbrowser

try:
    import yfinance as yf
except ImportError:
    yf = None

from run_pipeline import run_sepa_pipeline
from sec_quarters import fiscal_year_key, quarter_key
try:
    from toss_realtime import get_realtime_quotes, get_realtime_status
except Exception:
    get_realtime_quotes = None
    get_realtime_status = None

PORT = 8765
_AVG_VOL_50_CACHE = {"mtime": None, "map": {}}


def _get_avg_vol_50_map():
    cache_path = "ohlcv_cache.pkl"
    if not os.path.exists(cache_path):
        return {}
    try:
        mtime = os.path.getmtime(cache_path)
        if _AVG_VOL_50_CACHE["mtime"] == mtime and _AVG_VOL_50_CACHE["map"]:
            return _AVG_VOL_50_CACHE["map"]
        with open(cache_path, "rb") as cf:
            cmap = pickle.load(cf).get("ohlcv_map", {})
        vol_map = {}
        for sym, df in cmap.items():
            try:
                if df is not None and len(df) >= 51:
                    av = float(df["Volume"].iloc[-51:-1].mean())
                    if av > 0:
                        vol_map[str(sym).upper()] = int(round(av))
                elif df is not None and len(df) >= 20:
                    av = float(df["Volume"].mean())
                    if av > 0:
                        vol_map[str(sym).upper()] = int(round(av))
            except Exception:
                pass
        _AVG_VOL_50_CACHE["mtime"] = mtime
        _AVG_VOL_50_CACHE["map"] = vol_map
        return vol_map
    except Exception:
        return {}
ALLOWED_PERIODS = {"1y", "2y", "5y", "10y", "max"}
TICKER_RE = re.compile(r"[A-Z0-9][A-Z0-9.^=-]{0,14}")

# Only what the dashboard page needs. Everything else (.env, toss_keys.json, .git, logs, source) returns 404.
PUBLIC_FILES = {
    "/index.html", "/investment_dashboard_v2.html", "/manifest.webmanifest", "/sepa-icon.svg",
    "/sepa_dashboard_data.json", "/sepa_candidates.csv", "/sepa_report_v2.xlsx",
}
PUBLIC_DATA_RE = re.compile(r"/data/(?:(?:history|financials)/[A-Za-z0-9_.^=-]+\.json|vcp_charts/[A-Za-z0-9_.^=-]+\.png)")


def is_public_path(url_path: str) -> bool:
    path = urllib.parse.unquote(url_path)
    return path in PUBLIC_FILES or PUBLIC_DATA_RE.fullmatch(path) is not None


def _extract_fin_table(stmt, annual: bool = False) -> dict:
    if stmt is None or stmt.empty:
        return {"labels": [], "revenueB": [], "netIncomeB": [], "eps": [], "epsYoY": []}
    # Columns are dates descending; reverse to chronological (oldest -> newest)
    cols = list(reversed(stmt.columns))
    labels, rev_b, ni_b, eps_list = [], [], [], []

    def _find_row(names):
        for n in names:
            if n in stmt.index:
                return stmt.loc[n]
        return None

    r_rev = _find_row(["Total Revenue", "Operating Revenue"])
    r_ni = _find_row(["Net Income", "Net Income Common Stockholders"])
    r_eps = _find_row(["Diluted EPS", "Basic EPS"])

    for col in cols:
        if hasattr(col, "month"):
            key = fiscal_year_key(col.date()) if annual else quarter_key(col.date())
            lbl = key if annual else f"{key[5:]} '{key[2:4]}"  # same naming rule as the SEC data it is merged with
        else:
            lbl = str(col)[:4]
        labels.append(lbl)
        rv = float(r_rev[col]) / 1e9 if (r_rev is not None and col in r_rev and r_rev[col] == r_rev[col]) else None
        nv = float(r_ni[col]) / 1e9 if (r_ni is not None and col in r_ni and r_ni[col] == r_ni[col]) else None
        ev = float(r_eps[col]) if (r_eps is not None and col in r_eps and r_eps[col] == r_eps[col]) else None
        rev_b.append(round(rv, 2) if rv is not None else None)
        ni_b.append(round(nv, 2) if nv is not None else None)
        eps_list.append(round(ev, 2) if ev is not None else None)

    return {"labels": labels, "revenueB": rev_b, "netIncomeB": ni_b, "eps": eps_list}



def _fin_label_sort_key(lbl: str, is_quarterly: bool):
    s = str(lbl or "").strip()
    if s == "TTM":
        return (9999, 99)
    if is_quarterly and s.startswith("Q") and "'" in s:
        try:
            q_part, y_part = s.split("'", 1)
            q_num = int(q_part[1:].strip())
            yr = int(y_part.strip())
            yr_full = 2000 + yr if yr < 100 else yr
            return (yr_full, q_num)
        except Exception:
            pass
    try:
        return (int(s[:4]), 0)
    except Exception:
        return (0, 0)


def _merge_fin_tables(sec_tbl: dict, yf_tbl: dict, is_quarterly: bool) -> dict:
    sec_tbl = sec_tbl or {}
    yf_tbl = yf_tbl or {}
    merged = {}

    def _ingest(tbl, prefer_existing=True):
        labels = tbl.get("labels") or []
        revs = tbl.get("revenueB") or []
        nis = tbl.get("netIncomeB") or []
        epss = tbl.get("eps") or []
        for i, lbl in enumerate(labels):
            if not lbl:
                continue
            cur = merged.setdefault(lbl, {"revenueB": None, "netIncomeB": None, "eps": None})
            rv = revs[i] if i < len(revs) else None
            nv = nis[i] if i < len(nis) else None
            ev = epss[i] if i < len(epss) else None
            if rv is not None and (not prefer_existing or cur["revenueB"] is None):
                cur["revenueB"] = rv
            if nv is not None and (not prefer_existing or cur["netIncomeB"] is None):
                cur["netIncomeB"] = nv
            if ev is not None and (not prefer_existing or cur["eps"] is None):
                cur["eps"] = ev

    # Prefer SEC EDGAR official values for missing fields/earlier quarters, while keeping YF latest if SEC hasn't filed yet
    _ingest(yf_tbl, prefer_existing=False)
    _ingest(sec_tbl, prefer_existing=False)
    # Wait: if YF has a value and SEC also has a value, SEC XBRL is official 10-Q/10-K GAAP;
    # however YF may have a fresher quarter not yet in static JSON. Above keeps SEC where both exist and YF where SEC is missing!
    estimated = {l for l, e in zip(sec_tbl.get("labels") or [], sec_tbl.get("epsEstimated") or []) if e}
    ordered_labels = sorted(merged.keys(), key=lambda x: _fin_label_sort_key(x, is_quarterly))
    if is_quarterly and len(ordered_labels) > 8:
        ordered_labels = ordered_labels[-8:]
    return {
        "labels": ordered_labels,
        "revenueB": [merged[l]["revenueB"] for l in ordered_labels],
        "netIncomeB": [merged[l]["netIncomeB"] for l in ordered_labels],
        "eps": [merged[l]["eps"] for l in ordered_labels],
        "epsYoY": [],
        "epsEstimated": [l in estimated for l in ordered_labels],
    }

def _compute_quarterly_yoy(labels, vals):
    """Compares each quarter with the SAME quarter one year earlier, matched by label (never by position)."""
    by_key = {_fin_label_sort_key(l, True): v for l, v in zip(labels, vals)}
    out = []
    for lbl, cur in zip(labels, vals):
        yr, q = _fin_label_sort_key(lbl, True)
        prev = by_key.get((yr - 1, q))
        out.append(None if cur is None or not prev else round(((cur - prev) / abs(prev)) * 100.0, 1))
    return out


def _last4_consecutive(labels) -> bool:
    keys = [_fin_label_sort_key(l, True) for l in labels[-4:]]
    idx = [yr * 4 + q for yr, q in keys]
    return len(idx) == 4 and all(b - a == 1 for a, b in zip(idx, idx[1:]))


def _compute_yoy(vals, lag):
    out = []
    for i in range(len(vals)):
        if i < lag or vals[i] is None or vals[i - lag] is None or vals[i - lag] == 0:
            out.append(None)
        else:
            out.append(round(((vals[i] - vals[i - lag]) / abs(vals[i - lag])) * 100.0, 1))
    return out


class SepaHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".webmanifest": "application/manifest+json",
        ".svg": "image/svg+xml",
    }
    def send_head(self):
        """Every static GET/HEAD goes through here, so nothing outside the allowlist is ever opened."""
        path = urllib.parse.urlsplit(self.path).path
        if path == "/":
            path = self.path = "/investment_dashboard_v2.html"
        if not is_public_path(path):
            self.send_error(404, "Not Found")
            return None
        return super().send_head()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/api/history":
            ticker = (qs.get("ticker", [""])[0] or "").strip().upper()
            period = (qs.get("period", ["5y"])[0] or "5y").lower()
            if not TICKER_RE.fullmatch(ticker) or period not in ALLOWED_PERIODS:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "invalid parameters"}')
                return
            try:
                hist, spy = None, None
                if period in ("1y", "2y", "5y") and os.path.exists("ohlcv_cache.pkl"):
                    try:
                        with open("ohlcv_cache.pkl", "rb") as cf:
                            cmap = pickle.load(cf).get("ohlcv_map", {})
                        n_days = 252 if period == "1y" else (504 if period == "2y" else 1260)
                        if ticker in cmap and not cmap[ticker].empty:
                            hist = cmap[ticker].tail(n_days)
                        if "SPY" in cmap and not cmap["SPY"].empty:
                            spy = cmap["SPY"].tail(n_days)
                    except Exception:
                        hist, spy = None, None
                if hist is None or hist.empty:
                    hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
                if spy is None or spy.empty:
                    spy = yf.Ticker("SPY").history(period=period, interval="1d", auto_adjust=True)
                if hist is None or hist.empty:
                    raise ValueError("no data")
                candles = []
                dates, prices = [], []
                for idx, row in hist.iterrows():
                    dt = idx.strftime("%Y-%m-%d")
                    dates.append(dt)
                    c_val = round(float(row["Close"]), 2)
                    prices.append(c_val)
                    candles.append({
                        "time": dt,
                        "open": round(float(row["Open"]), 2),
                        "high": round(float(row["High"]), 2),
                        "low": round(float(row["Low"]), 2),
                        "close": c_val,
                        "volume": int(row["Volume"]) if row["Volume"] == row["Volume"] else 0,
                    })
                spy_map = {d.strftime("%Y-%m-%d"): round(float(x), 2) for d, x in zip(spy.index, spy["Close"])} if (spy is not None and not spy.empty) else {}
                spy_prices = [spy_map.get(dt) for dt in dates]
                payload = json.dumps({"ticker": ticker, "period": period, "dates": dates, "prices": prices, "candles": candles, "spy_prices": spy_prices}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        if parsed.path == "/api/financials":
            ticker = (qs.get("ticker", [""])[0] or "").strip().upper()
            if not TICKER_RE.fullmatch(ticker):
                self.send_response(400)
                self.end_headers()
                return
            try:
                sec_data = None
                for fp in (f"data/financials/t_{ticker}.json", f"data/financials/{ticker}.json"):
                    if os.path.exists(fp):
                        try:
                            with open(fp, "r", encoding="utf-8") as sf:
                                sec_data = json.load(sf)
                            break
                        except Exception:
                            sec_data = None

                yf_ann = {"labels": [], "revenueB": [], "netIncomeB": [], "eps": [], "epsYoY": []}
                yf_qtr = {"labels": [], "revenueB": [], "netIncomeB": [], "eps": [], "epsYoY": []}
                info_sec = None
                try:
                    tk = yf.Ticker(ticker)
                    yf_ann = _extract_fin_table(tk.income_stmt, annual=True)
                    yf_qtr = _extract_fin_table(tk.quarterly_income_stmt)
                    info_sec = (tk.info or {}).get("sector")
                except Exception:
                    if not sec_data:
                        raise

                sec_ann = (sec_data or {}).get("annual") or {}
                sec_qtr = (sec_data or {}).get("quarterly") or {}
                if not info_sec and isinstance(sec_data, dict):
                    info_sec = (sec_data.get("profile") or {}).get("sector") or sec_data.get("sector")

                ann = _merge_fin_tables(sec_ann, yf_ann, is_quarterly=False)
                qtr = _merge_fin_tables(sec_qtr, yf_qtr, is_quarterly=True)

                # Recompute TTM (sum of last 4 quarters) cleanly after SEC+YF merge
                if _last4_consecutive(qtr["labels"]):
                    q_rev4 = qtr["revenueB"][-4:]
                    q_ni4 = qtr["netIncomeB"][-4:]
                    q_eps4 = qtr["eps"][-4:]
                    ttm_rev = round(sum(x for x in q_rev4 if x is not None), 2) if any(x is not None for x in q_rev4) else None
                    ttm_ni = round(sum(x for x in q_ni4 if x is not None), 2) if any(x is not None for x in q_ni4) else None
                    ttm_eps = round(sum(x for x in q_eps4 if x is not None), 2) if sum(1 for x in q_eps4 if x is not None) == 4 else None
                    if "TTM" in ann["labels"]:
                        ti = ann["labels"].index("TTM")
                        if ann["revenueB"][ti] is None: ann["revenueB"][ti] = ttm_rev
                        if ann["netIncomeB"][ti] is None: ann["netIncomeB"][ti] = ttm_ni
                        if ann["eps"][ti] is None: ann["eps"][ti] = ttm_eps
                    else:
                        ann["labels"].append("TTM")
                        ann["revenueB"].append(ttm_rev)
                        ann["netIncomeB"].append(ttm_ni)
                        ann["eps"].append(ttm_eps)
                        ann["epsEstimated"].append(any(qtr["epsEstimated"][-4:]))

                ann["epsYoY"] = _compute_yoy(ann["eps"], 1)
                qtr["epsYoY"] = _compute_quarterly_yoy(qtr["labels"], qtr["eps"])
                src_lbl = "SEC EDGAR + Yahoo Finance" if sec_data else "Yahoo Finance"
                payload = json.dumps({"ticker": ticker, "sector": info_sec, "source": src_lbl, "annual": ann, "quarterly": qtr}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        if parsed.path == "/api/realtime-status":
            if get_realtime_status is None:
                res = {"configured": False, "provider": "tossinvest", "message": "toss_realtime module unavailable"}
            else:
                try:
                    res = get_realtime_status()
                except Exception as exc:
                    res = {"configured": False, "provider": "tossinvest", "message": str(exc)}
            payload = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
            return

        if parsed.path == "/api/realtime-quote":
            raw_syms = qs.get("symbols", [""])[0] or qs.get("ticker", [""])[0] or ""
            syms = [x.strip().upper() for x in raw_syms.split(",") if x.strip()]
            if get_realtime_quotes is None:
                res = {"status": "unavailable", "configured": False, "quotes": {}}
            else:
                try:
                    res = get_realtime_quotes(syms)
                    if isinstance(res, dict) and isinstance(res.get("quotes"), dict) and res["quotes"]:
                        av_map = _get_avg_vol_50_map()
                        for sym_k, q_item in res["quotes"].items():
                            if isinstance(q_item, dict) and q_item.get("avg_vol_50") is None and sym_k in av_map:
                                q_item["avg_vol_50"] = av_map[sym_k]
                except Exception as exc:
                    res = {"status": "unavailable", "configured": True, "quotes": {}, "message": str(exc)}
            payload = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
            return

        super().do_GET()


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main():
    no_browser = ("--no-browser" in sys.argv) or ("--bg" in sys.argv)
    url = f"http://127.0.0.1:{PORT}/investment_dashboard_v2.html"
    if _is_port_in_use(PORT):
        if not no_browser:
            webbrowser.open(url)
        return
    print("=== SEPA V2.0 원클릭 대시보드 런처 ===")
    force_local_pipeline = ("--local-pipeline" in sys.argv) or ("--force-pipeline" in sys.argv)
    if not force_local_pipeline and os.path.exists(".git"):
        try:
            import subprocess
            print("GitHub에서 최신 데이터와 대시보드 파일을 1초 만에 동기화하는 중...")
            subprocess.run(["git", "fetch", "origin", "main"], capture_output=True, text=True, timeout=15)
            # Clear local generated data/ artifacts so origin/main sync never collides (never touches .env)
            subprocess.run(["git", "clean", "-fd", "data/"], capture_output=True, text=True, timeout=10)
            subprocess.run(["git", "checkout", "--", "data/", "sepa_dashboard_data.json", "sepa_candidates.csv", "sepa_report_v2.xlsx"], capture_output=True, text=True, timeout=10)
            r_pull = subprocess.run(
                ["git", "merge", "--no-edit", "origin/main"],
                capture_output=True, text=True, timeout=15
            )
            if r_pull.returncode == 0:
                print("GitHub 최신 동기화 완료!")
            else:
                print(f"[안내] GitHub 동기화 건너뜀(기존 로컬 데이터 사용): {r_pull.stderr.strip()[:120]}")
        except Exception as _pull_err:
            print(f"[안내] GitHub 동기화 건너뜀(기존 로컬 데이터 사용): {_pull_err}")

    json_path = "sepa_dashboard_data.json"
    if force_local_pipeline:
        print("수동 파이프라인 모드(--local-pipeline): 전체 종목 재수집을 실행합니다.")
        run_sepa_pipeline()
    elif os.path.exists(json_path):
        print("최신 데이터 준비 완료 — 재수집 없이 즉시 대시보드를 엽니다.")
    elif no_browser:
        threading.Thread(target=run_sepa_pipeline, daemon=True).start()
    else:
        run_sepa_pipeline()

    serve_dir = os.path.abspath("..") if os.path.exists(os.path.join("..", "investment_dashboard_v2.html")) else os.path.abspath(".")
    handler = functools.partial(SepaHandler, directory=serve_dir)
    url = f"http://127.0.0.1:{PORT}/investment_dashboard_v2.html"

    local_ip = "127.0.0.1"
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        local_ip = sock.getsockname()[0]
        sock.close()
    except Exception:
        pass
    class QuietTCPServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        def handle_error(self, request, client_address):
            import sys
            exc = sys.exc_info()[1]
            if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
                return
            super().handle_error(request, client_address)
    with QuietTCPServer(("0.0.0.0", PORT), handler) as httpd:
        print(f"PC 접속 주소: {url}")
        print(f"핸드폰 접속 주소 (같은 와이파이): http://{local_ip}:{PORT}/investment_dashboard_v2.html")
        print("종료하려면 이 창을 닫거나 Ctrl+C를 누르세요.")
        if not no_browser:
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n서버를 종료합니다.")


if __name__ == "__main__":
    main()
