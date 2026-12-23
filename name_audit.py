"""Research only: which liquid tickers the name filter drops, with the SEC industry code and Nasdaq's sector for each."""
import json, pickle, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import run_pipeline as rp
from universe import NON_COMMON_KEYWORDS

O = pickle.load(open("ohlcv_cache.pkl", "rb"))["ohlcv_map"]
meta = rp.fetch_sec_all_us_universe()
nas = rp.fetch_nasdaq_sector_map()
hit = lambda n: any(re.search(rf"\b{k}\b", n.upper()) for k in NON_COMMON_KEYWORDS)


def sic(cik):
    for k in range(4):
        try:
            time.sleep(0.35)
            q = urllib.request.Request(f"https://data.sec.gov/submissions/CIK{cik}.json", headers={"User-Agent": "SEPA-Dashboard-V2/2.0 (research@example.com)"})
            j = json.loads(urllib.request.urlopen(q, timeout=20).read())
            forms = set(j["filings"]["recent"]["form"])
            return j.get("sic"), j.get("sicDescription"), j.get("entityType"), "10-K" in forms or "20-F" in forms, "N-CSR" in forms or "NPORT-P" in forms
        except Exception:
            time.sleep(2 * k + 1)
    return None


ever = []
for t, m in meta.items():
    d = O.get(t)
    if d is None or len(d) < 60:
        continue
    dv = (d["Close"] * d["Volume"]).rolling(50).mean()
    if ((dv >= 10e6) & (d["Close"] >= 15)).any():
        ever.append((t, bool(dv.iloc[-1] >= 10e6 and d["Close"].iloc[-1] >= 15)))
print("[AUD] known", len(meta), "with prices", sum(t in O for t in meta), "ever liquid", len(ever), "name-dropped", sum(hit(meta[t]["name"]) for t, _ in ever), "without prices and name-dropped", sum(t not in O and hit(m["name"]) for t, m in meta.items()), flush=True)
with ThreadPoolExecutor(3) as ex:
    S = dict(zip([t for t, _ in ever], ex.map(lambda x: sic(meta[x[0]]["cik"]), ever)))
for t, now in ever:
    h, s = hit(meta[t]["name"]), S[t]
    if h or s is None or s[0] in (None, "", "6221", "6726", "6199", "6770") or s[4]:
        print("[AUDR]", json.dumps([t, meta[t]["name"], h, now, s, nas.get(t)]))
