"""Where each sector stood four weeks ago, two weeks ago and now (display only, never part of a score)."""

from collections import defaultdict
from datetime import date, timedelta
from typing import Dict, List

from config import RSConfig
from relative_strength import compute_universe_rs

LEADER_RS = 80
WEEKS_BACK = (4, 2)
MIN_INDUSTRY = 15  # one stock moves a smaller group by 7 points or more
UNNAMED = {"", "Unknown", "Miscellaneous"}


def _ranks_as_of(ohlcv_map: Dict, day: str, cfg: RSConfig) -> Dict[str, int]:
    cut = {t: df[df.index.strftime("%Y-%m-%d") <= day] for t, df in ohlcv_map.items() if df is not None and not df.empty}
    return {t: r["system_rs_rank"] for t, r in compute_universe_rs(cut, None, cfg).items()}


def build_sector_trail(ohlcv_map: Dict, spy_df, stocks: List[Dict], trade_date: str, cfg: RSConfig) -> Dict:
    """Share of RS 80+ stocks per sector and industry on three days, over the stocks ranked on all three."""
    sessions = [d for d in spy_df.index.strftime("%Y-%m-%d") if d <= trade_date]
    days = []
    for weeks in WEEKS_BACK:
        target = (date.fromisoformat(trade_date) - timedelta(weeks=weeks)).isoformat()
        days.append(max(d for d in sessions if d <= target))
    ranks = [_ranks_as_of(ohlcv_map, d, cfg) for d in days]
    ranks.append({s["ticker"]: s["system_rs_rank"] for s in stocks if s.get("system_rs_rank") is not None})

    sectors, industries, compared = defaultdict(list), defaultdict(lambda: defaultdict(list)), []
    for s in stocks:
        t, sector = s["ticker"], str(s.get("sector") or "")
        if not all(t in r for r in ranks):
            continue
        compared.append(t)
        if sector in UNNAMED:
            continue
        sectors[sector].append(t)
        industries[sector][str(s.get("industry") or "")].append(t)

    def pct(tickers):
        return [int(100 * sum(r[t] >= LEADER_RS for t in tickers) / len(tickers) + 0.5) for r in ranks]

    rows = []
    for sector, tickers in sectors.items():
        subs = [{"name": i, "count": len(v), "pct": pct(v)} for i, v in industries[sector].items()
                if len(v) >= MIN_INDUSTRY and i not in UNNAMED]
        rows.append({"name": sector, "count": len(tickers), "pct": pct(tickers),
                     "stocks": sorted(([t] + [int(r[t]) for r in ranks] for t in tickers), key=lambda x: (-x[-1], x[0])),
                     "industries": sorted(subs, key=lambda x: -x["pct"][-1])})
    return {
        "dates": days + [trade_date],
        "market_pct": pct(compared) if compared else [],
        "sectors": sorted(rows, key=lambda x: -x["pct"][-1]),
    }
