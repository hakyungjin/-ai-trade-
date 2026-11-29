"""매매 조회 헬퍼: 기간·시장 필터, AI용 메모, 일별 손익."""
from datetime import date, timedelta

import pandas as pd

from app import db

PERIOD_DAYS = {"all": None, "7d": 7, "30d": 30, "90d": 90}


def parse_markets(markets: str) -> list[str]:
    return [m for m in markets.split(",") if m in ("swap", "spot")]


def filtered_trades(period: str = "all", markets: str = "swap,spot") -> pd.DataFrame:
    df = db.load_trades()
    if df.empty:
        return df
    df = df[df["market"].isin(parse_markets(markets))]
    if PERIOD_DAYS.get(period):
        since = (date.today() - timedelta(days=PERIOD_DAYS[period])).isoformat()
        df = df[df["traded_at"] >= since]
    return df


def memo_lines(trades: pd.DataFrame, limit: int = 20) -> list[str]:
    """AI에 보낼 최근 복기 메모 (메모 있는 매매만)."""
    out = []
    for _, r in trades[trades["memo"].fillna("") != ""].head(limit).iterrows():
        r_txt = f"{r['r_multiple']:+.2f}R " if pd.notna(r["r_multiple"]) else ""
        hold = f"보유{int(r['holding_min'])}분 " if pd.notna(r["holding_min"]) else ""
        out.append(f"{r['traded_at'][:10]} {r['symbol']} {r['side']} {r['pnl']:+.2f} {r_txt}{hold}"
                   f"{r['tags']} 원칙{r['rule_followed'] or '-'}: {r['memo']}")
    return out


# ======================= 매매 =======================


def daily_pnl() -> pd.DataFrame:
    t = db.load_trades()
    if t.empty:
        return pd.DataFrame(columns=["date", "count", "pnl"])
    return (t.assign(date=t["traded_at"].str[:10]).groupby("date")
            .agg(count=("id", "count"), pnl=("pnl", "sum")).reset_index())
