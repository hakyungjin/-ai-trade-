"""매매 통계 (pandas): 승률, 손익비, R, 낙폭, 그룹별 성과, 빅이벤트 구간."""
from datetime import date, timedelta

import pandas as pd

# ---------- 통계 ----------
HOLDING_BINS = [0, 15, 60, 240, 1440, float("inf")]
HOLDING_LABELS = ["1) 15분 미만", "2) 15분~1시간", "3) 1~4시간", "4) 4시간~1일", "5) 1일 이상"]


def calc_r(entry: float, exit_: float, side: str, stop: float | None) -> float | None:
    """R 배수 = 실제 가격 이동 / 계획 리스크(진입가~손절가). 손절가가 반대편이면 None."""
    if not stop or not entry:
        return None
    risk = (entry - stop) if side == "long" else (stop - entry)
    if risk <= 0:
        return None
    move = (exit_ - entry) if side == "long" else (entry - exit_)
    return round(move / risk, 2)


def _summary(df: pd.DataFrame) -> dict:
    """승률, 평균 손익비, 총 손익, 평균 R, 평균 보유시간."""
    if df.empty:
        return {"trades": 0, "win_rate": 0.0, "payoff_ratio": None, "avg_win": 0.0, "avg_loss": 0.0,
                "total_pnl": 0.0, "avg_r": None, "r_trades": 0, "avg_holding_min": None}
    wins, losses = df[df["pnl"] > 0], df[df["pnl"] < 0]
    avg_win = wins["pnl"].mean() if len(wins) else 0.0
    avg_loss = abs(losses["pnl"].mean()) if len(losses) else 0.0
    r = df["r_multiple"].dropna() if "r_multiple" in df else pd.Series(dtype=float)
    hold = df["holding_min"].dropna() if "holding_min" in df else pd.Series(dtype=float)
    return {
        "trades": len(df),
        "win_rate": round(len(wins) / len(df) * 100, 1),
        "payoff_ratio": round(float(avg_win / avg_loss), 2) if avg_loss else None,  # 평균 이익 / 평균 손실
        "avg_win": round(float(avg_win), 2),
        "avg_loss": round(-float(avg_loss), 2),
        "total_pnl": round(float(df["pnl"].sum()), 2),
        "avg_r": round(float(r.mean()), 2) if len(r) else None,  # 손절가 입력한 매매만
        "r_trades": len(r),
        "avg_holding_min": round(float(hold.median()), 1) if len(hold) else None,  # 중앙값
    }


def _by(df: pd.DataFrame, col: str) -> list[dict]:
    rows = [{"key": str(k), **_summary(g)} for k, g in df.groupby(col, observed=True)]
    return sorted(rows, key=lambda r: r["total_pnl"])


def _risk(df: pd.DataFrame) -> dict:
    """최대 연속 손실, 최대 낙폭(누적 손익 기준)."""
    s = df.sort_values("traded_at")["pnl"]
    streak = best = 0
    for p in s:
        streak = streak + 1 if p < 0 else 0
        best = max(best, streak)
    cum = s.cumsum()
    r = df["r_multiple"].dropna() if "r_multiple" in df else pd.Series(dtype=float)
    return {
        "max_consecutive_losses": best,
        "max_drawdown": round(float((cum - cum.cummax()).min()), 2),
        "total_r": round(float(r.sum()), 2) if len(r) else None,
        "stop_overrun_trades": int((r < -1.2).sum()),  # 계획 손절보다 20% 넘게 더 잃은 매매 = 손절 미준수 의심
    }


def event_dates(events: pd.DataFrame, include_next_day: bool, high_only: bool = False) -> set[str]:
    """이벤트 날짜 집합. 미국 지표는 KST 밤~새벽 발표라 다음날까지 포함하는 옵션."""
    if events.empty:
        return set()
    ev = events[events["importance"] == "상"] if high_only else events
    out = set()
    for d in ev["event_date"]:
        out.add(d)
        if include_next_day:
            out.add((date.fromisoformat(d) + timedelta(days=1)).isoformat())
    return out


def compute_stats(trades: pd.DataFrame, events: pd.DataFrame, include_next_day: bool = True) -> dict:
    if trades.empty:
        return {"overall": _summary(trades)}

    df = trades.copy()
    df["date"] = df["traded_at"].str[:10]
    df["rule_followed"] = df["rule_followed"].fillna("").replace("", "미입력")

    tagged = df.assign(tag=df["tags"].fillna("").str.split()).explode("tag")
    tagged = tagged[tagged["tag"].notna() & (tagged["tag"] != "")]

    df["holding_bucket"] = pd.cut(df["holding_min"].astype(float), HOLDING_BINS, labels=HOLDING_LABELS, right=False)
    held = df.dropna(subset=["holding_bucket"])

    on_event = df["date"].isin(event_dates(events, include_next_day))
    on_high = df["date"].isin(event_dates(events, include_next_day, high_only=True))

    return {
        "overall": {**_summary(df), **_risk(df)},
        "by_tag": _by(tagged, "tag") if not tagged.empty else [],
        "by_side": _by(df, "side"),
        "by_symbol": _by(df, "symbol"),
        "by_rule": _by(df, "rule_followed"),
        "by_holding_time": sorted(_by(held, "holding_bucket"), key=lambda r: r["key"]) if not held.empty else [],
        "event_vs_normal": {
            "window": "이벤트 당일+익일" if include_next_day else "이벤트 당일",
            "event_day": _summary(df[on_event]),
            "high_importance_event_day": _summary(df[on_high]),
            "normal_day": _summary(df[~on_event]),
        },
    }
