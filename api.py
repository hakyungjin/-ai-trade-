"""웹 프론트(React)용 API 서버 (FastAPI).

개발:  uvicorn api:app --reload        (프론트는 frontend/ 에서 npm run dev)
실행:  python api.py                    (frontend/dist 가 있으면 http://localhost:8000 에서 화면까지 제공)
"""
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import ai_analyzer
import db
import exchange
import listener

app = FastAPI(title="OKX 매매일지 API")
app.add_middleware(  # Vite 개발 서버에서 호출 허용
    CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
)
db.init_db()

PERIOD_DAYS = {"all": None, "7d": 7, "30d": 30, "90d": 90}
PERIOD_LABELS = {"all": "전체", "7d": "최근 7일", "30d": "최근 30일", "90d": "최근 90일"}
Period = Literal["all", "7d", "30d", "90d"]


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame → JSON 레코드 (NaN → null)."""
    return json.loads(df.to_json(orient="records", force_ascii=False)) if not df.empty else []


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
@app.get("/api/trades")
def get_trades(period: Period = "all", markets: str = "swap,spot"):
    df = filtered_trades(period, markets)
    return {
        "trades": records(df),
        "summary": {
            "count": int(len(df)),
            "unreviewed": int(df["reviewed_at"].isna().sum()) if not df.empty else 0,
            "total_pnl": round(float(df["pnl"].sum()), 2) if not df.empty else 0.0,
        },
    }


@app.get("/api/trades.csv")
def trades_csv(period: Period = "all", markets: str = "swap,spot"):
    csv = filtered_trades(period, markets).to_csv(index=False).encode("utf-8-sig")
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="trades_{date.today()}.csv"'})


class ImportIn(BaseModel):
    markets: list[Literal["swap", "spot"]] = ["swap", "spot"]


@app.post("/api/trades/import")
def import_trades(body: ImportIn):
    try:
        rows, skipped = exchange.fetch_okx_trades("spot" in body.markets, "swap" in body.markets)
    except (ValueError, PermissionError) as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001  네트워크/거래소 오류
        raise HTTPException(502, f"OKX 조회 실패: {e}") from e
    return {"fetched": len(rows), "inserted": db.insert_trades(rows), "skipped_non_usdt": skipped}


@app.post("/api/trades/dummy")
def add_dummy(n: int = Query(30, ge=1, le=500)):
    return {"inserted": db.insert_trades(exchange.make_dummy_trades(n))}


@app.delete("/api/trades/dummy")
def delete_dummy():
    return {"deleted": db.delete_dummy_trades()}


class ReviewIn(BaseModel):
    tags: list[str] = []
    rule_followed: Literal["O", "X", ""] = ""
    memo: str = Field("", max_length=500)
    stop_price: float | None = None


@app.put("/api/trades/{trade_id}/review")
def save_review(trade_id: int, body: ReviewIn):
    df = db.load_trades()
    row = df[df["id"] == trade_id]
    if row.empty:
        raise HTTPException(404, "매매를 찾을 수 없습니다.")
    t = row.iloc[0]
    stop = body.stop_price or None
    r = ai_analyzer.calc_r(t["entry_price"], t["exit_price"], t["side"], stop)
    if stop and r is None:
        raise HTTPException(400, f"손절가가 진입가({t['entry_price']}) 기준 {t['side']} 반대편이 아닙니다.")
    tags = [x if x.startswith("#") else f"#{x}" for x in (s.strip() for s in body.tags) if x]
    db.save_review(trade_id, " ".join(dict.fromkeys(tags)), body.rule_followed, body.memo.strip(), stop, r)
    return {"id": trade_id, "r_multiple": r}


# ======================= 현재 포지션 =======================
@app.get("/api/positions")
def get_positions(demo: bool = False):
    if demo:
        return exchange.make_demo_positions()
    try:
        return exchange.fetch_positions()
    except (ValueError, PermissionError) as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"OKX 조회 실패: {e}") from e


# ======================= 빅이벤트 =======================
class EventIn(BaseModel):
    event_date: date
    name: str = Field(min_length=1, max_length=200)
    importance: Literal["상", "중", "하"] = "중"
    memo: str = ""


def daily_pnl() -> pd.DataFrame:
    t = db.load_trades()
    if t.empty:
        return pd.DataFrame(columns=["date", "count", "pnl"])
    return (t.assign(date=t["traded_at"].str[:10]).groupby("date")
            .agg(count=("id", "count"), pnl=("pnl", "sum")).reset_index())


@app.get("/api/events")
def get_events():
    ev = db.load_events()
    if ev.empty:
        return {"events": [], "upcoming": []}
    daily = daily_pnl().rename(columns={"date": "event_date", "count": "trade_count", "pnl": "day_pnl"})
    merged = ev.merge(daily, on="event_date", how="left").fillna({"trade_count": 0, "day_pnl": 0.0})
    merged["day_pnl"] = merged["day_pnl"].round(2)
    merged["source"] = merged["source"].fillna("manual")
    today, week = date.today().isoformat(), (date.today() + timedelta(days=7)).isoformat()
    upcoming = merged[(merged["source"] != "auto") & (merged["event_date"] >= today) & (merged["event_date"] <= week)]
    return {"events": records(merged), "upcoming": records(upcoming)}


@app.post("/api/events")
def add_event(body: EventIn):
    db.add_event(body.event_date.isoformat(), body.name.strip(), body.importance, body.memo.strip())
    return {"ok": True}


@app.post("/api/events/sample")
def add_sample_events():
    for ev in exchange.make_sample_events():
        db.add_event(*ev)
    return {"ok": True}


@app.delete("/api/events/{event_id}")
def delete_event(event_id: int):
    db.delete_event(event_id)
    return {"ok": True}


@app.get("/api/daily-pnl")
def get_daily_pnl():
    d = daily_pnl()
    ev_dates = ai_analyzer.event_dates(db.load_events(), include_next_day=False)
    d["is_event"] = d["date"].isin(ev_dates)
    d["pnl"] = d["pnl"].round(2)
    return records(d)


# ======================= 뉴스 리스너 =======================
@app.get("/api/news")
def get_news(levels: str = "상,중", limit: int = Query(100, ge=1, le=500)):
    lv = [x for x in levels.split(",") if x in ("상", "중", "하")]
    return records(db.load_news(limit=limit, importance=lv or None))


@app.post("/api/news/poll")
def poll_news():
    logs: list[str] = []
    new = listener.poll_once(log=logs.append)
    return {
        "new_count": len(new),
        "high_count": sum(i["importance"] == "상" for i in new),
        "errors": [line for line in logs if "실패" in line],
    }


# ======================= 통계 / AI =======================
@app.get("/api/stats")
def get_stats(period: Period = "all", markets: str = "swap,spot", next_day: bool = True):
    trades = filtered_trades(period, markets)
    stats = ai_analyzer.compute_stats(trades, db.load_events(), include_next_day=next_day)
    cumulative = []
    if not trades.empty:
        s = trades.sort_values("traded_at")
        cumulative = [{"t": t, "pnl": round(float(p), 2), "cum": round(float(c), 2)}
                      for t, p, c in zip(s["traded_at"], s["pnl"], s["pnl"].cumsum())]
    return {"stats": stats, "cumulative": cumulative, "memos": memo_lines(trades) if not trades.empty else []}


class AnalyzeIn(BaseModel):
    period: Period = "all"
    markets: str = "swap,spot"
    next_day: bool = True


@app.post("/api/ai/analyze")
def analyze(body: AnalyzeIn):
    trades = filtered_trades(body.period, body.markets)
    if trades.empty:
        raise HTTPException(400, "분석할 매매가 없습니다.")
    stats = ai_analyzer.compute_stats(trades, db.load_events(), include_next_day=body.next_day)
    try:
        provider, result = ai_analyzer.run_ai_analysis(stats, memo_lines(trades))
    except ValueError as e:  # 키 없음
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"AI 분석 실패: {e}") from e
    db.save_analysis(PERIOD_LABELS[body.period], provider, json.dumps(stats, ensure_ascii=False), result)
    return records(db.load_analyses(limit=1))[0]


@app.get("/api/ai/history")
def ai_history(limit: int = Query(10, ge=1, le=100)):
    return records(db.load_analyses(limit=limit).drop(columns=["stats_json"]))


@app.get("/api/health")
def health():
    return {"ok": True}


# 빌드된 프론트 (frontend/dist) 제공
DIST = Path(__file__).with_name("frontend") / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    print("http://localhost:8000 에서 열기" if DIST.exists() else
          "API만 실행 중. 화면은 frontend/ 에서 npm run build 후 다시 실행하거나 npm run dev")
    uvicorn.run(app, host="127.0.0.1", port=8000)  # 내 PC에서만 접속 가능
