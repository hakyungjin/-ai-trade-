"""통계 + AI 해석."""
import json

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app import db
from app.api.deps import PERIOD_LABELS, Period, records
from app.services import ai, analytics
from app.services.trades import filtered_trades, memo_lines

router = APIRouter(tags=["analytics"])


@router.get("/api/stats")
def get_stats(period: Period = "all", markets: str = "swap,spot", next_day: bool = True):
    trades = filtered_trades(period, markets)
    stats = analytics.compute_stats(trades, db.load_events(), include_next_day=next_day)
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


@router.post("/api/ai/analyze")
def analyze(body: AnalyzeIn):
    trades = filtered_trades(body.period, body.markets)
    if trades.empty:
        raise HTTPException(400, "분석할 매매가 없습니다.")
    stats = analytics.compute_stats(trades, db.load_events(), include_next_day=body.next_day)
    try:
        provider, result = ai.run_ai_analysis(stats, memo_lines(trades))
    except ValueError as e:  # 키 없음
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(502, f"AI 분석 실패: {e}") from e
    db.save_analysis(PERIOD_LABELS[body.period], provider, json.dumps(stats, ensure_ascii=False), result)
    return records(db.load_analyses(limit=1))[0]


@router.get("/api/ai/history")
def ai_history(limit: int = Query(10, ge=1, le=100)):
    return records(db.load_analyses(limit=limit).drop(columns=["stats_json"]))
