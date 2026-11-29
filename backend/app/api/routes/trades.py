"""매매 목록, CSV, OKX 불러오기, 더미, 복기 저장."""
from datetime import date
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app import db
from app.api.deps import Period, records
from app.services import analytics, demo, okx
from app.services.trades import filtered_trades

router = APIRouter(prefix="/api/trades", tags=["trades"])


@router.get("")
def get_trades(period: Period = "all", markets: str = "swap,spot"):
    df = filtered_trades(period, markets)
    return {
        "trades": records(df),
        "summary": {
            "count": len(df),
            "unreviewed": int(df["reviewed_at"].isna().sum()) if not df.empty else 0,
            "total_pnl": round(float(df["pnl"].sum()), 2) if not df.empty else 0.0,
        },
    }


@router.get("/export")  # CSV 다운로드
def trades_csv(period: Period = "all", markets: str = "swap,spot"):
    csv = filtered_trades(period, markets).to_csv(index=False).encode("utf-8-sig")
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="trades_{date.today()}.csv"'})


class ImportIn(BaseModel):
    markets: list[Literal["swap", "spot"]] = ["swap", "spot"]


@router.post("/import")
def import_trades(body: ImportIn):
    try:
        rows, skipped = okx.fetch_okx_trades("spot" in body.markets, "swap" in body.markets)
    except (ValueError, PermissionError) as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(502, f"OKX 조회 실패: {e}") from e
    return {"fetched": len(rows), "inserted": db.insert_trades(rows), "skipped_non_usdt": skipped}


@router.post("/dummy")
def add_dummy(n: int = Query(30, ge=1, le=500)):
    return {"inserted": db.insert_trades(demo.make_dummy_trades(n))}


@router.delete("/dummy")
def delete_dummy():
    return {"deleted": db.delete_dummy_trades()}


class ReviewIn(BaseModel):
    tags: list[str] = []
    rule_followed: Literal["O", "X", ""] = ""
    memo: str = Field("", max_length=500)
    stop_price: float | None = None


@router.put("/{trade_id}/review")
def save_review(trade_id: int, body: ReviewIn):
    df = db.load_trades()
    row = df[df["id"] == trade_id]
    if row.empty:
        raise HTTPException(404, "매매를 찾을 수 없습니다.")
    t = row.iloc[0]
    stop = body.stop_price or None
    r = analytics.calc_r(t["entry_price"], t["exit_price"], t["side"], stop)
    if stop and r is None:
        raise HTTPException(400, f"손절가가 진입가({t['entry_price']}) 기준 {t['side']} 반대편이 아닙니다.")
    tags = [x if x.startswith("#") else f"#{x}" for x in (s.strip() for s in body.tags) if x]
    db.save_review(trade_id, " ".join(dict.fromkeys(tags)), body.rule_followed, body.memo.strip(), stop, r)
    return {"id": trade_id, "r_multiple": r}


# ======================= 현재 포지션 =======================
