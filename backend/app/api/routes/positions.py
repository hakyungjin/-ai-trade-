"""현재 포지션 (OKX 읽기 전용)."""
from fastapi import APIRouter, HTTPException, Query

from app.services import demo, okx

router = APIRouter(prefix="/api/positions", tags=["positions"])


@router.get("")
def get_positions(use_demo: bool = Query(False, alias="demo")):
    if use_demo:
        return demo.make_demo_positions()
    try:
        return okx.fetch_positions()
    except (ValueError, PermissionError) as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(502, f"OKX 조회 실패: {e}") from e
