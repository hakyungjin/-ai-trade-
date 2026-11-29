"""빅이벤트 리스너 뉴스 피드."""
from fastapi import APIRouter, Query

from app import db
from app.api.deps import records
from app.services import news

router = APIRouter(prefix="/api/news", tags=["news"])


@router.get("")
def get_news(levels: str = "상,중", limit: int = Query(100, ge=1, le=500)):
    lv = [x for x in levels.split(",") if x in ("상", "중", "하")]
    return records(db.load_news(limit=limit, importance=lv or None))


@router.post("/poll")
def poll_news():
    logs: list[str] = []
    new = news.poll_once(log=logs.append)
    return {
        "new_count": len(new),
        "high_count": sum(i["importance"] == "상" for i in new),
        "errors": [line for line in logs if "실패" in line],
    }
