"""빅이벤트 캘린더 + 일별 손익."""
from datetime import date, timedelta
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app import db
from app.api.deps import records
from app.services import analytics, demo
from app.services.trades import daily_pnl

router = APIRouter(prefix="/api/events", tags=["events"])


class EventIn(BaseModel):
    event_date: date
    name: str = Field(min_length=1, max_length=200)
    importance: Literal["상", "중", "하"] = "중"
    memo: str = ""


@router.get("")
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


@router.post("")
def add_event(body: EventIn):
    db.add_event(body.event_date.isoformat(), body.name.strip(), body.importance, body.memo.strip())
    return {"ok": True}


@router.post("/sample")
def add_sample_events():
    for ev in demo.make_sample_events():
        db.add_event(*ev)
    return {"ok": True}


@router.delete("/{event_id}")
def delete_event(event_id: int):
    db.delete_event(event_id)
    return {"ok": True}


@router.get("/daily-pnl")
def get_daily_pnl():
    d = daily_pnl()
    ev_dates = analytics.event_dates(db.load_events(), include_next_day=False)
    d["is_event"] = d["date"].isin(ev_dates)
    d["pnl"] = d["pnl"].round(2)
    return records(d)
