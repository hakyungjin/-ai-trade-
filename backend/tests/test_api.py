"""API 서버 테스트 (FastAPI TestClient). OKX/AI/뉴스 소스는 실제로 호출하지 않음."""
from datetime import date, datetime, timedelta

import pytest
from conftest import make_trade
from fastapi.testclient import TestClient

from app import db
from app.main import app as api_app
from app.services import ai, news, okx


@pytest.fixture
def client():
    return TestClient(api_app)


def test_health(client):
    assert client.get("/api/health").json() == {"ok": True}


def test_empty_state(client):
    r = client.get("/api/trades").json()
    assert r == {"trades": [], "summary": {"count": 0, "unreviewed": 0, "total_pnl": 0.0}}
    assert client.get("/api/events").json() == {"events": [], "upcoming": []}
    s = client.get("/api/stats").json()
    assert s["stats"]["overall"]["trades"] == 0 and s["cumulative"] == [] and s["memos"] == []


def test_dummy_add_and_delete(client):
    assert client.post("/api/trades/dummy?n=10").json() == {"inserted": 10}
    r = client.get("/api/trades").json()
    assert r["summary"]["count"] == 10
    assert all(isinstance(t["pnl"], float) for t in r["trades"])
    assert client.delete("/api/trades/dummy").json() == {"deleted": 10}


def test_filters_period_and_market(client):
    today = date.today().isoformat()
    db.insert_trades([
        make_trade(trade_key="old", traded_at="2020-01-01 00:00"),
        make_trade(trade_key="new", traded_at=f"{today} 10:00"),
        make_trade(trade_key="spot", market="spot", traded_at=f"{today} 11:00"),
    ])
    assert client.get("/api/trades").json()["summary"]["count"] == 3
    assert client.get("/api/trades?period=7d").json()["summary"]["count"] == 2
    assert client.get("/api/trades?period=7d&markets=swap").json()["summary"]["count"] == 1
    assert client.get("/api/trades?markets=").json()["summary"]["count"] == 0
    assert client.get("/api/trades?period=1y").status_code == 422


def test_csv(client):
    db.insert_trades([make_trade(trade_key="a")])
    r = client.get("/api/trades/export")
    assert r.status_code == 200 and "trade_key" in r.content.decode("utf-8-sig")


def test_import_without_keys_is_400(client):
    r = client.post("/api/trades/import", json={"markets": ["swap"]})
    assert r.status_code == 400 and "OKX_API_KEY" in r.json()["detail"]


def test_import_with_trade_permission_blocked(client, monkeypatch):
    def boom(*a):
        raise PermissionError("읽기 외 권한이 있습니다: trade")
    monkeypatch.setattr(okx, "fetch_okx_trades", boom)
    r = client.post("/api/trades/import", json={})
    assert r.status_code == 400 and "trade" in r.json()["detail"]


def test_import_success(client, monkeypatch):
    monkeypatch.setattr(okx, "fetch_okx_trades",
                        lambda spot, swap: ([make_trade(trade_key="x")], ["BTC-USD-SWAP"]))
    assert client.post("/api/trades/import", json={"markets": ["swap", "spot"]}).json() == {
        "fetched": 1, "inserted": 1, "skipped_non_usdt": ["BTC-USD-SWAP"]}


def test_review_save_and_r(client):
    db.insert_trades([make_trade(trade_key="a", entry_price=100, exit_price=110, side="long")])
    tid = client.get("/api/trades").json()["trades"][0]["id"]
    r = client.put(f"/api/trades/{tid}/review",
                   json={"tags": ["#돌파", "눌림목", " ", "#돌파"], "rule_followed": "O", "memo": " 계획대로 ",
                         "stop_price": 95})
    assert r.json() == {"id": tid, "r_multiple": 2.0}
    t = client.get("/api/trades").json()["trades"][0]
    assert t["tags"] == "#돌파 #눌림목" and t["memo"] == "계획대로" and t["rule_followed"] == "O"
    assert t["reviewed_at"] and client.get("/api/trades").json()["summary"]["unreviewed"] == 0


def test_review_errors(client):
    db.insert_trades([make_trade(trade_key="a", entry_price=100, exit_price=110, side="long")])
    tid = client.get("/api/trades").json()["trades"][0]["id"]
    bad = client.put(f"/api/trades/{tid}/review", json={"stop_price": 105})
    assert bad.status_code == 400 and "손절가" in bad.json()["detail"]
    assert client.put("/api/trades/9999/review", json={}).status_code == 404
    assert client.put(f"/api/trades/{tid}/review", json={"rule_followed": "?"}).status_code == 422


def test_events_crud_with_daily_pnl(client):
    today = date.today()
    db.insert_trades([make_trade(trade_key="a", traded_at=f"{today} 10:00", pnl=5),
                      make_trade(trade_key="b", traded_at=f"{today} 12:00", pnl=-2)])
    assert client.post("/api/events", json={"event_date": str(today), "name": "CPI", "importance": "상"}).json()["ok"]
    client.post("/api/events", json={"event_date": str(today + timedelta(days=3)), "name": "FOMC"})
    r = client.get("/api/events").json()
    cpi = [e for e in r["events"] if e["name"] == "CPI"][0]
    assert cpi["trade_count"] == 2 and cpi["day_pnl"] == 3 and cpi["source"] == "manual"
    assert {e["name"] for e in r["upcoming"]} == {"CPI", "FOMC"}

    daily = client.get("/api/events/daily-pnl").json()
    assert daily == [{"date": str(today), "count": 2, "pnl": 3.0, "is_event": True}]

    client.delete(f"/api/events/{cpi['id']}")
    assert [e["name"] for e in client.get("/api/events").json()["events"]] == ["FOMC"]
    assert client.post("/api/events", json={"event_date": str(today), "name": ""}).status_code == 422


def test_sample_events(client):
    client.post("/api/events/sample")
    assert len(client.get("/api/events").json()["events"]) == 4


def test_news_poll_and_list(client, monkeypatch):
    now = datetime.now(news.KST).strftime("%Y-%m-%d %H:%M")
    monkeypatch.setattr(news, "load_sources", lambda: [{"name": "S", "url": "x"}, {"name": "bad", "url": "y"}])

    def fetch(src, timeout=15):
        if src["name"] == "bad":
            raise TimeoutError("timeout")
        return [{"uid": "1", "source": "S", "kind": "", "title": "Russia declares war, missile strike",
                 "url": "https://ex.com/1", "published_at": now},
                {"uid": "2", "source": "S", "kind": "", "title": "Nice weather", "url": "", "published_at": now}]

    orig = news.poll_once
    monkeypatch.setattr(news, "poll_once", lambda **kw: orig(fetch=fetch, notify=lambda t: False, **kw))
    r = client.post("/api/news/poll").json()
    assert r["new_count"] == 2 and r["high_count"] == 1 and len(r["errors"]) == 1
    assert [n["uid"] for n in client.get("/api/news").json()] == ["1"]
    assert len(client.get("/api/news?levels=상,중,하").json()) == 2
    assert client.get("/api/events").json()["events"][0]["source"] == "auto"


def test_stats_and_memos(client):
    db.insert_trades([make_trade(trade_key="a", traded_at="2026-11-01 10:00", pnl=10),
                      make_trade(trade_key="b", traded_at="2026-11-02 10:00", pnl=-4)])
    tid = client.get("/api/trades").json()["trades"][0]["id"]
    client.put(f"/api/trades/{tid}/review", json={"memo": "손절 늦음", "tags": ["#뇌동매매"]})
    s = client.get("/api/stats").json()
    assert s["stats"]["overall"]["trades"] == 2
    assert [c["cum"] for c in s["cumulative"]] == [10, 6]
    assert len(s["memos"]) == 1 and "손절 늦음" in s["memos"][0]


def test_ai_analyze_and_history(client, monkeypatch):
    assert client.post("/api/ai/analyze", json={}).status_code == 400  # 매매 없음
    db.insert_trades([make_trade(trade_key="a")])
    assert "GEMINI_API_KEY" in client.post("/api/ai/analyze", json={}).json()["detail"]  # 키 없음

    monkeypatch.setattr(ai, "run_ai_analysis", lambda stats, memos: ("gemini", "### 결과"))
    r = client.post("/api/ai/analyze", json={"period": "30d"}).json()
    assert r["result"] == "### 결과" and r["period"] == "최근 30일" and r["provider"] == "gemini"
    hist = client.get("/api/ai/history").json()
    assert len(hist) == 1 and "stats_json" not in hist[0]
