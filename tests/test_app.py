"""Streamlit 화면 동작 테스트 (AppTest, 브라우저 없이 실행)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ai_analyzer
import db
from conftest import make_trade

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def click(at: AppTest, label: str) -> AppTest:
    exact = [b for b in at.button if b.label == label]
    (exact or [b for b in at.button if label in b.label])[0].click().run()
    assert not at.exception, at.exception
    return at


def metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


def test_empty_app_renders():
    at = run_app()
    assert any("매매 내역이 없습니다" in i.value for i in at.info)


def test_dummy_and_sample_events():
    at = click(run_app(), "더미 데이터 추가")
    click(at, "샘플 이벤트 추가")
    m = metrics(at)
    assert m["매매"] == "30건" and m["총 매매"] == "30건"
    assert len(db.load_events()) == 4
    click(at, "더미 데이터 삭제")
    assert db.load_trades().empty


def test_ai_tab_without_any_memo_does_not_crash():
    """OKX에서 막 불러온 매매(메모 없음)만 있어도 탭 3이 떠야 함."""
    db.insert_trades([make_trade(trade_key="a"), make_trade(trade_key="b", pnl=-3)])
    m = metrics(run_app())
    assert m["총 매매"] == "2건"


def test_okx_button_without_key_shows_error():
    at = click(run_app(), "OKX 거래내역 불러오기")
    assert any("OKX_API_KEY" in e.value for e in at.error)


def _single_trade_app(**kw) -> AppTest:
    db.insert_trades([make_trade(trade_key="a", **kw)])
    return run_app()


def test_review_save_with_tags_and_stop():
    at = _single_trade_app(entry_price=100, exit_price=110, side="long")
    tag_box = [w for w in at.multiselect if w.label == "진입 근거 태그"][0]
    tag_box.set_value(["#돌파"])
    at.text_input[0].set_value("눌림목 #스캘핑")
    at.radio[0].set_value("O")
    at.number_input[0].set_value(95.0)
    at.text_input[1].set_value("계획대로")
    click(at, "복기 저장")
    t = db.load_trades().iloc[0]
    assert t["tags"] == "#돌파 #눌림목 #스캘핑"
    assert t["rule_followed"] == "O" and t["memo"] == "계획대로"
    assert t["stop_price"] == 95 and t["r_multiple"] == 2.0


def test_review_rejects_stop_on_wrong_side():
    at = _single_trade_app(entry_price=100, exit_price=110, side="long")
    at.number_input[0].set_value(105.0)
    click(at, "복기 저장")
    assert any("손절가" in e.value for e in at.error)
    assert db.load_trades().iloc[0]["reviewed_at"] is None


def test_period_and_market_filters():
    db.insert_trades([
        make_trade(trade_key="old", traded_at="2020-01-01 00:00"),
        make_trade(trade_key="spot", market="spot", traded_at="2099-01-01 00:00"),
    ])
    at = run_app()
    assert metrics(at)["매매"] == "2건"
    at.sidebar.selectbox[0].set_value("최근 7일").run()
    assert metrics(at)["매매"] == "1건"
    at.sidebar.multiselect[0].set_value(["swap"]).run()
    assert not at.exception
    assert any("매매 내역이 없습니다" in i.value for i in at.info)


def test_ai_button_saves_history(monkeypatch):
    monkeypatch.setattr(ai_analyzer, "run_ai_analysis", lambda stats, memos: ("gemini", "### 분석 결과 테스트"))
    at = _single_trade_app()
    click(at, "AI 분석 실행")
    assert any("분석 결과 테스트" in md.value for md in at.markdown)
    assert db.load_analyses().iloc[0]["provider"] == "gemini"


def test_ai_button_error_is_shown():
    at = _single_trade_app()
    click(at, "AI 분석 실행")
    assert any("GEMINI_API_KEY" in e.value for e in at.error)


def test_event_add_and_delete():
    at = run_app()
    name_box = [w for w in at.text_input if w.label == "이벤트명"][0]
    name_box.set_value("FOMC")
    click(at, "등록")
    assert list(db.load_events()["name"]) == ["FOMC"]
    click(at, "삭제")
    assert db.load_events().empty


def test_listener_button_and_news_table(monkeypatch):
    import listener
    from datetime import datetime
    now = datetime.now(listener.KST).strftime("%Y-%m-%d %H:%M")
    monkeypatch.setattr(listener, "load_sources", lambda: [{"name": "테스트", "url": "x"}])
    monkeypatch.setattr(listener, "fetch_source", lambda s, timeout=15: [
        {"uid": "u1", "source": "테스트", "kind": "", "title": "Russia declares war, missile strike",
         "url": "https://ex.com/1", "published_at": now}])
    monkeypatch.setattr(listener, "send_telegram", lambda text: False)
    # app.py는 'from listener import poll_once' → 기본 인자(fetch, notify)는 정의 시점 값이라 함수째 감싸서 교체
    orig = listener.poll_once
    monkeypatch.setattr(listener, "poll_once", lambda **kw: orig(fetch=listener.fetch_source,
                                                                 notify=listener.send_telegram, **kw))
    at = click(run_app(), "지금 뉴스 확인")
    assert any("새 헤드라인 1건 (상 1건)" in s.value for s in at.success)
    assert db.load_events().iloc[0]["source"] == "auto"
