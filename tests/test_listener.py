import json
from datetime import datetime, timedelta

import pytest

import db
import listener
from listener import KST, is_fresh, parse_feed, poll_once, score_headline


# ---------- 키워드 점수 ----------
@pytest.mark.parametrize("title, kind, expected", [
    ("Trump announces 50% tariffs on China", "", "상"),
    ("Fed announces emergency rate cut", "", "상"),
    ("Russia declares war on neighbor", "", "상"),
    ("Iran missile strike on Israel", "", "상"),
    ("Binance hacked, halts withdrawals", "", "상"),
    ("Bitcoin is going to the moon!", "trump", "상"),          # 트럼프 본인 + 시장 키워드
    ("Happy Thanksgiving to all", "trump", "중"),              # 트럼프 본인 일반 글
    ("Bitcoin price analysis: BTC ETF flows, crypto", "", "중"),  # 코인 키워드만 → 상 아님
    ("Award-winning software update released", "", "하"),     # war/award 오탐 방지
    ("핵심 요약: 오늘의 시장", "", "하"),                       # 핵/핵심 오탐 방지
    ("트럼프, 중국에 관세 폭탄 발표", "", "상"),
])
def test_score_headline_levels(title, kind, expected):
    assert score_headline(title, kind)[1] == expected


def test_score_no_double_count_for_overlapping_keywords():
    _, _, matched = score_headline("New tariffs announced")
    assert "tariffs" in matched and "tariff" not in matched


# ---------- RSS 파싱 ----------
RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Trump announces tariffs on China</title><link>https://ex.com/a</link>
<pubDate>Sun, 29 Nov 2026 03:00:00 GMT</pubDate></item>
<item><title>[No Title] - Post from Nov 29</title><description>&lt;p&gt;Bitcoin will be   GREAT&lt;/p&gt;</description>
<link>https://ex.com/b</link><pubDate>Sun, 29 Nov 2026 04:30:00 GMT</pubDate></item>
<item><title></title><description></description></item>
</channel></rss>"""


def test_parse_feed():
    items = parse_feed(RSS, {"name": "src", "kind": "trump"})
    assert len(items) == 2
    a, b = items
    assert a["title"] == "Trump announces tariffs on China"
    assert a["published_at"] == "2026-11-29 12:00"  # UTC 03:00 → KST 12:00
    assert b["title"] == "Bitcoin will be GREAT"      # 제목 없으면 본문 사용, HTML 제거
    assert a["kind"] == "trump" and a["uid"] != b["uid"]


def test_is_fresh():
    now = datetime(2026, 11, 29, 12, 0, tzinfo=KST)
    assert is_fresh("2026-11-29 10:00", 180, now)
    assert not is_fresh("2026-11-29 08:00", 180, now)
    assert is_fresh(None, 180, now)


# ---------- poll_once ----------
def _now(minutes_ago=0):
    return (datetime.now(KST) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%d %H:%M")


def _item(uid, title, minutes_ago=5, kind=""):
    return {"uid": uid, "source": "테스트", "kind": kind, "title": title, "url": f"https://ex.com/{uid}",
            "published_at": _now(minutes_ago)}


def _run(items_by_source, **kw):
    sent, logs = [], []
    sources = [{"name": n, "url": n} for n in items_by_source]
    new = poll_once(sources=sources, fetch=lambda s: items_by_source[s["name"]],
                    notify=lambda text: sent.append(text) or True, log=logs.append, **kw)
    return new, sent, logs


def test_poll_saves_alerts_and_auto_events():
    items = [
        _item("1", "Russia declares war, missile strike reported"),        # 상, 최근 → 알림 + 이벤트
        _item("2", "Bitcoin ETF flows steady, crypto market calm"),        # 중 → 저장만
        _item("3", "Fed emergency meeting, Powell statement", 600),       # 상이지만 10시간 전 → 저장만
    ]
    new, sent, _ = _run({"A": items}, use_ai=False)
    assert len(new) == 3
    assert len(sent) == 1 and "declares war" in sent[0]

    ev = db.load_events()
    assert len(ev) == 1
    assert ev.iloc[0]["source"] == "auto" and ev.iloc[0]["name"].startswith("[자동]")
    assert ev.iloc[0]["event_time"] == items[0]["published_at"][11:]

    news = db.load_news()
    assert set(news["importance"]) == {"상", "중"}
    assert news.set_index("uid").loc["1", "notified"] == 1


def test_poll_dedupes_across_runs_and_sources():
    item = _item("1", "Iran missile strike on Israel")
    _run({"A": [item], "B": [dict(item)]}, use_ai=False)
    new, sent, _ = _run({"A": [item]}, use_ai=False)
    assert new == [] and sent == []
    assert len(db.load_news()) == 1 and len(db.load_events()) == 1


def test_poll_alert_levels_env(monkeypatch):
    monkeypatch.setenv("LISTENER_ALERT_LEVELS", "상,중")
    _, sent, _ = _run({"A": [_item("1", "Bitcoin ETF flows steady, crypto market calm")]}, use_ai=False)
    assert len(sent) == 1
    assert db.load_events().empty  # 캘린더 자동 등록은 '상'만


def test_poll_one_source_failure_does_not_stop_others():
    def fetch(src):
        if src["name"] == "bad":
            raise TimeoutError("timeout")
        return [_item("1", "Binance hacked, halts withdrawals")]

    logs = []
    new = poll_once(sources=[{"name": "bad", "url": "x"}, {"name": "ok", "url": "y"}], fetch=fetch,
                    use_ai=False, notify=lambda t: False, log=logs.append)
    assert len(new) == 1
    assert any("bad" in line and "실패" in line for line in logs)


def test_poll_ai_overrides_importance(monkeypatch):
    import ai_analyzer
    calls = []

    def fake_classify(title, source):
        calls.append(title)
        return {"importance": "하", "impact": "중립", "summary": "별일 아님"}

    monkeypatch.setattr(ai_analyzer, "classify_headline", fake_classify)
    items = [_item("1", "Trump tariffs on China announced"), _item("2", "Weather is nice today")]
    new, sent, _ = _run({"A": items}, use_ai=True)
    assert calls == ["Trump tariffs on China announced"]  # '하'는 AI 호출 안 함
    assert sent == [] and db.load_events().empty
    row = db.load_news().set_index("uid").loc["1"]
    assert row["importance"] == "하" and row["summary"] == "별일 아님"


def test_poll_ai_failure_falls_back_to_keywords(monkeypatch):
    import ai_analyzer
    monkeypatch.setattr(ai_analyzer, "classify_headline", lambda t, s: (_ for _ in ()).throw(ValueError("no key")))
    new, sent, logs = _run({"A": [_item("1", "Iran missile strike on Israel")]}, use_ai=True)
    assert new[0]["importance"] == "상" and len(sent) == 1
    assert any("AI 분류 실패" in line for line in logs)


# ---------- 텔레그램 / 소스 설정 ----------
def test_telegram_disabled_without_env():
    assert listener.send_telegram("hi") is False


def test_telegram_sends_request(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    captured = {}

    class Res:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"ok": True}).encode()

    def fake_urlopen(req, timeout):
        captured.update(url=req.full_url, data=req.data.decode())
        return Res()

    monkeypatch.setattr(listener.urllib.request, "urlopen", fake_urlopen)
    assert listener.send_telegram("🚨 테스트") is True
    assert captured["url"] == "https://api.telegram.org/botTOKEN/sendMessage"
    assert "chat_id=42" in captured["data"]


def test_extra_feeds_from_env(monkeypatch):
    monkeypatch.setenv("LISTENER_EXTRA_FEEDS", "MyFeed|https://a.com/rss, Other|https://b.com/rss")
    names = [s["name"] for s in listener.load_sources()]
    assert names[-2:] == ["MyFeed", "Other"]


def test_classify_headline_parses_json(monkeypatch):
    import ai_analyzer
    monkeypatch.setattr(ai_analyzer, "_generate", lambda p, temperature=0: (
        "gemini", '```json\n{"importance": "상", "impact": "악재", "summary": "관세 발표"}\n```'))
    assert ai_analyzer.classify_headline("x", "y") == {"importance": "상", "impact": "악재", "summary": "관세 발표"}
    monkeypatch.setattr(ai_analyzer, "_generate", lambda p, temperature=0: ("gemini", "모르겠음"))
    assert ai_analyzer.classify_headline("x", "y") == {}
