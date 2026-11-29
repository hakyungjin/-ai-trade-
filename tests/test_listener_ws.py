"""웹소켓 실시간 피드 (Tree of Alpha, BWEnews) 파싱/처리 테스트. 실제 접속은 하지 않음."""
import json
import queue
import time

import db
import listener
from listener import parse_ws_message

TREE = {"name": "Tree News"}
BWE = {"name": "BWEnews"}


def _now_ms():
    return int(time.time() * 1000)


def test_parse_tree_style_tweet_from_trump():
    msg = json.dumps({"_id": "abc", "title": "Donald J. Trump (@realDonaldTrump)",
                      "body": "Bitcoin will be made in the USA!", "source": "Twitter",
                      "url": "https://x.com/realDonaldTrump/status/1", "time": _now_ms(),
                      "suggestions": [{"coin": "BTC"}]})
    [item] = parse_ws_message(msg, TREE)
    assert item["title"] == "Donald J. Trump (@realDonaldTrump): Bitcoin will be made in the USA!"
    assert item["kind"] == "trump"
    assert item["source"] == "Tree News · Twitter"
    assert item["url"].startswith("https://x.com/")
    assert listener.score_headline(item["title"], item["kind"])[1] == "상"


def test_parse_bwe_style_seconds_timestamp():
    msg = json.dumps({"source_name": "BWENEWS", "news_title": "Iran launches missile strike on Israel",
                      "coins_included": ["BTC"], "url": "https://bwe.example/1", "timestamp": int(time.time())})
    [item] = parse_ws_message(msg, BWE)
    assert item["title"] == "Iran launches missile strike on Israel"
    assert item["kind"] == ""
    assert item["published_at"] == listener.datetime.now(listener.KST).strftime("%Y-%m-%d %H:%M")


def test_parse_batch_and_garbage():
    batch = json.dumps([{"_id": "1", "title": "A headline here"}, {"_id": "2", "body": "Another one"},
                        {"_id": "3"}, "not a dict"])
    assert [i["title"] for i in parse_ws_message(batch, TREE)] == ["A headline here", "Another one"]
    assert parse_ws_message("ping", TREE) == []
    assert parse_ws_message(b"", TREE) == []


def test_same_id_same_uid_different_sources_differ():
    m = json.dumps({"_id": "x", "title": "Same"})
    assert parse_ws_message(m, TREE)[0]["uid"] == parse_ws_message(m, TREE)[0]["uid"]
    assert parse_ws_message(m, TREE)[0]["uid"] != parse_ws_message(m, BWE)[0]["uid"]


def test_drain_processes_queue_and_alerts():
    q = queue.Queue()
    q.put(parse_ws_message(json.dumps({"_id": "1", "title": "Russia declares war, missile strike", "time": _now_ms()}), TREE))
    q.put(parse_ws_message(json.dumps({"_id": "2", "title": "Weekly market wrap", "time": _now_ms()}), BWE))
    sent = []
    new = listener.drain(q, timeout=0.1, log=lambda x: None, notify=lambda t: sent.append(t) or True)
    assert len(new) == 2 and len(sent) == 1
    assert db.load_events().iloc[0]["source"] == "auto"
    assert listener.drain(q, timeout=0.01, log=lambda x: None) == []  # 빈 큐


def test_start_ws_sends_login_when_key_set(monkeypatch):
    import websocket
    created = {}

    class FakeApp:
        def __init__(self, url, header, on_open, on_message, on_error, on_close):
            created.update(url=url, on_open=on_open, on_message=on_message)
            self.sent = []

        def send(self, msg):
            self.sent.append(msg)

        def run_forever(self, **kw):
            created["kw"] = kw

    monkeypatch.setattr(websocket, "WebSocketApp", FakeApp)
    monkeypatch.setenv("TREE_API_KEY", "SECRET")
    q = queue.Queue()
    t = listener.start_ws(listener.WS_SOURCES[0], q, log=lambda x: None)
    t.join(1)
    assert created["url"] == "wss://news.treeofalpha.com/ws"
    assert created["kw"]["reconnect"] == 5  # 자동 재접속

    class Sender:
        sent = []

        def send(self, m):
            self.sent.append(m)

    app = Sender()
    created["on_open"](app)
    assert app.sent == ["login SECRET"]

    created["on_message"](app, json.dumps({"_id": "1", "title": "Binance hacked"}))
    assert q.get_nowait()[0]["title"] == "Binance hacked"


def test_start_ws_no_login_without_key(monkeypatch):
    import websocket
    holder = {}

    class FakeApp:
        def __init__(self, url, header, on_open, **kw):
            holder["on_open"] = on_open

        def run_forever(self, **kw):
            pass

    monkeypatch.setattr(websocket, "WebSocketApp", FakeApp)
    listener.start_ws(listener.WS_SOURCES[0], queue.Queue(), log=lambda x: None).join(1)

    class WS:
        sent = []

        def send(self, m):
            self.sent.append(m)

    ws = WS()
    holder["on_open"](ws)
    assert ws.sent == []
