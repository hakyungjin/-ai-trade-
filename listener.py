"""빅이벤트 리스너: 돌발 뉴스(트럼프 발언, 전쟁, 연준 긴급 조치, 거래소 해킹 등) 감시.

실행 (앱과 별도 터미널):  python listener.py
한 번만 확인 (RSS만):      python listener.py --once

동작
1. 웹소켓 실시간 피드(Tree of Alpha, BWEnews) 상시 수신 + RSS 소스 주기 조회 (기본 무료)
2. 키워드 점수로 중요도(상/중/하) 판정. 옵션: AI로 재분류 + 한 줄 요약 (LISTENER_AI=1)
3. 새 헤드라인은 news 테이블에 저장
4. 중요도 '상' + 최근 기사 → 빅이벤트 캘린더에 자동 등록 + 텔레그램 알림(설정 시)
"""
import argparse
import hashlib
import json
import os
import queue
import re
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from html import unescape

import feedparser
from dotenv import load_dotenv

import db

KST = timezone(timedelta(hours=9))
UA = "Mozilla/5.0 (trading-journal-listener)"


def gnews(query: str, window: str = "1h") -> str:
    """Google News RSS 검색 URL (최근 window 이내 기사)."""
    q = urllib.parse.quote(f"{query} when:{window}")
    return f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"


# kind="trump": 트럼프 본인 게시물 → 기본 가산점
SOURCES = [
    {"name": "Trump Truth Social", "url": "https://trumpstruth.org/feed", "kind": "trump"},
    {"name": "Google News · Trump",
     "url": gnews("Trump (tariff OR tariffs OR crypto OR bitcoin OR China OR Fed OR war OR sanctions OR \"executive order\")")},
    {"name": "Google News · 전쟁/지정학",
     "url": gnews("\"declares war\" OR invasion OR \"missile strike\" OR airstrike OR \"martial law\" OR nuclear OR blockade")},
    {"name": "Google News · 연준/거시",
     "url": gnews("Powell OR \"Federal Reserve\" OR \"emergency rate\" OR \"rate cut\" OR \"rate hike\"")},
    {"name": "Google News · 코인 사고/규제",
     "url": gnews("crypto (hack OR exploit OR bankruptcy OR \"halts withdrawals\" OR depeg OR SEC OR ETF)")},
    {"name": "Cointelegraph", "url": "https://cointelegraph.com/rss"},
    {"name": "CoinDesk", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/"},
]

# 실시간 웹소켓 피드 (초 단위). X(트위터)·텔레그램·블로그·거래소 공지 등을 모아서 푸시.
# login_env: 유료 구독 API 키를 넣을 .env 변수 (없으면 무료 피드로 접속)
WS_SOURCES = [
    {"name": "Tree News", "url": "wss://news.treeofalpha.com/ws", "login_env": "TREE_API_KEY"},
    {"name": "BWEnews", "url": "wss://bwenews-api.bwe-ws.com/ws"},
]
# 작성자가 이 중 하나면 '트럼프 본인 게시물'로 취급 (소문자 비교)
TRUMP_AUTHORS = ("@realdonaldtrump", "donald j. trump", "@potus", "@whitehouse")

# 키워드 → 점수. 영어는 단어 경계로 매칭 (war ≠ award), 한국어는 포함 여부.
KEYWORDS = {
    # 3점: 즉시 변동성 유발
    "declares war": 3, "declared war": 3, "war on": 3, "invasion": 3, "invades": 3, "missile": 3,
    "airstrike": 3, "air strike": 3, "nuclear": 3, "martial law": 3, "assassination": 3, "coup": 3,
    "emergency": 3, "tariff": 3, "tariffs": 3, "sanctions": 3, "executive order": 3,
    "bitcoin reserve": 3, "strategic reserve": 3, "hack": 3, "hacked": 3, "exploit": 3,
    "bankruptcy": 3, "insolvent": 3, "halts withdrawals": 3, "depeg": 3, "sec sues": 3,
    "debt default": 3, "blockade": 3, "ceasefire": 3,
    "전쟁": 3, "선전포고": 3, "침공": 3, "미사일": 3, "공습": 3, "핵무기": 3, "핵실험": 3, "계엄": 3, "관세": 3,
    "제재": 3, "행정명령": 3, "해킹": 3, "파산": 3, "출금 중단": 3, "긴급": 3,
    # 2점: 시장 관련 주체/주제
    "fed": 2, "fomc": 2, "powell": 2, "rate cut": 2, "rate hike": 2, "cpi": 2, "inflation": 2,
    "china": 2, "iran": 2, "russia": 2, "israel": 2, "taiwan": 2, "north korea": 2, "ukraine": 2,
    "bitcoin": 2, "btc": 2, "crypto": 2, "stablecoin": 2, "etf": 2, "sec": 2, "binance": 2,
    "coinbase": 2, "liquidation": 2, "liquidations": 2, "trump": 2,
    "연준": 2, "금리": 2, "파월": 2, "비트코인": 2, "트럼프": 2, "중국": 2, "이란": 2, "러시아": 2,
    # 1점: 속보성 표현
    "breaking": 1, "just in": 1, "urgent": 1, "speech": 1, "statement": 1, "announces": 1,
    "press conference": 1, "속보": 1, "발표": 1, "연설": 1,
}
TRUMP_BONUS = 4  # 트럼프 본인 게시물: 시장 키워드 하나만 있어도 '상'
LEVELS = {"상": 6, "중": 4}  # 점수 기준 (미만은 '하')
# '상'은 점수 + (3점짜리 돌발 키워드 or 트럼프 본인 게시물)일 때만. 일반 코인 기사가 '상'으로 도배되는 것 방지


def _kw_pattern(kw: str) -> re.Pattern:
    if re.search(r"[가-힣]", kw):
        return re.compile(re.escape(kw))
    return re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)


_PATTERNS = [(kw, w, _kw_pattern(kw)) for kw, w in KEYWORDS.items()]


def score_headline(text: str, kind: str = "") -> tuple[int, str, list[str]]:
    """(점수, 중요도, 매칭 키워드)."""
    matched = [kw for kw, _, pat in _PATTERNS if pat.search(text)]
    # 긴 표현이 짧은 표현을 포함하면 짧은 쪽은 빼서 중복 가산 방지 (예: "tariffs" vs "tariff")
    matched = [m for m in matched if not any(m != o and m in o for o in matched)]
    score = sum(KEYWORDS[m] for m in matched) + (TRUMP_BONUS if kind == "trump" else 0)
    shock = kind == "trump" or any(KEYWORDS[m] >= 3 for m in matched)
    if score >= LEVELS["상"] and shock:
        importance = "상"
    elif score >= LEVELS["중"]:
        importance = "중"
    else:
        importance = "하"
    return score, importance, matched


# ---------- RSS ----------
def _clean(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html or ""))).strip()


def _to_kst(struct) -> str | None:
    if not struct:
        return None
    return datetime(*struct[:6], tzinfo=timezone.utc).astimezone(KST).strftime("%Y-%m-%d %H:%M")


def parse_feed(raw: bytes, source: dict) -> list[dict]:
    items = []
    for e in feedparser.parse(raw).entries:
        title = _clean(e.get("title", ""))
        if len(title) < 15 or "no title" in title.lower():  # 트럼프 게시물은 제목이 비어있는 경우가 많음
            title = _clean(e.get("summary", "")) or title
        if not title:
            continue
        link = e.get("link", "")
        uid = hashlib.sha1((link or f"{source['name']}|{title}").encode()).hexdigest()
        items.append({
            "uid": uid,
            "source": source["name"],
            "kind": source.get("kind", ""),
            "title": title[:300],
            "url": link,
            "published_at": _to_kst(e.get("published_parsed") or e.get("updated_parsed")),
        })
    return items


def fetch_source(source: dict, timeout: int = 15) -> list[dict]:
    req = urllib.request.Request(source["url"], headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return parse_feed(res.read(), source)


def load_sources() -> list[dict]:
    """기본 소스 + .env의 LISTENER_EXTRA_FEEDS (이름|URL, 쉼표 구분)."""
    sources = list(SOURCES)
    for part in filter(None, os.getenv("LISTENER_EXTRA_FEEDS", "").split(",")):
        name, _, url = part.partition("|")
        if url:
            sources.append({"name": name.strip(), "url": url.strip()})
    return sources


# ---------- 알림 ----------
def send_telegram(text: str) -> bool:
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        return False
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text, "disable_web_page_preview": "true"}).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
    with urllib.request.urlopen(req, timeout=10) as res:
        return json.loads(res.read()).get("ok", False)


def format_alert(item: dict) -> str:
    impact = f" [{item['impact']}]" if item.get("impact") else ""
    summary = f"\n{item['summary']}" if item.get("summary") else ""
    return (f"🚨 빅이벤트 감지 ({item['importance']}){impact}\n{item['title']}{summary}\n"
            f"{item['source']} · {item.get('published_at') or ''}\n{item.get('url') or ''}")


# ---------- 메인 로직 ----------
def is_fresh(published_at: str | None, max_age_min: int, now: datetime | None = None) -> bool:
    if not published_at:
        return True  # 시각 정보 없으면 방금 본 것으로 간주
    now = now or datetime.now(KST)
    t = datetime.strptime(published_at, "%Y-%m-%d %H:%M").replace(tzinfo=KST)
    return now - t <= timedelta(minutes=max_age_min)


def process_items(items: list[dict], *, use_ai: bool, notify, log, max_age: int, alert_levels: set[str],
                  now_str: str) -> list[dict]:
    """헤드라인 목록 → 점수/AI 분류 → 저장 → (상) 캘린더 자동 등록 + 알림. 새로 저장된 항목 반환."""
    new_items = []
    seen = db.news_uids_exist([i["uid"] for i in items])
    for item in items:
        if item["uid"] in seen:
            continue
        score, importance, matched = score_headline(item["title"], item.get("kind", ""))
        item.update(score=score, importance=importance, keywords=" ".join(matched), fetched_at=now_str)
        fresh = is_fresh(item["published_at"], max_age)

        if use_ai and fresh and importance != "하":  # 키워드로 걸러진 것만 AI 호출 (비용 절약)
            try:
                from ai_analyzer import classify_headline
                item.update(classify_headline(item["title"], item["source"]))
            except Exception as e:  # noqa: BLE001
                log(f"AI 분류 실패: {e}")

        if not db.insert_news(item):
            continue
        seen.add(item["uid"])
        new_items.append(item)

        if fresh and item["importance"] in alert_levels:
            date_, _, hm = (item["published_at"] or now_str).partition(" ")
            if item["importance"] == "상":
                db.add_event(date_, f"[자동] {item['title'][:80]}", "상",
                             item.get("summary") or item["source"], event_time=hm, source="auto",
                             url=item.get("url"))
            log(format_alert(item))
            try:
                if notify(format_alert(item)):
                    db.mark_news_notified(item["uid"])
            except Exception as e:  # noqa: BLE001
                log(f"텔레그램 알림 실패: {e}")
    return new_items


def _settings(use_ai: bool | None) -> dict:
    load_dotenv(override=True)
    db.init_db()
    return {
        "use_ai": os.getenv("LISTENER_AI", "0") == "1" if use_ai is None else use_ai,
        "max_age": int(os.getenv("LISTENER_MAX_AGE_MIN", "180")),
        "alert_levels": set(os.getenv("LISTENER_ALERT_LEVELS", "상").split(",")),
        "now_str": datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
    }


def poll_once(sources: list[dict] | None = None, fetch=fetch_source, use_ai: bool | None = None,
              notify=send_telegram, log=print) -> list[dict]:
    """RSS 소스 1회 조회. 새로 저장된 항목 리스트 반환."""
    cfg = _settings(use_ai)
    new_items = []
    for src in sources or load_sources():
        try:
            items = fetch(src)
        except Exception as e:  # noqa: BLE001  소스 하나 실패해도 계속
            log(f"[{src['name']}] 조회 실패: {e}")
            continue
        new_items += process_items(items, notify=notify, log=log, **cfg)
    return new_items


# ---------- 웹소켓 (실시간) ----------
def _first(d: dict, *keys):
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def _ts_to_kst(ts) -> str | None:
    try:
        ts = float(ts)
    except (TypeError, ValueError):
        return None
    if ts > 1e12:  # ms
        ts /= 1000
    return datetime.fromtimestamp(ts, KST).strftime("%Y-%m-%d %H:%M")


def parse_ws_message(raw: str | bytes, source: dict) -> list[dict]:
    """웹소켓 메시지(JSON 객체 또는 배열) → 헤드라인 목록. 형식이 달라도 흔한 필드명으로 최대한 해석."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []  # ping, 접속 안내 같은 텍스트 메시지
    rows = data if isinstance(data, list) else [data]
    items = []
    for d in rows:
        if not isinstance(d, dict):
            continue
        head = _clean(str(_first(d, "title", "news_title", "headline") or ""))
        body = _clean(str(_first(d, "body", "text", "content", "description") or ""))
        title = f"{head}: {body}" if head and body and body not in head else (body or head)
        if not title:
            continue
        author = f"{head} {_first(d, 'author', 'source_name', 'source') or ''}".lower()
        uid_src = _first(d, "_id", "id", "news_id") or f"{title}|{_first(d, 'time', 'timestamp', 'ts')}"
        items.append({
            "uid": hashlib.sha1(f"{source['name']}|{uid_src}".encode()).hexdigest(),
            "source": f"{source['name']} · {_first(d, 'source', 'source_name') or 'live'}"[:80],
            "kind": "trump" if any(a in author for a in TRUMP_AUTHORS) else "",
            "title": title[:300],
            "url": _first(d, "url", "link"),
            "published_at": _ts_to_kst(_first(d, "time", "timestamp", "ts", "created_at")),
        })
    return items


def start_ws(source: dict, out: "queue.Queue[list[dict]]", log=print) -> threading.Thread:
    """웹소켓 수신 스레드 시작. 끊기면 5초 후 자동 재접속. 받은 헤드라인은 out 큐로."""
    import websocket  # websocket-client

    def on_open(ws):
        log(f"[{source['name']}] 실시간 연결됨")
        key = os.getenv(source.get("login_env", "") or "_none_")
        if key:
            ws.send(f"login {key}")

    def on_message(ws, msg):
        items = parse_ws_message(msg, source)
        if items:
            out.put(items)

    app = websocket.WebSocketApp(
        source["url"], header={"User-Agent": UA}, on_open=on_open, on_message=on_message,
        on_error=lambda ws, e: log(f"[{source['name']}] 웹소켓 오류: {e}"),
        on_close=lambda ws, code, msg: log(f"[{source['name']}] 연결 끊김, 재접속 시도"),
    )
    t = threading.Thread(target=app.run_forever, kwargs={"ping_interval": 30, "ping_timeout": 10, "reconnect": 5},
                         daemon=True, name=f"ws-{source['name']}")
    t.start()
    return t


def drain(q: "queue.Queue[list[dict]]", timeout: float, log=print, notify=send_telegram) -> list[dict]:
    """큐에 쌓인 웹소켓 헤드라인 처리 (메인 스레드에서 순서대로 → DB 동시쓰기 없음)."""
    batch = []
    try:
        batch += q.get(timeout=timeout)
        while True:
            batch += q.get_nowait()
    except queue.Empty:
        pass
    if not batch:
        return []
    return process_items(batch, notify=notify, log=log, **_settings(None))


def main():
    parser = argparse.ArgumentParser(description="빅이벤트 리스너")
    parser.add_argument("--once", action="store_true", help="RSS만 한 번 확인하고 종료")
    args = parser.parse_args()
    load_dotenv(override=True)
    interval = int(os.getenv("LISTENER_INTERVAL_SEC", "60"))

    def report(new, label):
        counts = {lv: sum(i["importance"] == lv for i in new) for lv in ("상", "중", "하")}
        print(f"{datetime.now(KST):%H:%M:%S} [{label}] 새 헤드라인 {len(new)}건 {counts}")

    if args.once:
        report(poll_once(), "RSS")
        return

    q: queue.Queue = queue.Queue()
    ws_on = os.getenv("LISTENER_WS", "1") == "1"
    if ws_on:
        for src in WS_SOURCES:
            start_ws(src, q)
    print(f"빅이벤트 리스너 시작 · 실시간 {len(WS_SOURCES) if ws_on else 0}개 + RSS {len(load_sources())}개"
          f"({interval}초 간격) · Ctrl+C 종료")

    next_poll = 0.0
    while True:
        if time.time() >= next_poll:
            report(poll_once(), "RSS")
            next_poll = time.time() + interval
        new = drain(q, timeout=1.0)
        if new:
            report(new, "실시간")


if __name__ == "__main__":
    main()
