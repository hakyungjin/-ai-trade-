"""SQLite 저장소: trades(매매 + 복기), events(빅이벤트), news(리스너가 감지한 헤드라인), analyses(AI 기록)."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

from app.core import config

DB_PATH = config.DB_PATH  # 테스트에서 임시 경로로 교체


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=10)  # 리스너와 앱이 동시에 써도 대기
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    if DB_PATH == config.DB_PATH:
        config.prepare_data_dir()
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_key     TEXT UNIQUE NOT NULL,      -- 중복 저장 방지용 키
                traded_at     TEXT NOT NULL,             -- 청산 시각 'YYYY-MM-DD HH:MM' (KST)
                symbol        TEXT NOT NULL,
                market        TEXT NOT NULL,             -- spot / swap
                side          TEXT NOT NULL,             -- long / short
                entry_price   REAL,
                exit_price    REAL,
                qty           REAL,
                pnl           REAL NOT NULL,             -- 실현 손익 (USDT)
                pnl_pct       REAL,                      -- 가격 기준 수익률 (%)
                opened_at     TEXT,                      -- 진입 시각 (KST)
                holding_min   REAL,                      -- 보유 시간 (분)
                leverage      REAL,
                roe_pct       REAL,                      -- 증거금 대비 수익률 (%) = 레버리지 반영
                stop_price    REAL,                      -- 계획했던 손절가 (복기 때 입력)
                r_multiple    REAL,                      -- 손익 / 계획 리스크 (R)
                source        TEXT DEFAULT 'okx',        -- okx / dummy
                tags          TEXT DEFAULT '',           -- '#돌파 #지지저항'
                rule_followed TEXT DEFAULT '',           -- 'O' / 'X' / ''
                memo          TEXT DEFAULT '',
                reviewed_at   TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                event_date  TEXT NOT NULL,               -- 'YYYY-MM-DD'
                name        TEXT NOT NULL,
                importance  TEXT NOT NULL,               -- 상 / 중 / 하
                memo        TEXT DEFAULT '',
                event_time  TEXT,                        -- 'HH:MM' (KST, 자동 감지 시)
                source      TEXT DEFAULT 'manual',       -- manual / auto
                url         TEXT
            );
            CREATE TABLE IF NOT EXISTS news (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                uid          TEXT UNIQUE NOT NULL,       -- 중복 방지 (링크 또는 제목 해시)
                source       TEXT NOT NULL,
                title        TEXT NOT NULL,
                url          TEXT,
                published_at TEXT,                       -- 'YYYY-MM-DD HH:MM' (KST)
                fetched_at   TEXT NOT NULL,
                score        INTEGER,
                importance   TEXT,                       -- 상 / 중 / 하
                keywords     TEXT,
                summary      TEXT,                       -- AI 한 줄 요약 (옵션)
                impact       TEXT,                       -- AI: 호재 / 악재 / 중립 (옵션)
                notified     INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS analyses (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at  TEXT NOT NULL,
                period      TEXT,
                provider    TEXT,
                stats_json  TEXT,
                result      TEXT
            );
            """
        )
        _migrate(conn)


NEW_TRADE_COLS = {
    "opened_at": "TEXT", "holding_min": "REAL", "leverage": "REAL",
    "roe_pct": "REAL", "stop_price": "REAL", "r_multiple": "REAL",
}


NEW_EVENT_COLS = {"event_time": "TEXT", "source": "TEXT DEFAULT 'manual'", "url": "TEXT"}


def _migrate(conn):
    """예전 버전 trading.db에 새 컬럼 추가."""
    for table, new_cols in (("trades", NEW_TRADE_COLS), ("events", NEW_EVENT_COLS)):
        have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for col, typ in new_cols.items():
            if col not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")


# ---------- trades ----------
EXCHANGE_COLS = [  # 거래소에서 오는 값 (다시 불러오면 갱신)
    "traded_at", "symbol", "market", "side", "entry_price", "exit_price", "qty", "pnl", "pnl_pct",
    "opened_at", "holding_min", "leverage", "roe_pct",
]
REVIEW_COLS = ["tags", "rule_followed", "memo", "reviewed_at", "stop_price", "r_multiple"]  # 사람이 쓰는 값
def insert_trades(rows: list[dict]) -> int:
    """새 매매는 추가, 이미 있는 매매는 거래소 값만 갱신 (복기 내용은 유지). 신규 건수 반환."""
    if not rows:
        return 0
    cols = ["trade_key", *EXCHANGE_COLS, "source", *REVIEW_COLS]
    sql = (
        f"INSERT INTO trades ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
        f"ON CONFLICT(trade_key) DO UPDATE SET "
        + ", ".join(f"{c}=excluded.{c}" for c in EXCHANGE_COLS)
    )
    text_defaults = {"tags", "rule_followed", "memo"}
    with get_conn() as conn:
        existing = {r[0] for r in conn.execute("SELECT trade_key FROM trades")}
        conn.executemany(sql, [tuple(r.get(c, "" if c in text_defaults else None) for c in cols) for r in rows])
        return sum(r["trade_key"] not in existing for r in rows)


def load_trades() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM trades ORDER BY traded_at DESC", conn)


def save_review(trade_id: int, tags: str, rule_followed: str, memo: str,
                stop_price: float | None, r_multiple: float | None):
    with get_conn() as conn:
        conn.execute(
            "UPDATE trades SET tags=?, rule_followed=?, memo=?, stop_price=?, r_multiple=?, reviewed_at=? "
            "WHERE id=?",
            (tags, rule_followed, memo, stop_price, r_multiple,
             datetime.now().strftime("%Y-%m-%d %H:%M"), trade_id),
        )


def delete_dummy_trades() -> int:
    with get_conn() as conn:
        return conn.execute("DELETE FROM trades WHERE source='dummy'").rowcount


# ---------- events ----------
def add_event(event_date: str, name: str, importance: str, memo: str,
              event_time: str | None = None, source: str = "manual", url: str | None = None):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO events (event_date, name, importance, memo, event_time, source, url) VALUES (?,?,?,?,?,?,?)",
            (event_date, name, importance, memo, event_time, source, url),
        )


def delete_event(event_id: int):
    with get_conn() as conn:
        conn.execute("DELETE FROM events WHERE id=?", (event_id,))


def load_events() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM events ORDER BY event_date, event_time", conn)


# ---------- AI 분석 기록 ----------
def save_analysis(period: str, provider: str, stats_json: str, result: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO analyses (created_at, period, provider, stats_json, result) VALUES (?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M"), period, provider, stats_json, result),
        )


def load_analyses(limit: int = 10) -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", conn, params=(limit,))


# ---------- 뉴스 (빅이벤트 리스너) ----------
NEWS_COLS = ["uid", "source", "title", "url", "published_at", "fetched_at", "score", "importance",
             "keywords", "summary", "impact"]


def news_uids_exist(uids: list[str]) -> set[str]:
    if not uids:
        return set()
    with get_conn() as conn:
        q = f"SELECT uid FROM news WHERE uid IN ({','.join('?' * len(uids))})"
        return {r[0] for r in conn.execute(q, uids)}


def insert_news(item: dict) -> bool:
    """새 헤드라인이면 저장하고 True."""
    sql = f"INSERT OR IGNORE INTO news ({','.join(NEWS_COLS)}) VALUES ({','.join('?' * len(NEWS_COLS))})"
    with get_conn() as conn:
        return conn.execute(sql, tuple(item.get(c) for c in NEWS_COLS)).rowcount == 1


def mark_news_notified(uid: str):
    with get_conn() as conn:
        conn.execute("UPDATE news SET notified=1 WHERE uid=?", (uid,))


def load_news(limit: int = 200, importance: list[str] | None = None) -> pd.DataFrame:
    sql, params = "SELECT * FROM news", []
    if importance:
        sql += f" WHERE importance IN ({','.join('?' * len(importance))})"
        params = list(importance)
    sql += " ORDER BY published_at DESC, id DESC LIMIT ?"
    with get_conn() as conn:
        return pd.read_sql(sql, conn, params=(*params, limit))
