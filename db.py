"""SQLite 저장소: trades(매매 + 복기), events(빅이벤트)."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).with_name("trading.db")


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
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
                memo        TEXT DEFAULT ''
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


# ---------- trades ----------
def insert_trades(rows: list[dict]) -> int:
    """이미 있는 trade_key는 건너뜀. 새로 들어간 건수 반환."""
    if not rows:
        return 0
    cols = [
        "trade_key", "traded_at", "symbol", "market", "side", "entry_price",
        "exit_price", "qty", "pnl", "pnl_pct", "source", "tags", "rule_followed", "memo", "reviewed_at",
    ]
    sql = f"INSERT OR IGNORE INTO trades ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
    with get_conn() as conn:
        before = conn.total_changes
        conn.executemany(sql, [tuple(r.get(c, None if c == "reviewed_at" else "") for c in cols) for r in rows])
        return conn.total_changes - before


def load_trades() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM trades ORDER BY traded_at DESC", conn)


def save_review(trade_id: int, tags: str, rule_followed: str, memo: str):
    with get_conn() as conn:
        conn.execute(
            "UPDATE trades SET tags=?, rule_followed=?, memo=?, reviewed_at=? WHERE id=?",
            (tags, rule_followed, memo, datetime.now().strftime("%Y-%m-%d %H:%M"), trade_id),
        )


def delete_dummy_trades() -> int:
    with get_conn() as conn:
        return conn.execute("DELETE FROM trades WHERE source='dummy'").rowcount


# ---------- events ----------
def add_event(event_date: str, name: str, importance: str, memo: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO events (event_date, name, importance, memo) VALUES (?,?,?,?)",
            (event_date, name, importance, memo),
        )


def delete_event(event_id: int):
    with get_conn() as conn:
        conn.execute("DELETE FROM events WHERE id=?", (event_id,))


def load_events() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM events ORDER BY event_date", conn)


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
