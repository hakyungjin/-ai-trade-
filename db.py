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
        _migrate(conn)


NEW_TRADE_COLS = {
    "opened_at": "TEXT", "holding_min": "REAL", "leverage": "REAL",
    "roe_pct": "REAL", "stop_price": "REAL", "r_multiple": "REAL",
}


def _migrate(conn):
    """예전 버전 trading.db에 새 컬럼 추가."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(trades)")}
    for col, typ in NEW_TRADE_COLS.items():
        if col not in have:
            conn.execute(f"ALTER TABLE trades ADD COLUMN {col} {typ}")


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
