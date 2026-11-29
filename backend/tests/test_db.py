import sqlite3

from conftest import make_trade

from app import db


def test_insert_dedupes_and_counts_new():
    rows = [make_trade(trade_key="a"), make_trade(trade_key="b")]
    assert db.insert_trades(rows) == 2
    assert db.insert_trades(rows + [make_trade(trade_key="c")]) == 1
    assert len(db.load_trades()) == 3


def test_reimport_updates_exchange_fields_but_keeps_review():
    db.insert_trades([make_trade(trade_key="a", pnl=10)])
    tid = int(db.load_trades().iloc[0]["id"])
    db.save_review(tid, "#돌파", "O", "좋았음", 95.0, 2.0)

    db.insert_trades([make_trade(trade_key="a", pnl=12, holding_min=30)])
    t = db.load_trades().iloc[0]
    assert t["pnl"] == 12 and t["holding_min"] == 30
    assert t["tags"] == "#돌파" and t["memo"] == "좋았음" and t["rule_followed"] == "O"
    assert t["stop_price"] == 95 and t["r_multiple"] == 2 and t["reviewed_at"]


def test_new_trade_defaults():
    db.insert_trades([make_trade(trade_key="a")])
    t = db.load_trades().iloc[0]
    assert t["tags"] == "" and t["memo"] == "" and t["reviewed_at"] is None


def test_delete_dummy_only():
    db.insert_trades([make_trade(trade_key="a"), make_trade(trade_key="d", source="dummy")])
    assert db.delete_dummy_trades() == 1
    assert list(db.load_trades()["trade_key"]) == ["a"]


def test_events_crud_sorted():
    db.add_event("2026-12-10", "CPI", "상", "")
    db.add_event("2026-12-01", "FOMC", "상", "메모")
    ev = db.load_events()
    assert list(ev["name"]) == ["FOMC", "CPI"]
    db.delete_event(int(ev.iloc[0]["id"]))
    assert list(db.load_events()["name"]) == ["CPI"]


def test_analyses_history_latest_first():
    db.save_analysis("전체", "gemini", "{}", "첫번째")
    db.save_analysis("최근 7일", "openai", "{}", "두번째")
    h = db.load_analyses()
    assert list(h["result"]) == ["두번째", "첫번째"]


def test_migrates_old_schema(tmp_db):
    tmp_db.unlink()
    conn = sqlite3.connect(tmp_db)
    conn.execute("""CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, trade_key TEXT UNIQUE NOT NULL,
        traded_at TEXT NOT NULL, symbol TEXT NOT NULL, market TEXT NOT NULL, side TEXT NOT NULL, entry_price REAL,
        exit_price REAL, qty REAL, pnl REAL NOT NULL, pnl_pct REAL, source TEXT DEFAULT 'okx', tags TEXT DEFAULT '',
        rule_followed TEXT DEFAULT '', memo TEXT DEFAULT '', reviewed_at TEXT)""")
    conn.execute("INSERT INTO trades (trade_key, traded_at, symbol, market, side, pnl, memo) "
                 "VALUES ('old', '2026-01-01 00:00', 'X', 'swap', 'long', 1, '옛 메모')")
    conn.commit()
    conn.close()

    db.init_db()
    db.init_db()  # 두 번 실행해도 안전
    t = db.load_trades()
    assert {"r_multiple", "holding_min", "roe_pct"} <= set(t.columns)
    assert t.iloc[0]["memo"] == "옛 메모"


def test_events_migration_adds_listener_columns(tmp_db):
    tmp_db.unlink()
    conn = sqlite3.connect(tmp_db)
    conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, event_date TEXT NOT NULL, "
                 "name TEXT NOT NULL, importance TEXT NOT NULL, memo TEXT DEFAULT '')")
    conn.execute("INSERT INTO events (event_date, name, importance) VALUES ('2026-01-01', 'CPI', '상')")
    conn.commit()
    conn.close()
    db.init_db()
    ev = db.load_events()
    assert {"event_time", "source", "url"} <= set(ev.columns)
    assert ev.iloc[0]["source"] == "manual"
