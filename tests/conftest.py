import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ai_analyzer  # noqa: E402
import db  # noqa: E402
import exchange  # noqa: E402
import listener  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    """모든 테스트는 임시 DB 사용 (실제 trading.db 안 건드림)."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    return tmp_path / "test.db"


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    """로컬 .env가 테스트 환경변수를 덮어쓰지 않게."""
    monkeypatch.setattr(ai_analyzer, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(exchange, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(listener, "load_dotenv", lambda *a, **k: None)
    for k in ("AI_PROVIDER", "GEMINI_API_KEY", "OPENAI_API_KEY", "OKX_API_KEY", "OKX_SECRET", "OKX_PASSPHRASE",
              "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "LISTENER_AI", "LISTENER_ALERT_LEVELS",
              "LISTENER_MAX_AGE_MIN", "LISTENER_EXTRA_FEEDS", "TREE_API_KEY", "LISTENER_WS"):
        monkeypatch.delenv(k, raising=False)


def make_trade(**kw) -> dict:
    base = {
        "trade_key": kw.pop("trade_key", f"t-{len(kw)}-{id(kw)}"),
        "traded_at": "2026-11-10 12:00", "symbol": "BTC-USDT-SWAP", "market": "swap", "side": "long",
        "entry_price": 100.0, "exit_price": 110.0, "qty": 1.0, "pnl": 10.0, "pnl_pct": 10.0,
        "source": "okx",
    }
    base.update(kw)
    return base


def trades_df(rows: list[dict]) -> pd.DataFrame:
    """compute_stats 입력용 DataFrame (DB 컬럼 기본값 채움)."""
    defaults = {"tags": "", "rule_followed": "", "memo": "", "holding_min": None, "r_multiple": None}
    return pd.DataFrame([{**defaults, **make_trade(**r)} for r in rows])
