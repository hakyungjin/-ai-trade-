"""현재 포지션 / 잔고 파싱 + API 테스트 (OKX는 가짜 응답)."""
import pytest
from fastapi.testclient import TestClient

from app.main import app as api_app
from app.services import okx
from app.services.okx import parse_balance, parse_positions

NOW = 1_764_400_000_000
H = 3_600_000


def pos(**kw):
    base = {"instId": "BTC-USDT-SWAP", "posSide": "long", "pos": "10", "avgPx": "100", "markPx": "110",
            "liqPx": "60", "upl": "100", "uplRatio": "0.5", "lever": "10", "mgnMode": "cross", "margin": "200",
            "notionalUsd": "1100", "cTime": str(NOW - 2 * H)}
    base.update(kw)
    return base


def test_long_position_fields():
    [p], skipped = parse_positions([pos()], NOW)
    assert skipped == []
    assert p["side"] == "long" and p["contracts"] == 10 and p["notional"] == 1100
    assert p["upl"] == 100 and p["roe_pct"] == 50 and p["leverage"] == 10
    assert p["liq_distance_pct"] == pytest.approx(45.45, abs=0.01)  # (110-60)/110
    assert p["holding_min"] == 120


def test_net_mode_negative_size_is_short():
    [p], _ = parse_positions([pos(posSide="net", pos="-3", markPx="90", liqPx="150")], NOW)
    assert p["side"] == "short" and p["contracts"] == 3
    assert p["liq_distance_pct"] == pytest.approx(66.67, abs=0.01)  # (150-90)/90


def test_skips_zero_and_non_usdt_and_sorts_by_size():
    rows = [pos(instId="ETH-USDT-SWAP", notionalUsd="500"), pos(pos="0"), pos(instId="BTC-USD-SWAP"),
            pos(notionalUsd="-2000")]
    out, skipped = parse_positions(rows, NOW)
    assert [p["symbol"] for p in out] == ["BTC-USDT-SWAP", "ETH-USDT-SWAP"]
    assert out[0]["notional"] == 2000
    assert skipped == ["BTC-USD-SWAP"]


def test_missing_liq_price():
    [p], _ = parse_positions([pos(liqPx="")], NOW)
    assert p["liq_price"] is None and p["liq_distance_pct"] is None


def test_balance_summary_and_spot_holdings():
    b = parse_balance({"totalEq": "1234.567", "details": [
        {"ccy": "USDT", "eq": "800", "availBal": "650.5", "eqUsd": "800"},
        {"ccy": "BTC", "eq": "0.01", "eqUsd": "950", "accAvgPx": "90000", "spotUpl": "50", "spotUplRatio": "0.0555"},
        {"ccy": "ETH", "eq": "0.5", "eqUsd": "1700"},
        {"ccy": "DOGE", "eq": "2", "eqUsd": "0.3"},  # 먼지 잔고
    ]})
    assert b["total_equity"] == 1234.57 and b["usdt_equity"] == 800 and b["usdt_available"] == 650.5
    assert [x["coin"] for x in b["spot"]] == ["ETH", "BTC"]  # 평가액 큰 순, USDT·먼지 제외
    btc = b["spot"][1]
    assert btc["avg_price"] == 90000 and btc["upl"] == 50 and btc["upl_pct"] == 5.55
    assert b["spot"][0]["avg_price"] is None and b["spot"][0]["upl_pct"] is None


def test_fetch_positions_uses_read_only_endpoints(monkeypatch):
    calls = []

    class Fake:
        def private_get_account_positions(self, params):
            calls.append(("positions", params))
            return {"data": [pos()]}

        def private_get_account_balance(self):
            calls.append(("balance", None))
            return {"data": [{"totalEq": "100", "details": []}]}

    monkeypatch.setattr(okx, "make_okx", lambda: Fake())
    r = okx.fetch_positions()
    assert [c[0] for c in calls] == ["positions", "balance"]
    assert r["account"]["upl_total"] == 100 and len(r["positions"]) == 1


def test_api_positions_without_key_is_400():
    r = TestClient(api_app).get("/api/positions")
    assert r.status_code == 400 and "OKX_API_KEY" in r.json()["detail"]


def test_api_positions_demo():
    r = TestClient(api_app).get("/api/positions?demo=true").json()
    assert r["demo"] is True and len(r["positions"]) == 3 and r["spot"][0]["coin"] == "BTC"
    assert {p["side"] for p in r["positions"]} == {"long", "short"}
    assert all(p["liq_distance_pct"] > 0 for p in r["positions"])


def test_api_positions_okx_error_is_502(monkeypatch):
    monkeypatch.setattr(okx, "fetch_positions", lambda: (_ for _ in ()).throw(ConnectionError("timeout")))
    r = TestClient(api_app).get("/api/positions")
    assert r.status_code == 502 and "timeout" in r.json()["detail"]
