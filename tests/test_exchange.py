import pytest

import exchange


class FakeOKX:
    """OKX 응답 흉내. pages: 엔드포인트별 응답 페이지 리스트."""

    def __init__(self, perm="read_only", positions=None, fills=None):
        self.perm = perm
        self.positions = positions or [[]]
        self.fills = fills or [[]]
        self.calls = []

    def private_get_account_config(self):
        return {"data": [{"perm": self.perm}]}

    def private_get_account_positions_history(self, params):
        self.calls.append(("positions", dict(params)))
        return {"data": self.positions[len([c for c in self.calls if c[0] == "positions"]) - 1]}

    def private_get_trade_fills_history(self, params):
        self.calls.append(("fills", dict(params)))
        return {"data": self.fills[len([c for c in self.calls if c[0] == "fills"]) - 1]}


def fill(ord_id, inst, side, px, sz, ts, fee="0", fee_ccy="USDT"):
    return {"ordId": ord_id, "instId": inst, "side": side, "fillPx": str(px), "fillSz": str(sz),
            "ts": str(ts), "fee": str(fee), "feeCcy": fee_ccy, "billId": f"b{ts}"}


MIN = 60_000


# ---------- 읽기 전용 체크 ----------
def test_read_only_key_passes():
    assert exchange.check_read_only(FakeOKX("read_only")) == "read_only"


@pytest.mark.parametrize("perm", ["read_only,trade", "read_only,withdraw", "read_only,trade,withdraw", "trade"])
def test_key_with_extra_permission_is_blocked(perm):
    with pytest.raises(PermissionError):
        exchange.check_read_only(FakeOKX(perm))


def test_make_okx_requires_env():
    with pytest.raises(ValueError):
        exchange.make_okx()


def test_no_trading_endpoints_in_code():
    """주문/출금 API를 호출하는 코드가 없어야 함."""
    src = open(exchange.__file__, encoding="utf-8").read()
    for bad in ("create_order", "private_post", "withdraw(", "cancel_order", "edit_order"):
        assert bad not in src


# ---------- 선물 ----------
def test_swap_parsing():
    pos = {"posId": "p1", "cTime": str(1_000 * MIN), "uTime": str(1_090 * MIN), "instId": "BTC-USDT-SWAP",
           "direction": "short", "openAvgPx": "100", "closeAvgPx": "90", "closeTotalPos": "2",
           "realizedPnl": "19.5", "lever": "10", "pnlRatio": "0.975"}
    [t] = exchange.fetch_swap_trades(FakeOKX(positions=[[pos]]))
    assert t["side"] == "short"
    assert t["pnl"] == 19.5
    assert t["pnl_pct"] == 10.0          # 숏: 100 → 90 = +10%
    assert t["roe_pct"] == 97.5
    assert t["leverage"] == 10
    assert t["holding_min"] == 90
    assert t["trade_key"] == f"swap-p1-{1_090 * MIN}"


def test_pagination_uses_after_cursor():
    page1 = [{"posId": str(i), "uTime": str(10_000 - i), "instId": "BTC-USDT-SWAP", "direction": "long",
              "openAvgPx": "1", "closeAvgPx": "1"} for i in range(100)]
    page2 = [{"posId": "last", "uTime": "1", "instId": "BTC-USDT-SWAP", "direction": "long", "openAvgPx": "1", "closeAvgPx": "1"}]
    fake = FakeOKX(positions=[page1, page2])
    assert len(exchange.fetch_swap_trades(fake)) == 101
    assert "after" not in fake.calls[0][1]
    assert fake.calls[1][1]["after"] == page1[-1]["uTime"]


# ---------- 현물 ----------
def test_spot_average_cost_and_partial_fills():
    fills = [
        fill("a", "ETH-USDT", "buy", 100, 1, 1 * MIN),
        fill("a", "ETH-USDT", "buy", 110, 1, 2 * MIN),   # 같은 주문 부분체결 → 평단 105
        fill("b", "ETH-USDT", "sell", 120, 0.5, 30 * MIN),
        fill("b", "ETH-USDT", "sell", 120, 1.0, 31 * MIN),
    ]
    [t] = exchange.fetch_spot_trades(FakeOKX(fills=[fills]))
    assert t["entry_price"] == 105
    assert t["exit_price"] == 120
    assert t["qty"] == 1.5
    assert t["pnl"] == pytest.approx(22.5)
    assert t["holding_min"] == 29  # 주문 시각 = 마지막 체결 시각: 매수 완료(2분) ~ 매도 완료(31분)


def test_spot_fees():
    fills = [
        fill("a", "ETH-USDT", "buy", 100, 1, 1, fee="-0.001", fee_ccy="ETH"),   # 받은 수량 0.999
        fill("b", "ETH-USDT", "sell", 120, 0.999, 2, fee="-0.12", fee_ccy="USDT"),
    ]
    [t] = exchange.fetch_spot_trades(FakeOKX(fills=[fills]))
    # 원가 100, 매도대금 119.88 - 0.12 = 119.76 → 19.76
    assert t["pnl"] == pytest.approx(19.76)
    assert t["entry_price"] == pytest.approx(100 / 0.999)


def test_spot_sell_without_known_buy_is_skipped():
    fills = [fill("x", "SOL-USDT", "sell", 5, 1, 1)]
    assert exchange.fetch_spot_trades(FakeOKX(fills=[fills])) == []


def test_spot_oversell_only_matches_known_qty():
    fills = [fill("a", "SOL-USDT", "buy", 10, 1, 1), fill("b", "SOL-USDT", "sell", 12, 3, 2)]
    [t] = exchange.fetch_spot_trades(FakeOKX(fills=[fills]))
    assert t["qty"] == 1 and t["pnl"] == pytest.approx(2)


def test_spot_holding_resets_after_flat():
    fills = [
        fill("a", "BTC-USDT", "buy", 100, 1, 0),
        fill("b", "BTC-USDT", "sell", 110, 1, 10 * MIN),      # 전량 매도 → 포지션 0
        fill("c", "BTC-USDT", "buy", 100, 1, 100 * MIN),
        fill("d", "BTC-USDT", "sell", 90, 1, 105 * MIN),
    ]
    t1, t2 = exchange.fetch_spot_trades(FakeOKX(fills=[fills]))
    assert t1["holding_min"] == 10 and t2["holding_min"] == 5
    assert t2["pnl"] == pytest.approx(-10)


def test_spot_missing_fee_columns():
    fills = [{"ordId": "a", "instId": "X-USDT", "side": "buy", "fillPx": "1", "fillSz": "1", "ts": "1", "billId": "1"},
             {"ordId": "b", "instId": "X-USDT", "side": "sell", "fillPx": "2", "fillSz": "1", "ts": "2", "billId": "2"}]
    [t] = exchange.fetch_spot_trades(FakeOKX(fills=[fills]))
    assert t["pnl"] == 1


# ---------- 더미 ----------
def test_dummy_trades_are_consistent():
    rows = exchange.make_dummy_trades(50)
    assert len(rows) == 50 and len({r["trade_key"] for r in rows}) == 50
    for r in rows:
        sign = 1 if r["side"] == "long" else -1
        assert (r["pnl"] >= 0) == (sign * (r["exit_price"] - r["entry_price"]) >= 0) or abs(r["pnl"]) < 0.01
        assert (r["reviewed_at"] is None) == (r["tags"] == "")
        if r["market"] == "spot":
            assert r["side"] == "long" and r["leverage"] == 1


# ---------- USDT 통일 ----------
@pytest.mark.parametrize("inst, ok", [
    ("BTC-USDT", True), ("BTC-USDT-SWAP", True), ("BTC-USD-SWAP", False), ("ETH-BTC", False),
    ("BTC-USDC", False), ("BTC-USDC-SWAP", False), ("BTC", False),
])
def test_is_usdt(inst, ok):
    assert exchange.is_usdt(inst) is ok


def test_swap_skips_coin_margined():
    pos = lambda inst: {"posId": inst, "uTime": "1", "instId": inst, "direction": "long",  # noqa: E731
                        "openAvgPx": "1", "closeAvgPx": "2", "realizedPnl": "0.01"}
    skipped = set()
    trades = exchange.fetch_swap_trades(FakeOKX(positions=[[pos("BTC-USDT-SWAP"), pos("BTC-USD-SWAP")]]), skipped)
    assert [t["symbol"] for t in trades] == ["BTC-USDT-SWAP"]
    assert skipped == {"BTC-USD-SWAP"}


def test_spot_skips_non_usdt_pairs_before_cost_basis():
    fills = [
        fill("a", "ETH-BTC", "buy", 0.05, 1, 1, fee_ccy="ETH"),
        fill("b", "ETH-BTC", "sell", 0.06, 1, 2, fee_ccy="BTC"),
        fill("c", "ETH-USDT", "buy", 100, 1, 3),
        fill("d", "ETH-USDT", "sell", 110, 1, 4),
    ]
    skipped = set()
    [t] = exchange.fetch_spot_trades(FakeOKX(fills=[fills]), skipped)
    assert t["symbol"] == "ETH-USDT" and t["pnl"] == pytest.approx(10)
    assert skipped == {"ETH-BTC"}


def test_fetch_okx_trades_returns_skipped(monkeypatch):
    fake = FakeOKX(positions=[[{"posId": "1", "uTime": "1", "instId": "BTC-USD-SWAP", "direction": "long",
                                "openAvgPx": "1", "closeAvgPx": "2"}]],
                   fills=[[fill("a", "BTC-USDC", "buy", 1, 1, 1)]])
    monkeypatch.setattr(exchange, "make_okx", lambda: fake)
    trades, skipped = exchange.fetch_okx_trades()
    assert trades == [] and skipped == ["BTC-USD-SWAP", "BTC-USDC"]


def test_dummy_trades_are_usdt_only():
    assert all(exchange.is_usdt(t["symbol"]) for t in exchange.make_dummy_trades(30))
