"""API 키 없이 화면·기능을 확인하기 위한 더미/샘플 데이터."""
import random
from datetime import datetime, timedelta

from app.services.analytics import calc_r
from app.services.okx import _pct, parse_balance, parse_positions

# ---------- 더미 매매 ----------
DUMMY_TAGS = ["#돌파", "#지지저항", "#뇌동매매", "#추세추종", "#역추세", "#뉴스매매"]
DUMMY_MEMOS = [
    "손절 라인 지킴", "익절 너무 빨리 함", "FOMC 직전 진입, 변동성에 털림", "물타기 하다 손실 키움",
    "계획대로 분할 익절", "급등 보고 추격 매수", "지지선 확인 후 진입, 좋았음", "",
]
DUMMY_PRICES = {"BTC-USDT-SWAP": 95000, "ETH-USDT-SWAP": 3400, "SOL-USDT-SWAP": 180, "BTC-USDT": 95000}


def make_dummy_trades(n: int = 30) -> list[dict]:
    now = datetime.now()
    trades = []
    for _ in range(n):
        symbol = random.choice(list(DUMMY_PRICES))
        market = "swap" if symbol.endswith("SWAP") else "spot"
        side = random.choice(["long", "short"]) if market == "swap" else "long"
        entry = DUMMY_PRICES[symbol] * random.uniform(0.9, 1.1)
        move = random.gauss(0.002, 0.02)  # 평균 +0.2%, 표준편차 2%
        exit_ = entry * (1 + move if side == "long" else 1 - move)
        qty = round(random.uniform(500, 3000) / entry, 4)
        pnl = (exit_ - entry) * qty * (1 if side == "long" else -1)
        when = now - timedelta(days=random.randint(0, 30), hours=random.randint(0, 23))
        holding = round(10 ** random.uniform(0.5, 3.5), 1)  # 약 3분 ~ 2일
        lev = random.choice([3, 5, 10]) if market == "swap" else 1
        reviewed = random.random() < 0.7
        tag = random.choice(DUMMY_TAGS) if reviewed else ""
        stop = entry * (1 - random.uniform(0.005, 0.02) * (1 if side == "long" else -1)) if reviewed else None
        trades.append({
            "trade_key": f"dummy-{when.timestamp():.0f}-{random.randint(0, 10**9)}",
            "traded_at": when.strftime("%Y-%m-%d %H:%M"),
            "symbol": symbol,
            "market": market,
            "side": side,
            "entry_price": round(entry, 4),
            "exit_price": round(exit_, 4),
            "qty": qty,
            "pnl": round(pnl, 2),
            "pnl_pct": _pct(entry, exit_, side),
            "opened_at": (when - timedelta(minutes=holding)).strftime("%Y-%m-%d %H:%M"),
            "holding_min": holding,
            "leverage": float(lev),
            "roe_pct": round(_pct(entry, exit_, side) * lev, 2),
            "stop_price": round(stop, 4) if stop else None,
            "r_multiple": calc_r(entry, exit_, side, stop),
            "source": "dummy",
            "tags": tag,
            "rule_followed": ("X" if tag == "#뇌동매매" else random.choice(["O", "O", "X"])) if reviewed else "",
            "memo": random.choice(DUMMY_MEMOS) if reviewed else "",
            "reviewed_at": when.strftime("%Y-%m-%d %H:%M") if reviewed else None,
        })
    return trades


def make_sample_events() -> list[tuple]:
    today = datetime.now().date()
    d = lambda k: (today - timedelta(days=k)).isoformat()
    return [
        (d(3), "미국 CPI 발표", "상", "예상치 상회 시 하락 주의"),
        (d(10), "FOMC 금리 결정", "상", "파월 기자회견"),
        (d(17), "ARB 토큰 언락", "중", "유통량 대비 2%"),
        (d(24), "미국 고용지표(NFP)", "중", ""),
    ]


# ---------- 샘플 포지션 ----------
def make_demo_positions() -> dict:
    """키 없이 화면 확인용 샘플 (매번 가격이 조금씩 움직임)."""
    now_ms = int(datetime.now().timestamp() * 1000)
    rows = []
    for inst, side, avg, lev, ctr, hours in (
        ("BTC-USDT-SWAP", "long", 95200, 10, 12, 5), ("ETH-USDT-SWAP", "short", 3420, 5, 30, 26),
        ("SOL-USDT-SWAP", "long", 182.4, 3, 8, 0.6),
    ):
        mark = avg * (1 + random.uniform(-0.02, 0.02))
        ct_val = {"BTC": 0.01, "ETH": 0.1, "SOL": 1}[inst.split("-")[0]]
        qty = ctr * ct_val
        upl = (mark - avg) * qty * (1 if side == "long" else -1)
        margin = avg * qty / lev
        liq = avg * (1 - 0.9 / lev) if side == "long" else avg * (1 + 0.9 / lev)
        rows.append({"instId": inst, "posSide": side, "pos": str(ctr), "avgPx": str(avg), "markPx": str(mark),
                     "liqPx": str(liq), "upl": str(upl), "uplRatio": str(upl / margin), "lever": str(lev),
                     "mgnMode": "cross", "margin": str(margin), "notionalUsd": str(mark * qty),
                     "cTime": str(int(now_ms - hours * 3_600_000))})
    positions, _ = parse_positions(rows, now_ms)
    balance = parse_balance({"totalEq": "12850.4", "details": [
        {"ccy": "USDT", "eq": "8120.55", "availBal": "6012.3", "eqUsd": "8120.55"},
        {"ccy": "BTC", "eq": "0.035", "eqUsd": str(0.035 * 95800), "accAvgPx": "91000",
         "spotUpl": str(0.035 * 4800), "spotUplRatio": "0.0527"},
        {"ccy": "DOGE", "eq": "3", "eqUsd": "0.4"},
    ]})
    return {"positions": positions, "skipped_non_usdt": [],
            "account": {**{k: v for k, v in balance.items() if k != "spot"},
                        "upl_total": round(sum(p["upl"] for p in positions), 2)},
            "spot": balance["spot"], "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "demo": True}
