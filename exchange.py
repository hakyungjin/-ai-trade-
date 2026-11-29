"""OKX 연동 (ccxt.okx, 읽기 전용) + 테스트용 더미 데이터.

- 조회 API 2개(포지션 히스토리, 체결 히스토리)만 호출. 주문/출금 API는 코드에 없음.
- 키에 거래(trade)·출금(withdraw) 권한이 있으면 조회 자체를 거부.

- USDT 페어만 가져옴 (가격·손익 단위 통일). 코인 마진 선물, ETH-BTC 같은 페어는 건너뜀
- 선물(swap): OKX 포지션 히스토리 = 진입가/청산가/실현손익이 이미 짝지어진 '청산된 포지션' 단위
- 현물(spot): 체결 내역을 주문 단위로 합친 뒤, 매도 시점에 평균단가 대비 손익을 계산 (매수/매도 수수료 반영)
"""
import os
import random
from datetime import datetime, timedelta

import ccxt
import pandas as pd
from dotenv import load_dotenv

from ai_analyzer import calc_r

load_dotenv()

MAX_PAGES = 5  # 페이지당 100건, 최대 500건까지 조회


def _kst(ms) -> str:
    ts = pd.to_datetime(int(ms), unit="ms", utc=True).tz_convert("Asia/Seoul")
    return ts.strftime("%Y-%m-%d %H:%M")


def _pct(entry: float, exit_: float, side: str) -> float:
    if not entry:
        return 0.0
    raw = (exit_ / entry - 1) * 100
    return round(raw if side == "long" else -raw, 2)


def make_okx() -> ccxt.okx:
    load_dotenv(override=True)  # 앱 실행 중 .env 수정해도 반영
    key, secret, passphrase = (
        os.getenv("OKX_API_KEY"), os.getenv("OKX_SECRET"), os.getenv("OKX_PASSPHRASE"),
    )
    if not (key and secret and passphrase):
        raise ValueError(".env에 OKX_API_KEY / OKX_SECRET / OKX_PASSPHRASE를 넣어주세요.")
    ex = ccxt.okx({"apiKey": key, "secret": secret, "password": passphrase, "enableRateLimit": True})
    if os.getenv("OKX_DEMO", "0") == "1":  # OKX 모의투자 계정 키일 때
        ex.set_sandbox_mode(True)
    check_read_only(ex)
    return ex


def check_read_only(ex: ccxt.okx) -> str:
    """키 권한 확인. 'read_only' 외 권한(trade, withdraw)이 있으면 에러."""
    perm = ex.private_get_account_config()["data"][0].get("perm", "")
    extra = [p for p in perm.split(",") if p and p != "read_only"]
    if extra:
        raise PermissionError(
            f"이 OKX API 키에 읽기 외 권한이 있습니다: {', '.join(extra)}. "
            "OKX에서 '읽기(Read)' 권한만 있는 키를 새로 만들어 .env에 넣어주세요."
        )
    return perm


def _paged(call, params: dict, cursor_field: str) -> list[dict]:
    """OKX v5 'after' 커서 페이지네이션 (최신 → 과거)."""
    out, params = [], {**params, "limit": "100"}
    for _ in range(MAX_PAGES):
        data = call(params).get("data", [])
        out.extend(data)
        if len(data) < 100:
            break
        params["after"] = data[-1][cursor_field]
    return out


QUOTE = "USDT"  # 모든 가격·손익은 USDT 기준. 다른 통화로 정산되는 상품은 건너뜀


def is_usdt(inst_id: str) -> bool:
    """USDT 페어만: BTC-USDT(현물), BTC-USDT-SWAP(USDT 마진 선물). BTC-USD-SWAP(코인 마진), ETH-BTC 등은 제외."""
    parts = inst_id.split("-")
    return len(parts) >= 2 and parts[1] == QUOTE


def fetch_swap_trades(ex: ccxt.okx, skipped: set[str] | None = None) -> list[dict]:
    rows = _paged(ex.private_get_account_positions_history, {"instType": "SWAP"}, "uTime")
    trades = []
    for p in rows:
        if not is_usdt(p["instId"]):  # 코인 마진 선물은 손익이 코인 단위라 제외
            if skipped is not None:
                skipped.add(p["instId"])
            continue
        entry, exit_ = float(p.get("openAvgPx") or 0), float(p.get("closeAvgPx") or 0)
        side = p.get("direction") or ("long" if p.get("posSide") == "long" else "short")
        c_ts, u_ts = int(p.get("cTime") or p["uTime"]), int(p["uTime"])
        trades.append({
            "trade_key": f"swap-{p['posId']}-{p['uTime']}",
            "traded_at": _kst(p["uTime"]),
            "symbol": p["instId"],
            "market": "swap",
            "side": side,
            "entry_price": entry,
            "exit_price": exit_,
            "qty": float(p.get("closeTotalPos") or 0),
            "pnl": round(float(p.get("realizedPnl") or 0), 4),
            "pnl_pct": _pct(entry, exit_, side),
            "opened_at": _kst(c_ts),
            "holding_min": round((u_ts - c_ts) / 60000, 1),
            "leverage": float(p.get("lever") or 1),
            "roe_pct": round(float(p.get("pnlRatio") or 0) * 100, 2),  # 증거금 대비 수익률
            "source": "okx",
        })
    return trades


def fetch_spot_trades(ex: ccxt.okx, skipped: set[str] | None = None) -> list[dict]:
    fills = _paged(ex.private_get_trade_fills_history, {"instType": "SPOT"}, "billId")
    if skipped is not None:
        skipped.update(f["instId"] for f in fills if not is_usdt(f["instId"]))
    fills = [f for f in fills if is_usdt(f["instId"])]  # ETH-BTC, BTC-USDC 등은 제외
    if not fills:
        return []
    df = pd.DataFrame(fills)
    for col in ("fee", "feeCcy"):
        if col not in df:
            df[col] = "0" if col == "fee" else ""
    df["px"], df["sz"], df["ts"] = df["fillPx"].astype(float), df["fillSz"].astype(float), df["ts"].astype(int)
    df["fee"] = pd.to_numeric(df["fee"], errors="coerce").fillna(0.0)  # OKX: 수수료는 음수
    df["notional"] = df["px"] * df["sz"]
    base, quote = df["instId"].str.split("-").str[0], df["instId"].str.split("-").str[1]
    df["fee_base"] = df["fee"].where(df["feeCcy"] == base, 0.0)
    df["fee_quote"] = df["fee"].where(df["feeCcy"] == quote, 0.0)
    # 부분 체결들을 주문 단위로 합치기
    orders = (
        df.groupby(["ordId", "instId", "side"], as_index=False)
        .agg(sz=("sz", "sum"), notional=("notional", "sum"), ts=("ts", "max"),
             fee_base=("fee_base", "sum"), fee_quote=("fee_quote", "sum"))
        .sort_values("ts")
    )
    orders["px"] = orders["notional"] / orders["sz"]

    book: dict[str, list[float]] = {}  # instId -> [보유수량, 평균단가(수수료 포함), 첫 매수 시각]
    trades = []
    for o in orders.itertuples():
        qty, avg, open_ts = book.get(o.instId, [0.0, 0.0, 0])
        if o.side == "buy":
            got = o.sz + o.fee_base             # 매수 수수료가 코인으로 빠지면 받은 수량 감소
            cost = o.notional - o.fee_quote     # USDT로 빠지면 원가 증가
            new_qty = qty + got
            book[o.instId] = [new_qty, (qty * avg + cost) / new_qty, open_ts if qty > 1e-12 else o.ts]
            continue
        matched = min(o.sz, qty)
        if matched <= 0:  # 조회 기간 이전에 산 물량 → 평단을 모르니 건너뜀
            continue
        book[o.instId] = [qty - matched, avg, open_ts]
        proceeds = o.px * matched + o.fee_quote * (matched / o.sz)  # 매도 수수료 차감
        trades.append({
            "trade_key": f"spot-{o.ordId}",
            "traded_at": _kst(o.ts),
            "symbol": o.instId,
            "market": "spot",
            "side": "long",
            "entry_price": round(avg, 8),
            "exit_price": round(o.px, 8),
            "qty": matched,
            "pnl": round(proceeds - avg * matched, 4),
            "pnl_pct": _pct(avg, o.px, "long"),
            "opened_at": _kst(open_ts),
            "holding_min": round((o.ts - open_ts) / 60000, 1),
            "leverage": 1.0,
            "roe_pct": _pct(avg, o.px, "long"),
            "source": "okx",
        })
    return trades


def fetch_okx_trades(include_spot: bool = True, include_swap: bool = True) -> tuple[list[dict], list[str]]:
    """(USDT 매매 목록, 건너뛴 USDT 외 상품 목록)."""
    ex = make_okx()
    trades: list[dict] = []
    skipped: set[str] = set()
    if include_swap:
        trades += fetch_swap_trades(ex, skipped)
    if include_spot:
        trades += fetch_spot_trades(ex, skipped)
    return trades, sorted(skipped)


# ---------- 더미 데이터 ----------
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
    d = lambda k: (today - timedelta(days=k)).isoformat()  # noqa: E731
    return [
        (d(3), "미국 CPI 발표", "상", "예상치 상회 시 하락 주의"),
        (d(10), "FOMC 금리 결정", "상", "파월 기자회견"),
        (d(17), "ARB 토큰 언락", "중", "유통량 대비 2%"),
        (d(24), "미국 고용지표(NFP)", "중", ""),
    ]
