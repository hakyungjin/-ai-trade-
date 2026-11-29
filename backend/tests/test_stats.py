import pandas as pd
import pytest
from conftest import trades_df

from app.services.analytics import _risk, _summary, calc_r, compute_stats, event_dates


# ---------- calc_r ----------
@pytest.mark.parametrize("entry, exit_, side, stop, expected", [
    (100, 110, "long", 95, 2.0),      # +10 / 리스크 5
    (100, 95, "long", 95, -1.0),      # 정확히 손절
    (100, 90, "long", 95, -2.0),      # 손절 초과
    (100, 90, "short", 105, 2.0),     # 숏 +10 / 리스크 5
    (100, 108, "short", 104, -2.0),
])
def test_calc_r(entry, exit_, side, stop, expected):
    assert calc_r(entry, exit_, side, stop) == expected


@pytest.mark.parametrize("side, stop", [("long", 105), ("short", 95), ("long", 100), ("long", None), ("long", 0)])
def test_calc_r_invalid_stop_returns_none(side, stop):
    assert calc_r(100, 110, side, stop) is None


# ---------- _summary ----------
def test_summary_basic():
    df = trades_df([{"pnl": 30}, {"pnl": 10}, {"pnl": -10}, {"pnl": -30}])
    s = _summary(df)
    assert s["trades"] == 4
    assert s["win_rate"] == 50.0
    assert s["avg_win"] == 20 and s["avg_loss"] == -20
    assert s["payoff_ratio"] == 1.0
    assert s["total_pnl"] == 0


def test_summary_no_losses_payoff_none():
    s = _summary(trades_df([{"pnl": 5}, {"pnl": 7}]))
    assert s["win_rate"] == 100.0 and s["payoff_ratio"] is None


def test_summary_breakeven_not_counted_as_win():
    s = _summary(trades_df([{"pnl": 0}, {"pnl": 10}]))
    assert s["win_rate"] == 50.0


def test_summary_empty():
    s = _summary(pd.DataFrame(columns=["pnl"]))
    assert s["trades"] == 0 and s["payoff_ratio"] is None


def test_summary_r_and_holding_only_use_filled_values():
    df = trades_df([
        {"pnl": 10, "r_multiple": 2.0, "holding_min": 10},
        {"pnl": -5, "r_multiple": -1.0, "holding_min": 30},
        {"pnl": 1, "holding_min": 100},
    ])
    s = _summary(df)
    assert s["avg_r"] == 0.5 and s["r_trades"] == 2
    assert s["avg_holding_min"] == 30  # 중앙값


# ---------- _risk ----------
def test_risk_streak_and_drawdown():
    pnls = [10, -5, -5, -5, 20, -3, -40, 50]
    df = trades_df([{"pnl": p, "traded_at": f"2026-11-{i + 1:02d} 10:00"} for i, p in enumerate(pnls)])
    r = _risk(df.sample(frac=1, random_state=1))  # 순서 섞어도 시간순으로 계산해야 함
    assert r["max_consecutive_losses"] == 3
    # 누적: 10,5,0,-5,15,12,-28,22 → 고점 15에서 -28 = -43
    assert r["max_drawdown"] == -43


def test_risk_stop_overrun():
    df = trades_df([{"pnl": -1, "r_multiple": -1.0}, {"pnl": -2, "r_multiple": -1.5}, {"pnl": 3, "r_multiple": 3.0}])
    r = _risk(df)
    assert r["stop_overrun_trades"] == 1
    assert r["total_r"] == 0.5


# ---------- event_dates ----------
def test_event_dates_next_day_and_high_only():
    ev = pd.DataFrame([
        {"event_date": "2026-11-30", "importance": "상"},
        {"event_date": "2026-11-10", "importance": "하"},
    ])
    assert event_dates(ev, include_next_day=False) == {"2026-11-30", "2026-11-10"}
    assert event_dates(ev, include_next_day=True) == {"2026-11-30", "2026-12-01", "2026-11-10", "2026-11-11"}
    assert event_dates(ev, include_next_day=False, high_only=True) == {"2026-11-30"}
    assert event_dates(pd.DataFrame(), include_next_day=True) == set()


# ---------- compute_stats ----------
def test_compute_stats_groups():
    df = trades_df([
        {"pnl": 10, "tags": "#돌파 #지지저항", "side": "long", "traded_at": "2026-11-10 23:00", "holding_min": 5},
        {"pnl": -20, "tags": "#뇌동매매", "side": "short", "traded_at": "2026-11-11 02:00", "holding_min": 300,
         "rule_followed": "X"},
        {"pnl": 5, "tags": "#돌파", "side": "long", "traded_at": "2026-11-20 10:00", "holding_min": 2000,
         "rule_followed": "O"},
    ])
    ev = pd.DataFrame([{"event_date": "2026-11-10", "importance": "상"}])
    st = compute_stats(df, ev, include_next_day=True)

    tags = {r["key"]: r for r in st["by_tag"]}
    assert tags["#돌파"]["trades"] == 2 and tags["#돌파"]["total_pnl"] == 15  # 태그 2개 달린 매매는 양쪽에 집계
    assert tags["#지지저항"]["trades"] == 1
    assert st["by_tag"][0]["key"] == "#뇌동매매"  # 손익 낮은 순

    rules = {r["key"]: r["trades"] for r in st["by_rule"]}
    assert rules == {"O": 1, "X": 1, "미입력": 1}

    ev_stats = st["event_vs_normal"]
    assert ev_stats["event_day"]["trades"] == 2  # 당일 + 익일 새벽
    assert ev_stats["normal_day"]["trades"] == 1

    st_same_day = compute_stats(df, ev, include_next_day=False)
    assert st_same_day["event_vs_normal"]["event_day"]["trades"] == 1

    buckets = [r["key"] for r in st["by_holding_time"]]
    assert buckets == ["1) 15분 미만", "4) 4시간~1일", "5) 1일 이상"]  # 빈 구간은 제외


def test_compute_stats_empty():
    assert compute_stats(pd.DataFrame(), pd.DataFrame())["overall"]["trades"] == 0


def test_compute_stats_is_json_serializable():
    import json
    df = trades_df([{"pnl": 1, "holding_min": 10, "tags": "#a"}, {"pnl": -1, "holding_min": 100}])
    json.dumps(compute_stats(df, pd.DataFrame()), ensure_ascii=False)
