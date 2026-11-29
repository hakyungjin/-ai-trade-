"""OKX 코인 매매일지 + 복기 + 빅이벤트 캘린더 + AI 해석.

실행: streamlit run app.py
"""
import json
from datetime import date, timedelta

import pandas as pd
import streamlit as st

import db
from ai_analyzer import compute_stats, event_dates, run_ai_analysis
from exchange import fetch_okx_trades, make_dummy_trades, make_sample_events

st.set_page_config(page_title="OKX 매매일지", page_icon="📒", layout="wide")
db.init_db()

PRESET_TAGS = ["#돌파", "#지지저항", "#추세추종", "#역추세", "#뉴스매매", "#뇌동매매"]
TRADE_COLS = {
    "traded_at": "날짜", "symbol": "종목", "side": "방향", "entry_price": "진입가",
    "exit_price": "청산가", "pnl": "손익", "pnl_pct": "수익률(%)",
    "tags": "태그", "rule_followed": "원칙", "memo": "메모",
}
STAT_COLS = {
    "trades": "매매수", "win_rate": "승률(%)", "payoff_ratio": "손익비",
    "avg_win": "평균이익", "avg_loss": "평균손실", "total_pnl": "총손익",
}
PERIODS = {"전체": None, "최근 7일": 7, "최근 30일": 30, "최근 90일": 90}


def color_pnl(v):
    return f"color: {'#d33' if v < 0 else '#1a7f37'}" if isinstance(v, (int, float)) else ""


def stat_table(rows: list[dict] | dict) -> pd.DataFrame:
    if isinstance(rows, dict):
        df = pd.DataFrame(rows).T
    else:
        df = pd.DataFrame(rows).set_index("key")
    return df.rename(columns=STAT_COLS)


# ---------- 사이드바: 전체 탭 공통 필터 ----------
with st.sidebar:
    st.header("필터")
    period = st.selectbox("기간", list(PERIODS))
    market_filter = st.multiselect("시장", ["swap", "spot"], default=["swap", "spot"])
    st.caption("탭 1 목록, 탭 3 통계/AI 분석에 적용됩니다.")


def filtered_trades() -> pd.DataFrame:
    df = db.load_trades()
    if df.empty:
        return df
    df = df[df["market"].isin(market_filter)]
    if PERIODS[period]:
        since = (date.today() - timedelta(days=PERIODS[period])).isoformat()
        df = df[df["traded_at"] >= since]
    return df


st.title("📒 OKX 매매일지 · 복기 · 빅이벤트 · AI 해석")
tab1, tab2, tab3 = st.tabs(["매매일지 & 복기", "빅이벤트 캘린더", "수치 기반 AI 해석"])

# ======================= 탭 1: 매매일지 & 복기 =======================
with tab1:
    c1, c2, c3, c4 = st.columns([2, 2, 1.5, 1.5])
    with c1:
        markets = st.multiselect("불러올 시장", ["swap", "spot"], default=["swap", "spot"])
    with c2:
        st.write("")
        if st.button("OKX 거래내역 불러오기", type="primary", width="stretch"):
            try:
                with st.spinner("OKX 조회 중..."):
                    rows = fetch_okx_trades("spot" in markets, "swap" in markets)
                st.success(f"조회 {len(rows)}건 / 신규 저장 {db.insert_trades(rows)}건")
            except Exception as e:  # noqa: BLE001
                st.error(f"OKX 조회 실패: {e}")
    with c3:
        st.write("")
        if st.button("더미 데이터 추가", width="stretch"):
            st.success(f"더미 {db.insert_trades(make_dummy_trades(30))}건 추가")
    with c4:
        st.write("")
        if st.button("더미 데이터 삭제", width="stretch"):
            st.info(f"더미 {db.delete_dummy_trades()}건 삭제")

    trades = filtered_trades()
    if trades.empty:
        st.info("매매 내역이 없습니다. OKX에서 불러오거나 더미 데이터를 추가하세요. (사이드바 필터도 확인)")
    else:
        unreviewed = trades[trades["reviewed_at"].isna()]
        k1, k2, k3 = st.columns(3)
        k1.metric("매매", f"{len(trades)}건")
        k2.metric("복기 안 한 매매", f"{len(unreviewed)}건")
        k3.metric("기간 손익", f"{trades['pnl'].sum():+,.2f}")

        only_todo = st.toggle("복기 안 한 매매만 보기", value=False)
        view = unreviewed if only_todo else trades
        st.dataframe(
            view[list(TRADE_COLS)].rename(columns=TRADE_COLS).style.map(color_pnl, subset=["손익", "수익률(%)"]),
            width="stretch", hide_index=True, height=320,
        )
        st.download_button(
            "CSV 다운로드", trades.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"trades_{date.today()}.csv", mime="text/csv",
        )

        st.subheader("✍️ 복기 작성")
        if view.empty:
            st.success("모든 매매 복기 완료 👍")
        else:
            labels = {
                r.id: f"{r.traded_at} | {r.symbol} | {r.side} | {r.pnl:+,.2f}" + (" ✅" if r.reviewed_at else "")
                for r in view.itertuples()
            }
            trade_id = st.selectbox("복기할 매매 선택", list(labels), format_func=labels.get)
            t = view[view["id"] == trade_id].iloc[0]
            st.caption(
                f"진입 {t['entry_price']:,} → 청산 {t['exit_price']:,} | 수량 {t['qty']} | "
                f"손익 {t['pnl']:+,.2f} ({t['pnl_pct']:+.2f}%) | {t['market']}"
            )

            with st.form(f"review_{trade_id}"):
                saved_tags = (t["tags"] or "").split()
                tags = st.multiselect("진입 근거 태그", sorted(set(PRESET_TAGS + saved_tags)), default=saved_tags)
                extra = st.text_input("태그 직접 추가 (공백 구분, 예: #눌림목 #스캘핑)")
                rule_opts = ["O", "X", "미입력"]
                rule = st.radio(
                    "원칙 준수 여부", rule_opts, horizontal=True,
                    index=rule_opts.index(t["rule_followed"]) if t["rule_followed"] in ("O", "X") else 2,
                )
                memo = st.text_input("한 줄 메모", value=t["memo"] or "")
                if st.form_submit_button("복기 저장", type="primary"):
                    extra_tags = [x if x.startswith("#") else f"#{x}" for x in extra.split()]
                    all_tags = " ".join(dict.fromkeys(tags + extra_tags))
                    db.save_review(int(trade_id), all_tags, "" if rule == "미입력" else rule, memo.strip())
                    st.success("복기 저장 완료")
                    st.rerun()

# ======================= 탭 2: 빅이벤트 캘린더 =======================
with tab2:
    events = db.load_events()
    today = date.today().isoformat()
    upcoming = events[(events["event_date"] >= today) &
                      (events["event_date"] <= (date.today() + timedelta(days=7)).isoformat())]
    if not upcoming.empty:
        st.warning("⏰ 7일 내 이벤트: " + " / ".join(
            f"{r.event_date} {r.name}({r.importance})" for r in upcoming.itertuples()))

    left, right = st.columns([1, 2])
    with left:
        st.subheader("➕ 이벤트 등록")
        with st.form("add_event", clear_on_submit=True):
            ev_date = st.date_input("날짜", value=date.today())
            ev_name = st.text_input("이벤트명", placeholder="FOMC, CPI, 토큰 언락 ...")
            ev_imp = st.radio("중요도", ["상", "중", "하"], horizontal=True)
            ev_memo = st.text_input("메모")
            if st.form_submit_button("등록", type="primary"):
                if ev_name.strip():
                    db.add_event(ev_date.isoformat(), ev_name.strip(), ev_imp, ev_memo.strip())
                    st.rerun()
                else:
                    st.warning("이벤트명을 입력하세요.")
        if st.button("샘플 이벤트 추가"):
            for ev in make_sample_events():
                db.add_event(*ev)
            st.rerun()

    all_trades = db.load_trades()
    daily = pd.DataFrame(columns=["event_date", "매매수", "당일손익"])
    if not all_trades.empty:
        daily = (
            all_trades.assign(event_date=all_trades["traded_at"].str[:10])
            .groupby("event_date").agg(매매수=("id", "count"), 당일손익=("pnl", "sum")).reset_index()
        )

    with right:
        st.subheader("📅 이벤트 vs 당일 내 손익")
        if events.empty:
            st.info("등록된 이벤트가 없습니다.")
        else:
            merged = events.merge(daily, on="event_date", how="left").fillna({"매매수": 0, "당일손익": 0.0})
            merged["매매수"] = merged["매매수"].astype(int)
            merged["당일손익"] = merged["당일손익"].round(2)
            st.dataframe(
                merged.rename(columns={"event_date": "날짜", "name": "이벤트", "importance": "중요도", "memo": "메모"})[
                    ["날짜", "이벤트", "중요도", "매매수", "당일손익", "메모"]
                ].style.map(color_pnl, subset=["당일손익"]),
                width="stretch", hide_index=True,
            )
            with st.expander("이벤트 삭제"):
                ev_labels = {r.id: f"{r.event_date} {r.name} ({r.importance})" for r in events.itertuples()}
                del_id = st.selectbox("삭제할 이벤트", list(ev_labels), format_func=ev_labels.get)
                if st.button("삭제", type="secondary"):
                    db.delete_event(int(del_id))
                    st.rerun()

    if not daily.empty:
        st.subheader("일별 손익 (🔴 = 빅이벤트 날)")
        ev_set = event_dates(events, include_next_day=False)
        chart = daily.set_index("event_date")[["당일손익"]].copy()
        chart["이벤트날"] = chart["당일손익"].where(chart.index.isin(ev_set))
        chart["평상시"] = chart["당일손익"].where(~chart.index.isin(ev_set))
        st.bar_chart(chart[["평상시", "이벤트날"]], color=["#8aa4c8", "#d33"])

# ======================= 탭 3: 수치 기반 AI 해석 =======================
with tab3:
    trades, events = filtered_trades(), db.load_events()
    if trades.empty:
        st.info("매매 내역이 없습니다.")
    else:
        next_day = st.checkbox("빅이벤트 '다음날'까지 이벤트 구간으로 보기 (미국 지표는 KST 밤~새벽 발표)", value=True)
        stats = compute_stats(trades, events, include_next_day=next_day)
        o = stats["overall"]
        m = st.columns(6)
        m[0].metric("총 매매", f"{o['trades']}건")
        m[1].metric("승률", f"{o['win_rate']}%")
        m[2].metric("평균 손익비", o["payoff_ratio"] if o["payoff_ratio"] is not None else "-")
        m[3].metric("총 손익", f"{o['total_pnl']:+,.2f}")
        m[4].metric("최대 낙폭", f"{o['max_drawdown']:,.2f}")
        m[5].metric("최대 연속 손실", f"{o['max_consecutive_losses']}회")

        st.subheader("누적 손익")
        st.line_chart(trades.sort_values("traded_at").assign(누적손익=lambda d: d["pnl"].cumsum())
                      .set_index("traded_at")[["누적손익"]])

        a, b = st.columns(2)
        with a:
            st.subheader("빅이벤트 vs 평상시")
            ev = stats["event_vs_normal"]
            st.dataframe(stat_table({"이벤트 구간": ev["event_day"], "중요도 '상' 이벤트": ev["high_importance_event_day"],
                                     "평상시": ev["normal_day"]}), width="stretch")
            st.subheader("원칙 준수별")
            st.dataframe(stat_table(stats["by_rule"]), width="stretch")
        with b:
            st.subheader("롱 vs 숏")
            st.dataframe(stat_table(stats["by_side"]), width="stretch")
            st.subheader("종목별")
            st.dataframe(stat_table(stats["by_symbol"]), width="stretch")

        st.subheader("태그별 승률 / 손익")
        if stats["by_tag"]:
            st.dataframe(stat_table(stats["by_tag"]), width="stretch")
        else:
            st.caption("복기에서 태그를 달면 여기에 집계됩니다.")

        st.divider()
        memos = (
            trades[trades["memo"].fillna("") != ""]
            .head(20)
            .apply(lambda r: f"{r['traded_at'][:10]} {r['symbol']} {r['side']} {r['pnl']:+.2f} "
                             f"{r['tags']} 원칙{r['rule_followed'] or '-'}: {r['memo']}", axis=1)
            .tolist()
        )
        if o["trades"] < 20:
            st.caption(f"⚠️ 매매 {o['trades']}건: 표본이 적어서 AI 해석은 참고만 하세요.")
        with st.expander("AI에 보내는 데이터 보기"):
            st.json(stats)
            st.write(memos)
        if st.button("🤖 AI 분석 실행", type="primary"):
            try:
                with st.spinner("AI 분석 중..."):
                    provider, result = run_ai_analysis(stats, memos)
                db.save_analysis(period, provider, json.dumps(stats, ensure_ascii=False), result)
            except Exception as e:  # noqa: BLE001
                st.error(f"AI 분석 실패: {e}")

        history = db.load_analyses()
        if not history.empty:
            latest = history.iloc[0]
            st.caption(f"{latest['created_at']} · {latest['period']} · {latest['provider']}")
            st.markdown(latest["result"])
            if len(history) > 1:
                with st.expander("이전 AI 분석 기록"):
                    for r in history.iloc[1:].itertuples():
                        st.markdown(f"**{r.created_at} · {r.period} · {r.provider}**")
                        st.markdown(r.result)
                        st.divider()
