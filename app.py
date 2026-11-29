"""OKX 코인 매매일지 + 복기 + 빅이벤트 캘린더 + AI 해석.

실행: streamlit run app.py
"""
from datetime import date

import pandas as pd
import streamlit as st

import db
from ai_analyzer import compute_stats, run_ai_analysis
from exchange import fetch_okx_trades, make_dummy_trades, make_sample_events

st.set_page_config(page_title="OKX 매매일지", page_icon="📒", layout="wide")
db.init_db()

PRESET_TAGS = ["#돌파", "#지지저항", "#추세추종", "#역추세", "#뉴스매매", "#뇌동매매"]
TRADE_COLS = {
    "traded_at": "날짜", "symbol": "종목", "side": "방향", "entry_price": "진입가",
    "exit_price": "청산가", "pnl": "손익", "pnl_pct": "수익률(%)",
    "tags": "태그", "rule_followed": "원칙", "memo": "메모",
}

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

    trades = db.load_trades()
    if trades.empty:
        st.info("매매 내역이 없습니다. OKX에서 불러오거나 더미 데이터를 추가하세요.")
    else:
        st.dataframe(
            trades[list(TRADE_COLS)].rename(columns=TRADE_COLS).style.map(
                lambda v: f"color: {'#d33' if v < 0 else '#1a7f37'}", subset=["손익", "수익률(%)"]
            ),
            width="stretch", hide_index=True, height=320,
        )

        st.subheader("✍️ 복기 작성")
        labels = {
            r.id: f"{r.traded_at} | {r.symbol} | {r.side} | {r.pnl:+,.2f}" + (" ✅" if r.reviewed_at else "")
            for r in trades.itertuples()
        }
        trade_id = st.selectbox("복기할 매매 선택", list(labels), format_func=labels.get)
        t = trades[trades["id"] == trade_id].iloc[0]

        with st.form(f"review_{trade_id}"):
            saved_tags = (t["tags"] or "").split()
            tags = st.multiselect(
                "진입 근거 태그", sorted(set(PRESET_TAGS + saved_tags)),
                default=saved_tags,
            )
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

    events = db.load_events()
    trades = db.load_trades()
    daily = pd.DataFrame(columns=["event_date", "매매수", "당일손익"])
    if not trades.empty:
        daily = (
            trades.assign(event_date=trades["traded_at"].str[:10])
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
                ],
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
        ev_dates = set(events["event_date"]) if not events.empty else set()
        chart = daily.set_index("event_date")[["당일손익"]].copy()
        chart["이벤트날"] = chart["당일손익"].where(chart.index.isin(ev_dates))
        chart["평상시"] = chart["당일손익"].where(~chart.index.isin(ev_dates))
        st.bar_chart(chart[["평상시", "이벤트날"]], color=["#8aa4c8", "#d33"])

# ======================= 탭 3: 수치 기반 AI 해석 =======================
with tab3:
    trades, events = db.load_trades(), db.load_events()
    if trades.empty:
        st.info("매매 내역이 없습니다.")
    else:
        stats = compute_stats(trades, events)
        o = stats["overall"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("총 매매", f"{o['trades']}건")
        m2.metric("승률", f"{o['win_rate']}%")
        m3.metric("평균 손익비", o["payoff_ratio"] if o["payoff_ratio"] is not None else "-")
        m4.metric("총 손익", f"{o['total_pnl']:+,.2f}")

        def to_df(rows: dict) -> pd.DataFrame:
            return pd.DataFrame(rows).T.rename(columns={
                "trades": "매매수", "win_rate": "승률(%)", "payoff_ratio": "손익비",
                "avg_win": "평균이익", "avg_loss": "평균손실", "total_pnl": "총손익",
            })

        a, b = st.columns(2)
        with a:
            st.subheader("빅이벤트 당일 vs 평상시")
            ev = stats["event_vs_normal"]
            st.dataframe(to_df({"이벤트 당일": ev["event_day"], "평상시": ev["normal_day"]}), width="stretch")
        with b:
            st.subheader("원칙 준수 O vs X")
            st.dataframe(to_df({"원칙 O": stats["rule"]["O"], "원칙 X": stats["rule"]["X"]}), width="stretch")

        st.subheader("태그별 승률 / 손익")
        if stats["by_tag"]:
            st.dataframe(to_df({r["tag"]: {k: v for k, v in r.items() if k != "tag"} for r in stats["by_tag"]}),
                         width="stretch")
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
        with st.expander("AI에 보내는 데이터 보기"):
            st.json(stats)
            st.write(memos)
        if st.button("🤖 AI 분석 실행", type="primary"):
            try:
                with st.spinner("AI 분석 중..."):
                    st.session_state["ai_result"] = run_ai_analysis(stats, memos)
            except Exception as e:  # noqa: BLE001
                st.error(f"AI 분석 실패: {e}")
        if st.session_state.get("ai_result"):
            st.markdown(st.session_state["ai_result"])
