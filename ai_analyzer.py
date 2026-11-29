"""pandas 통계 계산 + AI(Gemini / OpenAI) 해석."""
import json
import os

import pandas as pd
from dotenv import load_dotenv

load_dotenv()


# ---------- 통계 ----------
def _summary(df: pd.DataFrame) -> dict:
    """승률, 평균 손익비, 총 손익."""
    if df.empty:
        return {"trades": 0, "win_rate": 0.0, "payoff_ratio": None, "total_pnl": 0.0}
    wins, losses = df[df["pnl"] > 0], df[df["pnl"] < 0]
    avg_win = wins["pnl"].mean() if len(wins) else 0.0
    avg_loss = abs(losses["pnl"].mean()) if len(losses) else 0.0
    return {
        "trades": int(len(df)),
        "win_rate": round(len(wins) / len(df) * 100, 1),
        "payoff_ratio": round(avg_win / avg_loss, 2) if avg_loss else None,  # 평균 이익 / 평균 손실
        "avg_win": round(avg_win, 2),
        "avg_loss": round(-avg_loss, 2),
        "total_pnl": round(df["pnl"].sum(), 2),
    }


def compute_stats(trades: pd.DataFrame, events: pd.DataFrame) -> dict:
    if trades.empty:
        return {"overall": _summary(trades), "by_tag": [], "event_vs_normal": {}, "rule": {}}

    df = trades.copy()
    df["date"] = df["traded_at"].str[:10]

    # 태그별 (한 매매에 태그 여러 개면 각각 집계)
    tagged = df.assign(tag=df["tags"].fillna("").str.split()).explode("tag")
    tagged = tagged[tagged["tag"].notna() & (tagged["tag"] != "")]
    by_tag = [{"tag": tag, **_summary(g)} for tag, g in tagged.groupby("tag")]
    by_tag.sort(key=lambda r: r["total_pnl"])

    # 빅이벤트 당일 vs 평상시
    event_dates = set(events["event_date"]) if not events.empty else set()
    on_event = df["date"].isin(event_dates)

    # 원칙 준수 O vs X
    rule = {k: _summary(df[df["rule_followed"] == k]) for k in ("O", "X")}

    return {
        "overall": _summary(df),
        "by_tag": by_tag,
        "event_vs_normal": {"event_day": _summary(df[on_event]), "normal_day": _summary(df[~on_event])},
        "rule": rule,
    }


# ---------- AI ----------
PROMPT = """너는 냉정한 트레이딩 코치다. 아래는 한 트레이더의 코인 매매 통계(이미 정확히 계산된 값)와 최근 복기 메모다.
숫자를 근거로만 판단하고, 칭찬/위로 없이 객관적이고 직설적으로 한국어로 답해라. 통계에 없는 내용은 지어내지 마라.

[통계 JSON]
{stats}

[최근 복기 메모]
{memos}

아래 형식 그대로 출력:
### 1. 잘하고 있는 점
- (1가지, 근거 수치 포함)

### 2. 반복되는 손실 패턴
- (1가지, 근거 수치 포함)

### 3. 다음 매매 행동 지침
1. (한 줄)
2. (한 줄)
3. (한 줄)
"""


def _provider() -> str:
    p = os.getenv("AI_PROVIDER", "").lower()
    if p in ("gemini", "openai"):
        return p
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    raise ValueError(".env에 GEMINI_API_KEY 또는 OPENAI_API_KEY를 넣어주세요.")


def run_ai_analysis(stats: dict, memos: list[str]) -> str:
    prompt = PROMPT.format(
        stats=json.dumps(stats, ensure_ascii=False, indent=2),
        memos="\n".join(f"- {m}" for m in memos) or "(없음)",
    )
    if _provider() == "gemini":
        from google import genai

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        res = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), contents=prompt
        )
        return res.text

    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    res = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return res.choices[0].message.content
