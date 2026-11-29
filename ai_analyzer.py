"""pandas 통계 계산 + AI(Gemini / OpenAI) 해석."""
import json
import os
from datetime import date, timedelta

import pandas as pd
from dotenv import load_dotenv

load_dotenv()


# ---------- 통계 ----------
HOLDING_BINS = [0, 15, 60, 240, 1440, float("inf")]
HOLDING_LABELS = ["1) 15분 미만", "2) 15분~1시간", "3) 1~4시간", "4) 4시간~1일", "5) 1일 이상"]


def calc_r(entry: float, exit_: float, side: str, stop: float | None) -> float | None:
    """R 배수 = 실제 가격 이동 / 계획 리스크(진입가~손절가). 손절가가 반대편이면 None."""
    if not stop or not entry:
        return None
    risk = (entry - stop) if side == "long" else (stop - entry)
    if risk <= 0:
        return None
    move = (exit_ - entry) if side == "long" else (entry - exit_)
    return round(move / risk, 2)


def _summary(df: pd.DataFrame) -> dict:
    """승률, 평균 손익비, 총 손익, 평균 R, 평균 보유시간."""
    if df.empty:
        return {"trades": 0, "win_rate": 0.0, "payoff_ratio": None, "avg_win": 0.0, "avg_loss": 0.0,
                "total_pnl": 0.0, "avg_r": None, "r_trades": 0, "avg_holding_min": None}
    wins, losses = df[df["pnl"] > 0], df[df["pnl"] < 0]
    avg_win = wins["pnl"].mean() if len(wins) else 0.0
    avg_loss = abs(losses["pnl"].mean()) if len(losses) else 0.0
    r = df["r_multiple"].dropna() if "r_multiple" in df else pd.Series(dtype=float)
    hold = df["holding_min"].dropna() if "holding_min" in df else pd.Series(dtype=float)
    return {
        "trades": int(len(df)),
        "win_rate": round(len(wins) / len(df) * 100, 1),
        "payoff_ratio": round(float(avg_win / avg_loss), 2) if avg_loss else None,  # 평균 이익 / 평균 손실
        "avg_win": round(float(avg_win), 2),
        "avg_loss": round(-float(avg_loss), 2),
        "total_pnl": round(float(df["pnl"].sum()), 2),
        "avg_r": round(float(r.mean()), 2) if len(r) else None,  # 손절가 입력한 매매만
        "r_trades": int(len(r)),
        "avg_holding_min": round(float(hold.median()), 1) if len(hold) else None,  # 중앙값
    }


def _by(df: pd.DataFrame, col: str) -> list[dict]:
    rows = [{"key": str(k), **_summary(g)} for k, g in df.groupby(col, observed=True)]
    return sorted(rows, key=lambda r: r["total_pnl"])


def _risk(df: pd.DataFrame) -> dict:
    """최대 연속 손실, 최대 낙폭(누적 손익 기준)."""
    s = df.sort_values("traded_at")["pnl"]
    streak = best = 0
    for p in s:
        streak = streak + 1 if p < 0 else 0
        best = max(best, streak)
    cum = s.cumsum()
    r = df["r_multiple"].dropna() if "r_multiple" in df else pd.Series(dtype=float)
    return {
        "max_consecutive_losses": best,
        "max_drawdown": round(float((cum - cum.cummax()).min()), 2),
        "total_r": round(float(r.sum()), 2) if len(r) else None,
        "stop_overrun_trades": int((r < -1.2).sum()),  # 계획 손절보다 20% 넘게 더 잃은 매매 = 손절 미준수 의심
    }


def event_dates(events: pd.DataFrame, include_next_day: bool, high_only: bool = False) -> set[str]:
    """이벤트 날짜 집합. 미국 지표는 KST 밤~새벽 발표라 다음날까지 포함하는 옵션."""
    if events.empty:
        return set()
    ev = events[events["importance"] == "상"] if high_only else events
    out = set()
    for d in ev["event_date"]:
        out.add(d)
        if include_next_day:
            out.add((date.fromisoformat(d) + timedelta(days=1)).isoformat())
    return out


def compute_stats(trades: pd.DataFrame, events: pd.DataFrame, include_next_day: bool = True) -> dict:
    if trades.empty:
        return {"overall": _summary(trades)}

    df = trades.copy()
    df["date"] = df["traded_at"].str[:10]
    df["rule_followed"] = df["rule_followed"].fillna("").replace("", "미입력")

    tagged = df.assign(tag=df["tags"].fillna("").str.split()).explode("tag")
    tagged = tagged[tagged["tag"].notna() & (tagged["tag"] != "")]

    df["holding_bucket"] = pd.cut(df["holding_min"].astype(float), HOLDING_BINS, labels=HOLDING_LABELS, right=False)
    held = df.dropna(subset=["holding_bucket"])

    on_event = df["date"].isin(event_dates(events, include_next_day))
    on_high = df["date"].isin(event_dates(events, include_next_day, high_only=True))

    return {
        "overall": {**_summary(df), **_risk(df)},
        "by_tag": _by(tagged, "tag") if not tagged.empty else [],
        "by_side": _by(df, "side"),
        "by_symbol": _by(df, "symbol"),
        "by_rule": _by(df, "rule_followed"),
        "by_holding_time": sorted(_by(held, "holding_bucket"), key=lambda r: r["key"]) if not held.empty else [],
        "event_vs_normal": {
            "window": "이벤트 당일+익일" if include_next_day else "이벤트 당일",
            "event_day": _summary(df[on_event]),
            "high_importance_event_day": _summary(df[on_high]),
            "normal_day": _summary(df[~on_event]),
        },
    }


# ---------- AI ----------
PROMPT = """너는 냉정한 트레이딩 코치다. 아래는 한 트레이더의 코인 매매 통계(이미 정확히 계산된 값)와 최근 복기 메모다.
숫자를 근거로만 판단하고, 칭찬/위로 없이 객관적이고 직설적으로 한국어로 답해라. 통계에 없는 내용은 지어내지 마라.
표본이 5건 미만인 그룹은 근거로 쓰지 말고, 쓰더라도 '표본 부족'이라고 밝혀라.
손익 단위는 USDT, win_rate는 %, payoff_ratio는 평균이익/평균손실이다.
avg_r/total_r는 계획 손절 대비 R 배수(손절가 입력한 매매만), stop_overrun_trades는 -1.2R보다 더 잃은 매매 수(손절 미준수 의심),
avg_holding_min은 보유시간 중앙값(분)이다.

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
1. (한 줄, 구체적인 규칙 형태)
2. (한 줄)
3. (한 줄)
"""


def get_provider() -> str:
    load_dotenv(override=True)  # 앱 실행 중 .env 수정해도 반영
    p = os.getenv("AI_PROVIDER", "").lower()
    if p in ("gemini", "openai"):
        return p
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    raise ValueError(".env에 GEMINI_API_KEY 또는 OPENAI_API_KEY를 넣어주세요.")


def _generate(prompt: str, temperature: float = 0.3) -> tuple[str, str]:
    """선택된 AI로 텍스트 생성. (provider, text)."""
    provider = get_provider()
    if provider == "gemini":
        from google import genai

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        res = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), contents=prompt
        )
        return provider, res.text

    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    res = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return provider, res.choices[0].message.content


def run_ai_analysis(stats: dict, memos: list[str]) -> tuple[str, str]:
    """(provider, 결과 마크다운) 반환."""
    prompt = PROMPT.format(
        stats=json.dumps(stats, ensure_ascii=False, indent=2),
        memos="\n".join(f"- {m}" for m in memos) or "(없음)",
    )
    return _generate(prompt)


HEADLINE_PROMPT = """너는 코인 트레이더를 위한 속보 분류기다. 아래 헤드라인이 비트코인/코인 시장을 몇 시간 안에 크게 움직일 만한지 판단해라.
- 상: 전쟁/군사 충돌 개시, 대통령의 관세·코인·연준 관련 돌발 발언, 연준 긴급 조치, 대형 거래소 해킹/파산, 주요 규제 결정 등 즉시 변동성 유발
- 중: 시장에 영향은 있지만 예정된 일정이거나 파급이 제한적
- 하: 일반 뉴스, 분석 기사, 이미 알려진 내용

출처: {source}
헤드라인: {title}

JSON 한 줄로만 답해라: {{"importance": "상|중|하", "impact": "호재|악재|중립", "summary": "한국어 한 줄 요약(40자 이내)"}}"""


def classify_headline(title: str, source: str) -> dict:
    """AI로 헤드라인 중요도 분류. 실패 시 빈 dict."""
    _, text = _generate(HEADLINE_PROMPT.format(title=title, source=source), temperature=0)
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return {}
    out = {}
    if data.get("importance") in ("상", "중", "하"):
        out["importance"] = data["importance"]
    if data.get("impact") in ("호재", "악재", "중립"):
        out["impact"] = data["impact"]
    if data.get("summary"):
        out["summary"] = str(data["summary"])[:100]
    return out
