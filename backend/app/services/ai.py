"""AI 해석 (Gemini / OpenAI): 매매 통계 코칭, 뉴스 헤드라인 분류."""
import json
import os

from app.core import config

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
    config.load_env()  # 앱 실행 중 .env 수정해도 반영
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
