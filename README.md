# OKX 매매일지 · 복기 · 빅이벤트 · AI 해석

로컬에서 돌리는 Streamlit 단일 앱. 데이터는 `trading.db`(SQLite)에 자동 저장.

```
├── app.py            # Streamlit UI (탭 3개)
├── db.py             # SQLite (trades, events)
├── exchange.py       # OKX(ccxt) 조회 + 더미 데이터
├── ai_analyzer.py    # pandas 통계 + Gemini/OpenAI 해석
├── requirements.txt
└── .env.example
```

## 실행

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # 키 입력
streamlit run app.py
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # 키 입력
streamlit run app.py
```

브라우저에서 http://localhost:8501 열림. API 키 없이도 **더미 데이터 추가** 버튼으로 전체 기능 테스트 가능.

## 참고
- OKX API 키는 **읽기(Read) 권한만** 줘도 충분.
- 선물(swap): OKX 포지션 히스토리(청산된 포지션 단위, 최근 3개월) 기준. 손익 = OKX 실현손익(수수료 포함).
- 현물(spot): 체결 내역(최근 3개월)을 주문 단위로 묶고, 매도 시 평균단가 대비 손익 계산(매수/매도 수수료 반영). 조회 기간 이전에 산 물량의 매도는 평단을 몰라 건너뜀.
- 수익률(%)은 레버리지 미반영 가격 기준.
- 손익비 = 평균 이익 / 평균 손실(절대값).
- 빅이벤트 통계는 기본으로 '이벤트 당일+다음날'을 이벤트 구간으로 봄 (미국 지표가 KST 밤~새벽에 나와서). 탭 3에서 끌 수 있음.
- AI 분석 결과는 `trading.db`의 analyses 테이블에 기록돼서 이전 분석과 비교 가능.
- `.env`를 고치면 앱 재시작 없이 다음 버튼 클릭부터 반영.
