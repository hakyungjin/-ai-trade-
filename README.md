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

## 테스트

```bash
pip install -r requirements-dev.txt
pytest
```
OKX·AI는 가짜 응답으로 테스트해서 키가 없어도 돌아감. 실제 `trading.db`는 안 건드림(임시 DB 사용).

- `tests/test_stats.py`: 승률·손익비·R·MDD·연속손실·이벤트 구간·태그/보유시간 집계
- `tests/test_exchange.py`: 읽기 전용 키 체크, 선물 파싱, 현물 평단·수수료·부분체결, 페이지네이션
- `tests/test_db.py`: 중복 저장, 재조회 시 복기 유지, 이벤트, AI 기록, 예전 DB 마이그레이션
- `tests/test_ai.py`: AI 제공자 선택, Gemini/OpenAI 호출 (mock)
- `tests/test_app.py`: 화면 동작 (복기 저장, 손절가 검증, 필터, 이벤트, AI 버튼)

## 참고
- **OKX API 키는 읽기(Read) 권한만.** 앱이 조회 전에 키 권한을 확인해서 거래(trade)·출금(withdraw) 권한이 있으면 조회를 거부함. 코드에서 호출하는 OKX API는 계정 설정·포지션 히스토리·체결 히스토리 조회 3개뿐.
- 선물(swap): OKX 포지션 히스토리(청산된 포지션 단위, 최근 3개월) 기준. 손익 = OKX 실현손익(수수료 포함).
- 현물(spot): 체결 내역(최근 3개월)을 주문 단위로 묶고, 매도 시 평균단가 대비 손익 계산(매수/매도 수수료 반영). 조회 기간 이전에 산 물량의 매도는 평단을 몰라 건너뜀.
- 수익률(%)은 레버리지 미반영 가격 기준.
- 손익비 = 평균 이익 / 평균 손실(절대값).
- 빅이벤트 통계는 기본으로 '이벤트 당일+다음날'을 이벤트 구간으로 봄 (미국 지표가 KST 밤~새벽에 나와서). 탭 3에서 끌 수 있음.
- AI 분석 결과는 `trading.db`의 analyses 테이블에 기록돼서 이전 분석과 비교 가능.
- `.env`를 고치면 앱 재시작 없이 다음 버튼 클릭부터 반영.
- 보유시간: 선물은 OKX 포지션 생성~청산 시각, 현물은 보유 0에서 처음 산 시각~매도 시각.
- ROE(%) = 증거금 대비 수익률(레버리지 반영, OKX 값). 수익률(%)은 가격 기준.
- R = 실제 가격 이동 ÷ (진입가~계획 손절가 거리). 복기 때 손절가를 넣으면 계산. -1.2R보다 더 잃은 매매는 '손절 초과'로 집계.
- 거래내역을 다시 불러오면 새 매매는 추가, 기존 매매는 거래소 값만 갱신 (복기 내용은 유지). 예전 trading.db는 실행 시 새 컬럼이 자동 추가됨.
