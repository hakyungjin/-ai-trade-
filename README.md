# OKX 매매일지 · 복기 · 빅이벤트 · AI 해석

로컬에서 돌리는 Streamlit 단일 앱. 데이터는 `trading.db`(SQLite)에 자동 저장.

```
├── app.py            # Streamlit UI (탭 3개)
├── db.py             # SQLite (trades, events)
├── exchange.py       # OKX(ccxt) 조회 + 더미 데이터
├── ai_analyzer.py    # pandas 통계 + Gemini/OpenAI 해석
├── listener.py       # 빅이벤트 리스너 (돌발 뉴스 감시)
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

## 빅이벤트 리스너 (돌발 뉴스)

트럼프 발언, 전쟁·군사 충돌, 연준 긴급 조치, 거래소 해킹 같은 돌발 뉴스를 감시해서 캘린더에 자동 등록하고 알림.

```bash
python listener.py          # 상시 감시 (앱과 별도 터미널): 실시간 웹소켓 + RSS 60초 간격
python listener.py --once   # RSS만 한 번 확인
```
앱 탭 2의 **[지금 뉴스 확인]** 버튼으로도 1회 확인 가능.

- **실시간 소스 (웹소켓, 초 단위):** Tree of Alpha 뉴스 피드, BWEnews. X(트위터)·텔레그램·블로그·거래소 공지를 모아서 푸시. 무료 피드는 일부 소스에 지연이 있을 수 있고, Tree of Alpha 유료 키(`TREE_API_KEY`)를 넣으면 로그인해서 접속. 끄려면 `LISTENER_WS=0`.
- **RSS 소스 (무료, 키 불필요):** 트럼프 Truth Social 게시물(trumpstruth.org 아카이브 RSS), Google News RSS 검색 4종(트럼프 / 전쟁·지정학 / 연준 / 코인 사고·규제), Cointelegraph, CoinDesk. `LISTENER_EXTRA_FEEDS`로 추가 가능.
- **중요도:** 키워드 점수로 상/중/하. '상'은 돌발 키워드(전쟁, 미사일, 관세, 긴급, 해킹 등)나 트럼프 본인 게시물일 때만. `listener.py`의 `KEYWORDS`에서 조정.
- **AI 재분류 (선택):** `LISTENER_AI=1`이면 상/중 헤드라인만 AI로 재분류하고 한 줄 요약.
- **자동 등록:** '상' + 최근 3시간 내 기사 → 캘린더에 `[자동]` 이벤트 (시각 포함).
- **텔레그램 알림 (선택, 무료):** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` 설정.
- **지연:** 웹소켓은 초 단위, RSS는 수 분~15분. 앱의 [지금 뉴스 확인] 버튼은 RSS만 조회하고, 실시간은 `python listener.py`를 켜둬야 함.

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
- `tests/test_listener_ws.py`: 웹소켓 메시지 파싱(Tree/BWE 형식), 트럼프 본인 판별, 큐 처리, 로그인/재접속
- `tests/test_listener.py`: 키워드 점수(오탐 방지 포함), RSS 파싱, 중복 제거, 자동 등록, 알림, AI 재분류
- `tests/test_app.py`: 화면 동작 (복기 저장, 손절가 검증, 필터, 이벤트, AI 버튼, 뉴스 확인 버튼)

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
