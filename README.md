# OKX 매매일지

내 PC에서 돌리는 코인 매매일지: 현재 포지션 · 매매 복기 · 빅이벤트(돌발 뉴스) · 통계/AI 해석.
매매는 OKX에서 직접 하고, 이 앱은 **읽기 전용 키**로 데이터를 가져와 복기·분석만 함. 모든 가격·손익은 **USDT**.

## 프로젝트 구조

```
.
├── backend/                     # Python API 서버 (FastAPI)
│   ├── app/
│   │   ├── main.py              # 앱 진입점 (라우터 등록, 빌드된 화면 제공)
│   │   ├── core/config.py       # 경로·환경변수
│   │   ├── db.py                # SQLite 저장소 (trades, events, news, analyses)
│   │   ├── api/
│   │   │   ├── deps.py          # 라우터 공통 (기간 타입, JSON 변환)
│   │   │   └── routes/          # trades · positions · events · news · analytics
│   │   ├── services/
│   │   │   ├── okx.py           # OKX 연동 (ccxt, 읽기 전용, USDT만)
│   │   │   ├── trades.py        # 매매 필터·메모·일별 손익
│   │   │   ├── analytics.py     # 통계 (승률, 손익비, R, 낙폭, 그룹별)
│   │   │   ├── ai.py            # Gemini / OpenAI (코칭, 헤드라인 분류)
│   │   │   ├── news.py          # 빅이벤트 리스너 (RSS + 웹소켓, 점수, 알림)
│   │   │   └── demo.py          # 키 없이 쓰는 더미·샘플 데이터
│   │   └── workers/listener.py  # 리스너 실행 (별도 프로세스)
│   ├── tests/                   # pytest
│   ├── pyproject.toml           # pytest · ruff 설정
│   ├── requirements.txt
│   └── requirements-dev.txt
├── frontend/                    # React + TypeScript + Vite + Tailwind + Recharts
│   └── src/
│       ├── main.tsx · styles.css
│       ├── app/App.tsx          # 레이아웃·탭·필터
│       ├── api/client.ts        # API 호출
│       ├── types/               # 공용 타입
│       ├── lib/                 # format (숫자·R 계산), hooks
│       ├── components/          # ui (버튼·카드·뱃지…), charts
│       └── features/            # positions · journal · events · analytics (화면별)
├── data/                        # trading.db (git 제외, 자동 생성)
├── .env.example                 # 환경변수 예시 → .env 로 복사
└── README.md
```

## 설치 (처음 한 번)

필요: Python 3.10+, Node.js 20+

```powershell
# 1) 환경변수
copy .env.example .env               # (mac/linux: cp) 키 입력

# 2) 백엔드
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1           # (mac/linux: source .venv/bin/activate)
pip install -r requirements.txt
cd ..

# 3) 프론트 빌드
cd frontend
npm install
npm run build
cd ..
```

## 실행

```powershell
cd backend
python -m app.main                   # → http://localhost:8000
python -m app.workers.listener       # (선택) 돌발 뉴스 실시간 감시, 별도 터미널
```
- API 키 없이도 화면의 **더미 추가** / **샘플 데이터로 보기**로 전체 기능 확인 가능.
- 서버는 내 PC(127.0.0.1)에서만 접속됨.
- 예전 버전에서 루트에 있던 `trading.db`는 첫 실행 때 `data/`로 자동 이동.

**개발 모드** (코드 고치면 자동 새로고침): 터미널 2개
```powershell
cd backend;  uvicorn app.main:app --reload     # API :8000
cd frontend; npm run dev                       # 화면 http://localhost:5173
```

## 화면
- **현재 포지션:** 선물 포지션(규모·진입가·현재가·미실현 손익·ROE·청산가·청산까지 %, 10% 이내 경고), 현물 보유, 총 자산·USDT 잔고. 10초 자동 갱신. 7일 내 빅이벤트 경고
- **매매일지 · 복기:** OKX 불러오기 / 더미 / CSV, 매매 목록(클릭 → 복기 패널), 태그·원칙 O/X·손절가(R 미리보기)·메모
- **빅이벤트:** 돌발 뉴스 피드, 이벤트 등록/삭제, 이벤트 날 손익, 일별 손익 차트
- **통계 · AI:** 지표 10개, 누적 손익, 그룹별 성과(이벤트/원칙/롱숏/보유시간/태그/종목), AI 해석 + 기록
- 상단: 기간·시장 필터, 손익 색상 전환(수익 초록 ↔ 빨강), 다크 모드는 OS 설정

## 빅이벤트 리스너 (돌발 뉴스)

트럼프 발언, 전쟁·군사 충돌, 연준 긴급 조치, 거래소 해킹 같은 돌발 뉴스를 감시 → 캘린더 자동 등록 + 알림.

```powershell
cd backend
python -m app.workers.listener          # 실시간 웹소켓 + RSS 60초 간격
python -m app.workers.listener --once   # RSS만 한 번
```
- **실시간 (웹소켓, 초 단위):** Tree of Alpha, BWEnews. 유료 키 `TREE_API_KEY` 선택. 끄려면 `LISTENER_WS=0`
- **RSS (무료):** Truth Social 아카이브, Google News 검색 4종, Cointelegraph, CoinDesk. `LISTENER_EXTRA_FEEDS`로 추가
- **중요도:** 키워드 점수 상/중/하 (`services/news.py`의 `KEYWORDS`). '상'은 돌발 키워드나 트럼프 본인 게시물일 때만
- **AI 재분류 (선택):** `LISTENER_AI=1`
- **자동 등록:** '상' + 최근 3시간 기사 → 캘린더 `[자동]` 이벤트
- **텔레그램 알림 (선택):** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
- 화면의 [지금 뉴스 확인] 버튼은 RSS만. 실시간은 리스너를 켜둬야 함

## 테스트 · 린트

```powershell
cd backend
pip install -r requirements-dev.txt
pytest                # OKX·AI·뉴스는 가짜 응답, 임시 DB 사용 (키 불필요)
ruff check app tests

cd ../frontend
npm test              # 숫자 포맷, R 계산
npm run typecheck
```

## 참고
- **USDT만:** OKX에서 USDT 페어(BTC-USDT, BTC-USDT-SWAP)만 가져옴. 코인 마진 선물·ETH-BTC 등은 건너뛰고 몇 종 제외했는지 표시
- **읽기 전용 키 강제:** 조회 전에 키 권한 확인, 거래·출금 권한 있으면 거부. 호출하는 OKX API는 조회용뿐 (계정 설정, 포지션 히스토리, 체결 히스토리, 현재 포지션, 잔고)
- **선물 손익:** OKX 포지션 히스토리(최근 3개월) 실현손익, 수수료 포함
- **현물 손익:** 체결 내역(최근 3개월)을 주문 단위로 묶어 평균단가 대비 계산, 수수료 반영. 조회 기간 이전 매수분 매도는 건너뜀
- **수익률 / ROE:** 수익률은 가격 기준, ROE는 증거금 대비(레버리지 반영)
- **R:** 실제 가격 이동 ÷ (진입가~계획 손절가). −1.2R보다 더 잃으면 '손절 초과'
- **이벤트 구간:** 기본 '당일+다음날' (미국 지표가 KST 밤~새벽). 통계 화면에서 끌 수 있음
- **다시 불러오기:** 새 매매는 추가, 기존 매매는 거래소 값만 갱신 (복기 유지). 예전 DB는 새 컬럼 자동 추가
- **`.env` 반영:** 수정하면 재시작 없이 다음 요청부터 반영
