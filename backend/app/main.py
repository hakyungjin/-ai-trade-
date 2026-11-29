"""API 서버 진입점 (FastAPI).

    cd backend
    python -m app.main                 # http://localhost:8000 (frontend/dist 있으면 화면까지)
    uvicorn app.main:app --reload      # 개발용
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import db
from app.api.routes import analytics, events, news, positions, trades
from app.core import config


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="OKX 매매일지 API", lifespan=lifespan)
    app.add_middleware(  # Vite 개발 서버(5173)에서 호출 허용
        CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"], allow_headers=["*"],
    )
    for r in (trades, positions, events, news, analytics):
        app.include_router(r.router)

    @app.get("/api/health", tags=["meta"])
    def health():
        return {"ok": True}

    if config.FRONTEND_DIST.exists():  # 빌드된 화면 제공
        app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="frontend")
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    print("http://localhost:8000 에서 열기" if config.FRONTEND_DIST.exists() else
          "API만 실행 중. 화면은 frontend/ 에서 npm run build 후 다시 실행하거나 npm run dev")
    uvicorn.run(app, host="127.0.0.1", port=8000)  # 내 PC에서만 접속 가능
