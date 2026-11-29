"""경로·환경변수 설정. .env는 저장소 루트에 하나만 둠."""
import shutil
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[3]          # 저장소 루트
ENV_FILE = ROOT_DIR / ".env"
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "trading.db"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
LEGACY_DB_PATHS = [ROOT_DIR / "trading.db"]             # 예전 버전 위치

QUOTE = "USDT"  # 모든 가격·손익 단위


def load_env() -> None:
    """.env 다시 읽기 (앱 실행 중 수정해도 다음 요청부터 반영)."""
    load_dotenv(ENV_FILE, override=True)


def prepare_data_dir() -> None:
    """data/ 폴더 생성 + 예전 위치(루트)의 trading.db가 있으면 옮겨옴."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DB_PATH.exists():
        for old in LEGACY_DB_PATHS:
            if old.exists():
                shutil.move(str(old), DB_PATH)
                break


load_env()
