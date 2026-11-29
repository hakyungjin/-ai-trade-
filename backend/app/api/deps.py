"""라우터 공통: 기간 타입, DataFrame → JSON."""
import json
from typing import Literal

import pandas as pd

Period = Literal["all", "7d", "30d", "90d"]
PERIOD_DAYS = {"all": None, "7d": 7, "30d": 30, "90d": 90}
PERIOD_LABELS = {"all": "전체", "7d": "최근 7일", "30d": "최근 30일", "90d": "최근 90일"}


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame → JSON 레코드 (NaN → null)."""
    return json.loads(df.to_json(orient="records", force_ascii=False)) if not df.empty else []
