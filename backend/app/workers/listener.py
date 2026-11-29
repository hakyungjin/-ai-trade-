"""빅이벤트 리스너 실행 (앱 서버와 별도 프로세스).

    cd backend
    python -m app.workers.listener          # 실시간 웹소켓 + RSS 주기 조회
    python -m app.workers.listener --once   # RSS만 한 번
"""
import argparse
import os
import queue
import time
from datetime import datetime

from app.core import config
from app.services.news import KST, WS_SOURCES, drain, load_sources, poll_once, start_ws


def main():
    parser = argparse.ArgumentParser(description="빅이벤트 리스너")
    parser.add_argument("--once", action="store_true", help="RSS만 한 번 확인하고 종료")
    args = parser.parse_args()
    config.load_env()
    interval = int(os.getenv("LISTENER_INTERVAL_SEC", "60"))

    def report(new, label):
        counts = {lv: sum(i["importance"] == lv for i in new) for lv in ("상", "중", "하")}
        print(f"{datetime.now(KST):%H:%M:%S} [{label}] 새 헤드라인 {len(new)}건 {counts}")

    if args.once:
        report(poll_once(), "RSS")
        return

    q: queue.Queue = queue.Queue()
    ws_on = os.getenv("LISTENER_WS", "1") == "1"
    if ws_on:
        for src in WS_SOURCES:
            start_ws(src, q)
    print(f"빅이벤트 리스너 시작 · 실시간 {len(WS_SOURCES) if ws_on else 0}개 + RSS {len(load_sources())}개"
          f"({interval}초 간격) · Ctrl+C 종료")

    next_poll = 0.0
    while True:
        if time.time() >= next_poll:
            report(poll_once(), "RSS")
            next_poll = time.time() + interval
        new = drain(q, timeout=1.0)
        if new:
            report(new, "실시간")


if __name__ == "__main__":
    main()
