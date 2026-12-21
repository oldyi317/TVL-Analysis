"""官網取頁。只取頁：失敗一律拋 requests 的例外，不接。

拿到失敗後怎麼辦由各步驟在呼叫處決定，四個步驟刻意不同（吞掉當沒這一頁，或往上拋讓整輪失敗）；
對照表與出處在 docs/ops/daily-crawl.md「各步驟取頁失敗時會怎樣」。要改某一步的處置，改那一步，不要改這裡。

唯一的例外是官網的限流（#433，2026-12-19 起）：相鄰兩次請求隔開 MIN_INTERVAL_SECONDS，
收到 429 就等一下再試，試完還是 429 才拋給呼叫端。間隔與等待都只在同一個程序內算，
每日更新的每一步是各自的程序。量測用的工具（賽事頁取樣、比分對照紀錄）要看到官網原樣的回應，走 fetch_html_unpaced。
"""

import time

import requests

from src.utils.constants import EXT_HEADERS
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 四次被擋的 run 推估官網大約每秒放行 1 個請求、可先連發 10 個左右（#433）；留餘裕，不貼著估計值
MIN_INTERVAL_SECONDS = 1.5
# 429 沒帶 Retry-After 時，第幾次重試前等幾秒
RATE_LIMIT_WAITS_SECONDS = (15, 60)
# 一個程序為 429 總共最多等這麼久，用完之後的 429 直接拋：
# 賽季報名名單那一步把失敗當成沒有這一頁，60 個隊伍頁各自等滿會超過 workflow 的 60 分鐘
RATE_LIMIT_WAIT_BUDGET_SECONDS = 300

_last_request_at: float | None = None
_rate_limit_waited = 0.0


def _get(url: str) -> requests.Response:
    global _last_request_at
    if _last_request_at is not None:
        wait = _last_request_at + MIN_INTERVAL_SECONDS - time.monotonic()
        if wait > 0:
            time.sleep(wait)
    _last_request_at = time.monotonic()
    return requests.get(url, headers=EXT_HEADERS, timeout=15)


def _text(response: requests.Response) -> str:
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.text


def fetch_html_unpaced(url: str) -> str:
    return _text(requests.get(url, headers=EXT_HEADERS, timeout=15))


def fetch_html(url: str) -> str:
    global _rate_limit_waited
    response = _get(url)
    for default_wait in RATE_LIMIT_WAITS_SECONDS:
        if response.status_code != 429:
            break
        retry_after = response.headers.get("Retry-After", "")
        wait = int(retry_after) if retry_after.isdecimal() else default_wait
        if _rate_limit_waited + wait > RATE_LIMIT_WAIT_BUDGET_SECONDS:
            break
        _rate_limit_waited += wait
        logger.warning("官網回 429，等 %d 秒後重試：%s", wait, url)
        time.sleep(wait)
        response = _get(url)
    return _text(response)
