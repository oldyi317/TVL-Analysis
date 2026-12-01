"""官網取頁。只取頁：失敗一律拋 requests 的例外，不接、不記 log、不重試。

拿到失敗後怎麼辦由各步驟在呼叫處決定，四個步驟刻意不同（吞掉當沒這一頁，或往上拋讓整輪失敗）；
對照表與出處在 docs/ops/daily-crawl.md「各步驟取頁失敗時會怎樣」。要改某一步的處置，改那一步，不要改這裡。
"""

import requests

from src.utils.constants import EXT_HEADERS


def fetch_html(url: str) -> str:
    response = requests.get(url, headers=EXT_HEADERS, timeout=15)
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.text
