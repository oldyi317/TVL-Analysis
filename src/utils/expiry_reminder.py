"""到期提醒的共用流程：算剩幾天、印出結果、把結果寫給 .github/workflows/domain-expiry.yml。到期日從哪裡來由各來源模組決定。"""
import os
import sys
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

TAIPEI = timezone(timedelta(hours=8))


class Expiry(NamedTuple):
    expires: datetime
    days_left: int
    due: bool


def evaluate(expires: datetime, now: datetime, threshold: int) -> Expiry:
    days_left = (expires - now).days
    return Expiry(expires, days_left, days_left < threshold)


def run(read_expires: Callable[[], datetime], threshold: int, subject: str, failure: str) -> int:
    try:
        result = evaluate(read_expires(), datetime.now(timezone.utc), threshold)
    except (OSError, ValueError) as e:
        print(f"{failure}：{e}", file=sys.stderr)
        return 1

    expires_text = result.expires.astimezone(TAIPEI).strftime("%Y-%m-%d %H:%M") + "（台灣時間）"
    print(f"{subject} 到期日 {expires_text}，剩 {result.days_left} 天（門檻 {threshold} 天）")
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(f"expires={expires_text}\ndays_left={result.days_left}\ndue={str(result.due).lower()}\n")
    return 0
