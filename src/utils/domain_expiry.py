"""查 .tw 網域的到期日（TWNIC 的 RDAP 公開查詢），供 .github/workflows/domain-expiry.yml 每週執行。"""
import argparse
import json
import sys
from datetime import datetime
from urllib.request import urlopen

from src.utils.expiry_reminder import Expiry, evaluate, run

RDAP_URL = "https://ccrdap.twnic.tw/tw/domain/{domain}"


def _expiration(payload) -> datetime:
    try:
        raw = next(e["eventDate"] for e in payload["events"] if e["eventAction"] == "expiration")
        expires = datetime.fromisoformat(raw)
    except (KeyError, TypeError, StopIteration, ValueError) as e:
        raise ValueError(f"回應裡找不到可用的到期日（{e!r}）") from e
    if expires.tzinfo is None:
        raise ValueError(f"到期日沒有時區：{raw}")
    return expires


def check(payload, now: datetime, threshold: int) -> Expiry:
    return evaluate(_expiration(payload), now, threshold)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="查 .tw 網域的到期日")
    parser.add_argument("--domain", default="vstat.tw")
    parser.add_argument("--threshold", type=int, default=90, help="剩餘天數少於這個數就算該提醒（預設 90）")
    args = parser.parse_args(argv)

    def read_expires() -> datetime:
        with urlopen(RDAP_URL.format(domain=args.domain), timeout=30) as resp:
            return _expiration(json.load(resp))

    return run(read_expires, args.threshold, args.domain, f"查不到 {args.domain} 的到期日")


if __name__ == "__main__":
    sys.exit(main())
