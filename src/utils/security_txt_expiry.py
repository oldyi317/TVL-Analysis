"""讀 repo 裡的 security.txt 到期日，供 .github/workflows/domain-expiry.yml 每週執行（#388）。"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.utils.domain_expiry import Expiry, TAIPEI

DEFAULT_PATH = Path("web/static/.well-known/security.txt")


def parse_expires(text: str) -> datetime:
    for line in text.splitlines():
        name, sep, value = line.partition(":")
        if sep and name.lower() == "expires":
            raw = value.strip()
            break
    else:
        raise ValueError("找不到 Expires 欄位")

    try:
        expires = datetime.fromisoformat(raw)
    except ValueError as e:
        raise ValueError(f"Expires 格式不對：{raw}") from e
    if expires.tzinfo is None:
        raise ValueError(f"Expires 沒有時區：{raw}")
    return expires


def check(text: str, now: datetime, threshold: int) -> Expiry:
    expires = parse_expires(text)
    days_left = (expires - now).days
    return Expiry(expires, days_left, days_left < threshold)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="讀 security.txt 的到期日")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--threshold", type=int, default=60, help="剩餘天數少於這個數就算該提醒（預設 60）")
    args = parser.parse_args(argv)

    try:
        text = args.path.read_text(encoding="utf-8")
        result = check(text, datetime.now(timezone.utc), args.threshold)
    except (OSError, ValueError) as e:
        print(f"讀不到 security.txt 的到期日：{e}", file=sys.stderr)
        return 1

    expires_text = result.expires.astimezone(TAIPEI).strftime("%Y-%m-%d %H:%M") + "（台灣時間）"
    print(f"security.txt 到期日 {expires_text}，剩 {result.days_left} 天（門檻 {args.threshold} 天）")
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(f"expires={expires_text}\ndays_left={result.days_left}\ndue={str(result.due).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
