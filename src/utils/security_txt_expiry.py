"""讀 repo 裡的 security.txt 到期日，供 .github/workflows/domain-expiry.yml 每週執行（#388）。"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

from src.utils.expiry_reminder import Expiry, evaluate, run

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
    return evaluate(parse_expires(text), now, threshold)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="讀 security.txt 的到期日")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--threshold", type=int, default=60, help="剩餘天數少於這個數就算該提醒（預設 60）")
    args = parser.parse_args(argv)

    return run(
        lambda: parse_expires(args.path.read_text(encoding="utf-8")),
        args.threshold,
        "security.txt",
        "讀不到 security.txt 的到期日",
    )


if __name__ == "__main__":
    sys.exit(main())
