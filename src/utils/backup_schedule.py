"""備援排程的判斷：過去 24 小時有沒有由 workflow_dispatch 啟動且成功的每日更新 run（#295）。

供 scripts/backup_update.sh 呼叫。exit 0＝有，這次備援排程略過；exit 1＝沒有或查不到，要補跑。
"""
from datetime import datetime, timedelta, timezone
import sys

from src.utils.delivery_metrics import GhError, REPO, gh_api

WINDOW = timedelta(hours=24)
RUNS_ENDPOINT = f"repos/{REPO}/actions/workflows/daily-crawl.yml/runs?per_page=100"


def should_backfill(runs: list[dict], now: datetime) -> bool:
    for run in runs:
        if (
            run["event"] == "workflow_dispatch"
            and run["conclusion"] == "success"
            and now - datetime.fromisoformat(run["created_at"]) <= WINDOW
        ):
            return False
    return True


def main(now: datetime | None = None) -> int:
    current = datetime.now(timezone.utc) if now is None else now
    try:
        runs = gh_api(RUNS_ENDPOINT)["workflow_runs"]
        backfill = should_backfill(runs, current)
    except (GhError, KeyError, TypeError, ValueError) as e:
        print(f"::warning::取不到每日更新的 run 清單，當作沒有被準時觸發：{e}")
        return 1
    if not backfill:
        print("過去 24 小時已有由 workflow_dispatch 啟動且成功的每日更新，這次備援排程略過。")
        return 0
    print("過去 24 小時沒有由 workflow_dispatch 啟動且成功的每日更新，這次備援排程照整包補跑。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
