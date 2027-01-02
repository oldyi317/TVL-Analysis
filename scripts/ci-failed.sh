#!/usr/bin/env bash
# PR 或某次 run 的 CI 為什麼紅：每個失敗的 job 印失敗的步驟、失敗摘要與完整 log 存到哪個檔。
# 這台的 gh 沒有 `gh pr checks --json`，PR 的檢查改從 `gh pr view --json statusCheckRollup` 讀。
#
# 用法：bash scripts/ci-failed.sh <PR 編號> | --run <run id>
# 改這個檔之後跑變異驗證：
#   python scripts/mutate.py scripts/mutations/ci-failed.json --copy -- python -m pytest tests/test_ci_failed.py -q -x
set -uo pipefail

repo=oldyi317/TVL-Analysis
max_lines=40
# jq 的失敗定義：PR 檢查的結論是大寫、run 的 job 與步驟是小寫，一起認
is_failed='def is_failed: .conclusion // "" | ascii_downcase | . == "failure" or . == "timed_out";'

usage() { echo "用法：bash scripts/ci-failed.sh <PR 編號> | --run <run id>" >&2; exit 2; }

# 依序試 Playwright、pytest、vitest 的失敗行；都沒有就印最後 15 行。
# 計數、統計行一定印，失敗明細只印到和它們合計 max_lines 行
summarize() {
	awk -F '\t' -v max="$max_lines" -v file="$1" '
		{
			line = $0
			if (NF >= 3) { sub(/^[^\t]*\t[^\t]*\t/, "", line) }
			sub(/^(\xef\xbb\xbf)?[0-9]+-[0-9]+-[0-9]+T[0-9:.]+Z ?/, "", line)
			gsub(/\033\[[0-9;]*m/, "", line)
			all[++n] = line
		}
		line ~ /^ +[0-9]+\) .* › / { pw[++p] = line; titled = 1; next }
		titled && line ~ /^ +([A-Za-z]*Error:|Expected|Received|Test timeout of .* exceeded)/ { pw[++p] = line }
		line ~ /^ +[0-9]+ (failed|passed|flaky|skipped|did not run|interrupted)( \([0-9.]+[a-z]+\))?$/ { count[++c] = line }
		line ~ /^FAILED tests\// { py[++f] = line }
		line ~ /^(=+ )?[0-9]+ [a-z]+.* in [0-9.]+s( \([0-9:]+\))?( =+)?$/ { pystat = line }
		line ~ /^ *FAIL / { vi[++v] = line }
		line ~ /^ *Tests +.*failed/ { vistat = line }
		END {
			if (titled) { for (i = 1; i <= p; i++) out[++o] = pw[i]; for (i = 1; i <= c; i++) stat[++t] = count[i] }
			else if (f) { for (i = 1; i <= f; i++) out[++o] = py[i]; if (pystat != "") stat[++t] = pystat }
			else if (v) { for (i = 1; i <= v; i++) out[++o] = vi[i]; if (vistat != "") stat[++t] = vistat }
			else { for (i = n > 15 ? n - 14 : 1; i <= n; i++) out[++o] = all[i] }
			keep = o + t > max ? max - t : o
			for (i = 1; i <= keep; i++) print out[i]
			if (o > keep) printf "（摘要還有 %d 行，看 %s）\n", o - keep, file
			for (i = 1; i <= t; i++) print stat[i]
		}' "$1"
}

# $1 run id、$2 job id；抓不到 log 回 1
report() {
	local found name steps file
	found=$(gh run view "$1" --repo "$repo" --json jobs --jq "$is_failed .jobs[] | select(.databaseId == $2)
		| [.name, ([.steps[] | select(is_failed) | .name] | join(\"、\"))] | @tsv") || exit 1
	IFS=$'\t' read -r name steps <<< "$found"
	printf '== %s（run %s、job %s）\n' "${name:-?}" "$1" "$2"
	printf '失敗的步驟：%s\n' "${steps:-查不到}"
	file=$dir/job-$2.log
	gh run view "$1" --repo "$repo" --job "$2" --log-failed > "$file" || { echo "抓不到 job $2 的 log" >&2; echo; return 1; }
	summarize "$file"
	printf '完整 log：%s\n\n' "$file"
}

# 每列一項：「F <run id> <job id>」是失敗的 job，「X <名稱> <網址>」是不在 GitHub Actions 的失敗檢查，「R」是還在跑
case $# in
1)
	[[ $1 =~ ^[1-9][0-9]*$ ]] || usage
	subject="PR #$1"
	items=$(gh pr view "$1" --repo "$repo" --json statusCheckRollup --jq "$is_failed"' .statusCheckRollup[]
		| if is_failed then
				((.detailsUrl | capture("/actions/runs/(?<r>[0-9]+)/job/(?<j>[0-9]+)") | "F\t\(.r)\t\(.j)")
					// "X\t\(.name)\t\(.detailsUrl)")
			elif .status != null and .status != "COMPLETED" then "R"
			else empty end') || exit 1
	;;
2)
	[[ $1 == --run && $2 =~ ^[1-9][0-9]*$ ]] || usage
	subject="run $2"
	items=$(gh run view "$2" --repo "$repo" --json jobs --jq "$is_failed .jobs[]
		| if is_failed then \"F\t$2\t\(.databaseId)\"
			elif .status != \"completed\" then \"R\"
			else empty end") || exit 1
	;;
*) usage ;;
esac

if ! grep -q '^[FX]' <<< "$items"; then
	running=$(grep -c '^R' <<< "$items")
	note=
	[ "$running" -eq 0 ] || note="，還在跑的有 $running 項"
	echo "$subject 沒有失敗的檢查$note"
	exit 0
fi

dir=$(mktemp -d) || exit 1
status=0
while IFS=$'\t' read -r -u 3 kind rest; do
	case $kind in
	F)
		IFS=$'\t' read -r run_id job_id <<< "$rest"
		report "$run_id" "$job_id" || status=1
		;;
	X)
		IFS=$'\t' read -r check_name url <<< "$rest"
		printf '== %s\n沒有 Actions 的 log，看 %s\n\n' "$check_name" "$url"
		;;
	esac
done 3<<< "$items"
exit "$status"
