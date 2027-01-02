#!/usr/bin/env bash
# 在自己挑的空 port 起 preview 跑 Playwright，不會沿用 4173 上別的 worktree 的 preview。
# 不自己 build：web/build/ 要先由 npm run build 產生。
# Playwright 經 scripts/isolated-net.sh 跑在自己的 network namespace 裡（主機 Wi-Fi 重連不會中斷測試的請求，#304）；測試連不到外部網路。
#
# 用法：bash scripts/e2e.sh [--repeat N [--busy N] | --profile] [spec…]
#   spec：以 web/ 為起點，例如 e2e/smoke.e2e.ts；不給就跑整套
#   --repeat N：連跑 N 輪，每輪印出 passed／failed／flaky／skipped，任何一輪失敗就以非零結束；
#               skip 原因第 1 輪印一次，之後只印與第 1 輪不同的；失敗的輪逐個現場印頁面有沒有顯示「離線中」
#   --busy N：和 --repeat 一起用；每輪起 N 個空轉程序再跑（重現機器忙時的失敗），每輪印開始與結束時的 load average
#   --profile：跑一輪，再從 Playwright 的 JSON 報表印實際 worker 數、測試數、逐檔耗時與最慢的測試
# 環境變數：TVL_PYTHON（預設 ~/venvs/tvl/bin/python）、PW_PORT（預設每輪挑一個空的 port）、
#   TVL_BUSY_SECONDS（空轉程序最多活幾秒，預設 900：腳本被強制結束、收不掉它們時的上限）
# 開跑前自己排隊拿全機的鎖：整套與 --repeat 排隊；參數裡有 spec 路徑（e2e/… 或 .ts）或 -g／--grep 的不排。
#   環境變數見 scripts/machine-lock.sh。
set -uo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
python=${TVL_PYTHON:-$HOME/venvs/tvl/bin/python}

usage() {
	echo "用法：bash scripts/e2e.sh [--repeat N [--busy N] | --profile] [spec…]" >&2
	exit 2
}

repeat=0
busy=0
profile=0
specs=()
while [ $# -gt 0 ]; do
	case $1 in
		--repeat)
			[[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage
			repeat=$2
			shift 2
			;;
		--busy)
			[[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage
			busy=$2
			shift 2
			;;
		--profile)
			profile=1
			shift
			;;
		*)
			specs+=("$1")
			shift
			;;
	esac
done
if [ "$repeat" -gt 0 ] && [ "$profile" -eq 1 ]; then
	usage
fi
if [ "$busy" -gt 0 ] && [ "$repeat" -eq 0 ]; then
	usage
fi

if [ ! -d "$repo/web/build" ]; then
	echo "找不到 web/build/：先在 web/ 跑 npm run build" >&2
	exit 1
fi

# 預設排隊，看得出是挑著跑的（開發中反覆跑的）才不排；Playwright 的旗標值可以分開寫，不能靠「不以 - 開頭」認 spec
whole=1
for spec in "${specs[@]}"; do
	case $spec in
		-g | --grep | --grep=* | e2e/* | *.ts | *.ts:*) whole=0 ;;
	esac
done
if [ "$repeat" -gt 0 ] || [ "$whole" -eq 1 ]; then
	# shellcheck source=scripts/machine-lock.sh
	. "$repo/scripts/machine-lock.sh"
	machine_lock scripts/e2e.sh "$repo"
fi

# types.d.ts 與 logos.json 由 npm run gen 重寫（check、build 都會跑它），比建置新不代表原始碼改過
version=$repo/web/build/_app/version.json
if [ -f "$version" ]; then
	newer=$(find "$repo/web/src" "$repo/web/static" -type f -newer "$version" \
		! -path "$repo/web/src/lib/data/types.d.ts" ! -path "$repo/web/src/lib/data/logos.json" -print -quit 2> /dev/null)
	[ -z "$newer" ] || echo "注意：web/build/ 比原始碼舊（${newer#"$repo/"} 在建置之後改過）；要測現在的程式，先在 web/ 跑 npm run build"
fi

bash "$repo/scripts/busy-warning.sh"

free_port() {
	"$python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}

# 挑不到 port 就停：PW_PORT 空著會退回 4173 並沿用別人的 preview
next_port() {
	port=${PW_PORT:-$(free_port)}
	[ -n "$port" ] || { echo "挑不到空的 port（$python）" >&2; exit 1; }
}

cd "$repo/web" || exit 1

if [ "$profile" -eq 1 ]; then
	next_port
	report=$(mktemp -d "${TMPDIR:-/tmp}/tvl-e2e-profile.XXXXXX")/report.json
	echo "e2e（profile）：port $port，報表 $report"
	PW_PORT=$port PLAYWRIGHT_JSON_OUTPUT_FILE=$report \
		bash "$repo/scripts/isolated-net.sh" npx playwright test --reporter=list,./e2e/skip-reporter.ts,json "${specs[@]}"
	rc=$?
	echo
	"$python" "$repo/scripts/e2e_profile.py" "$report" || exit 1
	exit "$rc"
fi

if [ "$repeat" -eq 0 ]; then
	next_port
	echo "e2e：port $port"
	PW_PORT=$port exec bash "$repo/scripts/isolated-net.sh" npx playwright test "${specs[@]}"
fi

# 有內容才逐行輸出：空字串給 comm 會被當成一行空白
lines() {
	[ -z "$1" ] || printf '%s\n' "$1"
}

load() {
	cut -d' ' -f1 /proc/loadavg
}

busy_seconds=${TVL_BUSY_SECONDS:-900}
pids=()
stop_spinners() {
	[ ${#pids[@]} -eq 0 ] && return
	kill "${pids[@]}" 2> /dev/null
	wait "${pids[@]}" 2> /dev/null
	pids=()
}
# timeout 自成 process group，Ctrl-C 傳不到，要靠這裡收；收 timeout 它會一併結束底下的 bash
trap stop_spinners EXIT
# Playwright 自己接住 Ctrl-C 正常結束時，bash 會接著跑下一輪：明講到此為止
trap 'exit 130' INT

logs=$(mktemp -d "${TMPDIR:-/tmp}/tvl-e2e.XXXXXX")
failed=0
for round in $(seq "$repeat"); do
	next_port
	start=$SECONDS
	log=$logs/$round.log
	mark=✓ note=
	load_note=
	if [ "$busy" -gt 0 ]; then
		# 每輪重起：空轉程序有存活上限，只起一次的話跑久了後面幾輪沒有負載
		for _ in $(seq "$busy"); do
			# 輸出丟掉：腳本被強制結束時，空轉程序不能佔著呼叫端的管線
			timeout "$busy_seconds" bash -c 'while :; do :; done' > /dev/null 2>&1 &
			pids+=($!)
		done
		load_start=$(load)
	fi
	if ! PW_PORT=$port bash "$repo/scripts/isolated-net.sh" npx playwright test --output "$logs/$round" "${specs[@]}" > "$log" 2>&1; then
		mark=✗ note="  （$log）"
		failed=$((failed + 1))
	fi
	if [ "$busy" -gt 0 ]; then
		load_note="  load $load_start → $(load)"
		kill -0 "${pids[0]}" 2> /dev/null || load_note+="（空轉程序到了 $busy_seconds 秒上限，後段沒有負載）"
		stop_spinners
	fi
	printf '%s 第 %d/%d 輪  %4ds  port %s%s%s\n' "$mark" "$round" "$repeat" $((SECONDS - start)) "$port" "$load_note" "$note"
	# 結尾的計數區塊（含失敗、flaky 的測試名稱）；沒有計數就是沒跑起來，改印 log 末段
	summary=$(awk '/^ +[0-9]+ (passed|failed|flaky|skipped|interrupted|did not run)/ { p = 1 } p' "$log")
	[ -n "$summary" ] || summary=$(tail -n 15 "$log")
	sed 's/^/  /' <<< "$summary"
	if [ "$mark" = ✗ ]; then
		# 只認頁面快照的 status 那一行；同一個檔後面附的測試原始碼也會有「離線中」
		while IFS= read -r context; do
			verdict=沒有頁面快照，看不出有沒有顯示
			grep -q '^# Page snapshot' "$context" && verdict=頁面沒有顯示
			grep -Eq '^ *- status( \[[^]]*\])*: "?離線中' "$context" && verdict=頁面有顯示
			echo "    $verdict「離線中」：$(basename "$(dirname "$context")")"
		done < <(find "$logs/$round" -name error-context.md 2> /dev/null | sort)
	fi
	# 並行時 skip 的順序每輪不同，排序後再比
	skips=$(grep '跳過：' "$log" | sort)
	if [ "$round" -eq 1 ]; then
		first_skips=$skips
		lines "$skips" | sed 's/^/  /'
	elif [ "$skips" != "$first_skips" ]; then
		echo "    略過原因與第 1 輪不同："
		comm -23 <(lines "$first_skips") <(lines "$skips") | sed 's/^ */      少了：/'
		comm -13 <(lines "$first_skips") <(lines "$skips") | sed 's/^ */      多了：/'
	fi
done

echo
if [ "$failed" -gt 0 ]; then
	echo "$failed/$repeat 輪失敗（log 與失敗現場在 $logs）"
	exit 1
fi
echo "$repeat 輪全過（log 在 $logs）"
