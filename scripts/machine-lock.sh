# shellcheck shell=bash
# 給 source 的函式庫：重工作開跑前拿全機的鎖 ~/.cache/machine-heavy.lock，一次只跑一個，其他的排隊。
# 用法：machine_lock <寫進 holder 檔的腳本名> <目錄>；拿到回 0，拿不到或出錯直接以非零結束腳本。
# 和 ckad-exam-sim 是同一套協定（同一把鎖、<鎖檔>.holder 的格式、下面前三個環境變數）；
# 協定的正本在這台機器的 /mnt/d/AGENTS-environment.md「壓力測試與量耗時」，改格式先改那裡。
# 改這個檔之後跑變異驗證：
#   python scripts/mutate.py scripts/mutations/machine-lock.json --copy -- python -m pytest tests/test_machine_lock.py -q -x
#   MACHINE_HEAVY_LOCK                  鎖檔路徑，預設 ~/.cache/machine-heavy.lock
#   MACHINE_HEAVY_LOCK_WAIT_SECONDS     最多等幾秒，預設 1800
#   MACHINE_HEAVY_LOCK_SKIP             非空就不排隊
#   MACHINE_HEAVY_LOCK_REPORT_SECONDS   等的期間幾秒印一行進度，預設 60（給測試縮短用）

# holder 檔別的程序也會寫：逐行切 =，不 source 也不 eval。結果放進呼叫端的 info
_machine_lock_read() {
	local line
	while IFS= read -r line || [ -n "$line" ]; do
		[[ $line == *=* && -n ${line%%=*} ]] && info[${line%%=*}]=${line#*=}
	done 2> /dev/null < "$1"
}

_machine_lock_waiting_on() {
	local holder=$1 verb=$2
	local -A info=()
	_machine_lock_read "$holder"
	if ! [[ ${info[pid]-} =~ ^[0-9]+$ && -d /proc/${info[pid]} ]]; then
		echo "拿著的程序沒有留下是誰"
		return
	fi
	echo "$verb ${info[script]-?}（目錄 ${info[dir]-?}，${info[started]-?} 開始，pid ${info[pid]}）"
}

# holder 檔寫的是不是自己或自己的祖先程序
_machine_lock_held_above() {
	local -A info=()
	local pid=$$ stat
	_machine_lock_read "$1"
	while [ "$pid" -gt 1 ]; do
		[ "${info[pid]-}" = "$pid" ] && return 0
		read -r -d '' stat 2> /dev/null < "/proc/$pid/stat"
		# 第二欄的程序名可能有空白和括號，從最後一個右括號之後算起：狀態、ppid
		read -r _ pid _ <<< "${stat##*)}"
		[[ $pid =~ ^[0-9]+$ ]] || return 1
	done
	return 1
}

# 鎖是不是掛在外面的 flock 傳下來的 fd 上：只是開著不算，對那個 fd flock 得到才算
_machine_lock_held_by_wrapper() {
	local fd
	for fd in "/proc/$$/fd/"*; do
		[ "$fd" -ef "$1" ] && flock -n "${fd##*/}" && return 0
	done
	return 1
}

# 訊號只送給腳本本身時排隊中的 flock 收不到（背景程序也不理 Ctrl-C），要自己收掉它，不然它留在隊伍裡
_machine_lock_abort() {
	[ -z "$_machine_lock_child" ] || kill -KILL "$_machine_lock_child" 2> /dev/null
	trap - INT TERM HUP
	kill -s "$1" "$$"
}

# 跨專案協定（ckad-exam-sim 同一把鎖）：四行 key=value、順序固定
_machine_lock_record() {
	printf 'script=%s\ndir=%s\nstarted=%s\npid=%s\n' "$2" "$3" "$(date -Iseconds)" "$$" > "$1" && return 0
	echo "寫不了 $1，沒有開始" >&2
	exit 1
}

# 拿著鎖的那一端：先回報一聲，等腳本（$1）不在了就刪自己那份 holder 檔（$2）再結束，鎖跟著放開。
# 靠它收尾而不是 EXIT trap：腳本可能被 SIGKILL，也可能 exec 成別的程式（pid 不變）。
_machine_lock_watcher='
trap "" INT TERM HUP
echo held
exec > /dev/null 2>&1
# 殭屍也算不在了：父程序若先讀完輸出才回收腳本，而這裡還握著 stderr，兩邊會互等
while stat= && { read -r -d "" stat < "/proc/$1/stat"; [[ -n $stat && ${stat##*)} != " Z"* ]]; }; do sleep 0.2; done
if grep -qx "pid=$1" "$2"; then rm -f "$2"; fi'

# _machine_lock_watch <holder 檔> [flock…]：在背景起看門命令。回報了回 0、沒等到鎖回 1，其他失敗直接結束腳本
_machine_lock_watch() {
	local holder=$1 fd rc=0
	shift
	# 鎖掛在背景的持有者上、不在腳本自己的 fd 上，所以腳本留下的子程序（preview）拖不住鎖。
	# 看門命令也拿著鎖的 fd 而且忽略中斷：flock 被訊號打掉時鎖還在，腳本接住訊號接著跑時鎖跟到它結束
	exec {fd}< <(exec "$@" bash -c "$_machine_lock_watcher" machine-lock "$$" "$holder")
	_machine_lock_child=$!
	if read -r <&"$fd"; then
		exec {fd}<&-
		return 0
	fi
	exec {fd}<&-
	wait "$_machine_lock_child" || rc=$?
	# 回收後的 pid 可能被別的程序用掉，_machine_lock_abort 不能再對它送 KILL
	_machine_lock_child=
	[ "$rc" -eq 1 ] && return 1
	echo "flock 結束碼 $rc，拿不到機器鎖，沒有開始" >&2
	exit 1
}

machine_lock() {
	if [ -n "${MACHINE_HEAVY_LOCK_SKIP:-}" ]; then
		echo "設了 MACHINE_HEAVY_LOCK_SKIP，這一輪沒有排隊拿機器鎖" >&2
		return 0
	fi
	local lock=${MACHINE_HEAVY_LOCK:-$HOME/.cache/machine-heavy.lock}
	local limit=${MACHINE_HEAVY_LOCK_WAIT_SECONDS:-1800} report=${MACHINE_HEAVY_LOCK_REPORT_SECONDS:-60}
	if ! [[ $limit =~ ^[0-9]+$ ]]; then
		echo "MACHINE_HEAVY_LOCK_WAIT_SECONDS 要是非負整數，現在是 '$limit'，沒有開始" >&2
		exit 1
	fi
	limit=$((10#$limit))
	if ! command -v flock > /dev/null; then
		echo "找不到 flock（util-linux），沒有開始" >&2
		exit 1
	fi
	if ! mkdir -p "$(dirname "$lock")"; then
		echo "建不出鎖檔的目錄（$lock），沒有開始" >&2
		exit 1
	fi
	# 0 秒一段會變成不睡的迴圈
	if ! [[ $report =~ ^0*[1-9][0-9]*$ ]]; then
		echo "MACHINE_HEAVY_LOCK_REPORT_SECONDS 要是正整數，現在是 '$report'，沒有開始" >&2
		exit 1
	fi
	report=$((10#$report))
	local holder=$lock.holder rc=0
	_machine_lock_watch "$holder" flock -n "$lock" || rc=$?
	if [ "$rc" -eq 0 ]; then
		_machine_lock_record "$holder" "$1" "$2"
		return 0
	fi
	if _machine_lock_held_above "$holder"; then
		echo "上層已經拿著機器鎖，不再排隊" >&2
		return 0
	fi
	if _machine_lock_held_by_wrapper "$lock"; then
		echo "外面包的 flock 已經拿著機器鎖，不再排隊" >&2
		_machine_lock_watch "$holder"
		_machine_lock_record "$holder" "$1" "$2"
		return 0
	fi
	echo "機器鎖 $lock 被拿著，$(_machine_lock_waiting_on "$holder" 在等)；最多等 $limit 秒（MACHINE_HEAVY_LOCK_WAIT_SECONDS 可調）" >&2
	local start=$SECONDS waited=0 segment sig
	_machine_lock_child=
	for sig in INT TERM HUP; do
		# shellcheck disable=SC2064 # 現在就要展開 $sig
		trap "_machine_lock_abort $sig" "$sig"
	done
	while [ "$waited" -lt "$limit" ]; do
		segment=$((limit - waited < report ? limit - waited : report))
		rc=0
		_machine_lock_watch "$holder" flock -w "$segment" "$lock" || rc=$?
		if [ "$rc" -eq 0 ]; then
			echo "等了 $((SECONDS - start)) 秒拿到機器鎖" >&2
			_machine_lock_record "$holder" "$1" "$2"
			trap - INT TERM HUP
			return 0
		fi
		waited=$((waited + segment))
		[ "$waited" -ge "$limit" ] || echo "已經等了 $waited 秒，$(_machine_lock_waiting_on "$holder" 還在等)" >&2
	done
	echo "等了 $waited 秒還拿不到機器鎖 $lock，沒有開始。$(_machine_lock_waiting_on "$holder" 還在等)；上限用 MACHINE_HEAVY_LOCK_WAIT_SECONDS 調" >&2
	exit 1
}
