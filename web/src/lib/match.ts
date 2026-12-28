import type { SeasonTeam } from '#lib/site.js';

export type SetScore = [number, number];
export type Side = 'home' | 'away';

export function isPlayed(match: { sets: readonly unknown[] }): boolean {
	return match.sets.length > 0;
}

const FOLDED_MATCH_LIMIT = 4;

export function foldedMatches<T extends { sets: readonly unknown[] }>(matches: readonly T[]): T[] {
	const played = matches.filter(isPlayed);
	const unplayed = matches.filter((m) => !isPlayed(m));
	const unplayedCount = Math.min(unplayed.length, Math.max(2, FOLDED_MATCH_LIMIT - played.length));
	const playedCount = Math.min(played.length, FOLDED_MATCH_LIMIT - unplayedCount);
	const picked = new Set<T>([
		...played.slice(played.length - playedCount),
		...unplayed.slice(0, unplayedCount)
	]);
	return matches.filter((m) => picked.has(m));
}

// 各局比分 → 雙方贏得的局數
export function setsWon(sets: readonly SetScore[]): [number, number] {
	let home = 0;
	let away = 0;
	for (const [h, a] of sets) {
		if (h > a) home++;
		else if (a > h) away++;
	}
	return [home, away];
}

// 先拿三局的是勝方；未開打或資料不全回 null
export function winnerSide(sets: readonly SetScore[]): Side | null {
	const [home, away] = setsWon(sets);
	if (home >= 3 && home > away) return 'home';
	if (away >= 3 && away > home) return 'away';
	return null;
}

type TeamMatch = { home: { team_id: number }; away: { team_id: number }; sets: readonly SetScore[] };

// 兩隊交手各贏幾場：只看正規局數（黃金決勝局不計入戰績），未開打或資料不全不算
export function headToHead(matches: readonly TeamMatch[], teamA: number, teamB: number): [number, number] {
	let a = 0;
	let b = 0;
	for (const m of matches) {
		const ids = [m.home.team_id, m.away.team_id];
		if (!ids.includes(teamA) || !ids.includes(teamB)) continue;
		const side = winnerSide(m.sets);
		if (!side) continue;
		if (m[side].team_id === teamA) a++;
		else b++;
	}
	return [a, b];
}

export function headToHeadText([a, b]: [number, number], nameA: string, nameB: string): string {
	if (a + b === 0) return '本季尚未交手';
	return `本季交手 ${a + b} 場：${nameA} ${a} 勝，${nameB} ${b} 勝`;
}

export type StyleMatch = {
	game_id?: number;
	date: string;
	weekday: string;
	venue: string;
	home: SeasonTeam;
	away: SeasonTeam;
	sets: SetScore[];
	golden_set?: SetScore | null;
	start_time?: string | null;
	home_win_prob?: number | null;
};

// 「總決賽 第 19 週」；沒有階段就只有週次，兩者都沒有回 null
export function stageLabel(stage: string | null, week: number | null): string | null {
	const parts = [stage, week === null ? null : `第 ${week} 週`].filter((p) => p !== null);
	return parts.length ? parts.join(' ') : null;
}

export type MonthGroup<T extends { date: string }> = {
	key: string;
	label: string;
	short: string;
	matches: T[];
};

// 依「YYYY-MM」分段，輸入已依日期排序時輸出順序不變
export function groupByMonth<T extends { date: string }>(matches: readonly T[]): MonthGroup<T>[] {
	const groups: MonthGroup<T>[] = [];
	for (const match of matches) {
		const key = match.date.slice(0, 7);
		const last = groups.at(-1);
		if (last && last.key === key) {
			last.matches.push(match);
			continue;
		}
		const [year, month] = key.split('-');
		const m = Number(month);
		groups.push({ key, label: `${year} 年 ${m} 月`, short: `${m}月`, matches: [match] });
	}
	return groups;
}

// 每個比賽日第一場的錨點 id；同一天其餘場次不在 Map 裡，整頁每個 id 只出現一次
export function dayAnchors<T extends { date: string }>(matches: readonly T[]): Map<T, string> {
	const anchors = new Map<T, string>();
	const seen = new Set<string>();
	for (const match of matches) {
		if (seen.has(match.date)) continue;
		seen.add(match.date);
		anchors.set(match, `d-${match.date}`);
	}
	return anchors;
}

type Dated = { date: string; start_time?: string | null; sets: readonly unknown[] };

// 最近一個有已完賽場次的比賽日，回該日全部已完賽場次（保持原順序）
export function latestMatchDay<T extends Dated>(
	matches: readonly T[]
): { date: string; matches: T[] } | null {
	const played = matches.filter(isPlayed);
	if (played.length === 0) return null;
	const date = played.reduce((max, m) => (m.date > max ? m.date : max), played[0].date);
	return { date, matches: played.filter((m) => m.date === date) };
}

function startsBefore(a: Dated, b: Dated): boolean {
	if (a.date !== b.date) return a.date < b.date;
	if (!a.start_time) return false;
	return !b.start_time || a.start_time < b.start_time;
}

export function unplayedMatches<T extends Dated>(matches: readonly T[]): T[] {
	return matches
		.filter((m) => !isPlayed(m))
		.sort((a, b) => (startsBefore(a, b) ? -1 : startsBefore(b, a) ? 1 : 0));
}

export function nextMatch<T extends Dated>(matches: readonly T[]): T | null {
	return unplayedMatches(matches)[0] ?? null;
}

// 主隊賽前勝率 (0–1) → 兩隊整數百分比，相加必為 100；算不出回 null
export function winProbPercent(p: number | null | undefined): [number, number] | null {
	if (p === null || p === undefined) return null;
	const home = Math.round(p * 100);
	return [home, 100 - home];
}

export const WIN_PROB_NOTE =
	'依兩隊近 3 至 5 場技術統計推估，未考慮對手強度與主客場；開季初以上季末近況為準。交叉驗證準確率約 0.64，僅供參考。';
