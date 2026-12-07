import type { CurrentScore, CurrentScores, SetScore } from '#lib/data/types.js';
import { formatTaipeiDate, formatTaipeiHourMinute } from '#lib/datetime.js';
import { isPlayed, setsWon, winnerSide, type Side } from '#lib/match.js';
import type { Group } from '#lib/site.js';

const FIVE_HOURS_MS = 5 * 60 * 60 * 1000;

function scheduledStartMs(date: string, startTime: string | null | undefined): number | null {
	if (!startTime || !/^\d{2}:\d{2}$/.test(startTime)) return null;
	const ms = Date.parse(`${date}T${startTime}:00+08:00`);
	return Number.isNaN(ms) ? null : ms;
}

export type CardMatchInput = {
	game_id?: number;
	group?: Group;
	home?: { group: Group };
	date: string;
	start_time?: string | null;
	sets: readonly SetScore[];
	golden_set?: SetScore | null;
};

export type MatchCardState = {
	kind: 'pending' | 'ongoing' | 'finished' | 'played';
	homeSets: number;
	awaySets: number;
	winner: Side | null;
	sets: readonly SetScore[];
	goldenScore: SetScore | null;
	currentSetLabel: string | null;
	updatedAt: string | null;
	showWinProb: boolean;
	shouldRead: boolean;
};

const BASE_STATE: MatchCardState = {
	kind: 'pending',
	homeSets: 0,
	awaySets: 0,
	winner: null,
	sets: [],
	goldenScore: null,
	currentSetLabel: null,
	updatedAt: null,
	showWinProb: false,
	shouldRead: false
};

export function scoreKey(group: Group, gameId: number): string {
	return `${group}:${gameId}`;
}

function matchesCard(match: CardMatchInput, score: CurrentScore | undefined): score is CurrentScore {
	if (!score || match.game_id === undefined) return false;
	const group = match.group ?? match.home?.group;
	return group !== undefined && score.group === group && score.game_id === match.game_id;
}

function shouldReadMatch(match: CardMatchInput, now: Date): boolean {
	if (isPlayed(match)) return false;
	const startMs = scheduledStartMs(match.date, match.start_time);
	if (startMs === null) return false;
	if (formatTaipeiDate(now) !== match.date) return false;
	const elapsed = now.getTime() - startMs;
	return elapsed >= 0 && elapsed <= FIVE_HOURS_MS;
}

export function resolveMatchCard(
	match: CardMatchInput,
	score: CurrentScore | undefined,
	now: Date = new Date()
): MatchCardState {
	if (isPlayed(match)) {
		const [homeSets, awaySets] = setsWon(match.sets);
		return {
			...BASE_STATE,
			kind: 'played',
			homeSets,
			awaySets,
			winner: winnerSide(match.sets),
			sets: match.sets,
			goldenScore: match.golden_set ?? null
		};
	}

	const shouldRead = shouldReadMatch(match, now);
	if (!matchesCard(match, score)) {
		return { ...BASE_STATE, showWinProb: true, shouldRead };
	}

	const updatedAt = formatTaipeiHourMinute(score.fetched_at);
	if (score.status === 'ongoing') {
		return {
			...BASE_STATE,
			kind: 'ongoing',
			homeSets: score.home_sets_won,
			awaySets: score.away_sets_won,
			sets: score.sets,
			currentSetLabel: score.golden_set ? '黃金決勝局' : `第 ${score.sets.length} 局`,
			updatedAt,
			shouldRead
		};
	}

	const winner: Side | null =
		score.home_sets_won > score.away_sets_won
			? 'home'
			: score.away_sets_won > score.home_sets_won
				? 'away'
				: null;

	return {
		...BASE_STATE,
		kind: 'finished',
		homeSets: score.home_sets_won,
		awaySets: score.away_sets_won,
		winner,
		sets: score.golden_set ? [] : score.sets,
		goldenScore: score.golden_set ? score.sets[0] : null,
		updatedAt,
		shouldRead
	};
}

// 頁面在表定開賽前就開著時，用來預約到今天下一場開賽時間的計時
export function nextStartDelayMs(matches: readonly CardMatchInput[], now: Date = new Date()): number | null {
	const today = formatTaipeiDate(now);
	const nowMs = now.getTime();
	let minDelay: number | null = null;
	for (const match of matches) {
		if (isPlayed(match) || match.date !== today) continue;
		const startMs = scheduledStartMs(match.date, match.start_time);
		if (startMs === null) continue;
		const delay = startMs - nowMs;
		if (delay > 0 && (minDelay === null || delay < minDelay)) minDelay = delay;
	}
	return minDelay;
}

const TAIPEI_DATE_TIME = /^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?\+08:00$/;

function isPlainObject(value: unknown): value is Record<string, unknown> {
	return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNonNegativeInt(value: unknown): value is number {
	return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function isValidTaipeiDateTime(value: unknown): value is string {
	if (typeof value !== 'string' || !TAIPEI_DATE_TIME.test(value)) return false;
	return !Number.isNaN(Date.parse(value.replace(/[Tt ]/, 'T')));
}

function parseSetScore(value: unknown): SetScore | null {
	if (!Array.isArray(value) || value.length !== 2) return null;
	if (!isNonNegativeInt(value[0]) || !isNonNegativeInt(value[1])) return null;
	return [value[0], value[1]];
}

function parseSets(value: unknown): CurrentScore['sets'] | null {
	if (!Array.isArray(value) || value.length < 1 || value.length > 5) return null;
	const sets: SetScore[] = [];
	for (const item of value) {
		const parsed = parseSetScore(item);
		if (!parsed) return null;
		sets.push(parsed);
	}
	return sets as CurrentScore['sets'];
}

function parseCurrentScore(value: unknown): CurrentScore | null {
	if (!isPlainObject(value)) return null;
	const { group, game_id, status, sets, home_sets_won, away_sets_won, golden_set, fetched_at } = value;
	if (group !== 'men' && group !== 'women') return null;
	if (typeof game_id !== 'number' || !Number.isInteger(game_id)) return null;
	if (status !== 'ongoing' && status !== 'finished') return null;
	const parsedSets = parseSets(sets);
	if (!parsedSets) return null;
	if (!isNonNegativeInt(home_sets_won) || home_sets_won > 3) return null;
	if (!isNonNegativeInt(away_sets_won) || away_sets_won > 3) return null;
	if (typeof golden_set !== 'boolean') return null;
	if (!isValidTaipeiDateTime(fetched_at)) return null;
	return {
		group,
		game_id,
		status,
		sets: parsedSets,
		home_sets_won,
		away_sets_won,
		golden_set,
		fetched_at
	};
}

// 執行期不帶進 ajv，手寫驗證與 web/schema/current_scores.schema.json 保持一致（多出的未知欄位忽略以相容舊版）
export function parseCurrentScores(data: unknown): CurrentScores | null {
	if (!isPlainObject(data)) return null;
	const { version, generated_at, next_read_seconds, matches } = data;
	if (version !== 1) return null;
	if (!isValidTaipeiDateTime(generated_at)) return null;
	if (
		next_read_seconds !== null &&
		(typeof next_read_seconds !== 'number' || !Number.isInteger(next_read_seconds) || next_read_seconds < 15)
	) {
		return null;
	}
	if (!Array.isArray(matches)) return null;
	const parsedMatches: CurrentScore[] = [];
	for (const item of matches) {
		const parsed = parseCurrentScore(item);
		if (!parsed) return null;
		parsedMatches.push(parsed);
	}
	return { version: 1, generated_at, next_read_seconds, matches: parsedMatches };
}
