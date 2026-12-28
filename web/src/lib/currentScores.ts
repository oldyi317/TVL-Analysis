import type { CurrentScore, CurrentScores, SetScore } from '#lib/data/types.js';
import { formatTaipeiDate, formatTaipeiHourMinute } from '#lib/datetime.js';
import { isPlayed, setsWon, unplayedMatches, winnerSide, type Side } from '#lib/match.js';
import type { Group } from '#lib/site.js';

// 與 score/wrangler.json 的 SCORES_WINDOW_HOURS 一致，currentScores.test.ts 會對照
const READ_WINDOW_MS = 5 * 60 * 60 * 1000;
const STALE_AFTER_MS = 5 * 60 * 1000;

export type CardScore = CurrentScore & { stale?: boolean };

export function staleAtMs(fetchedAt: string, generatedAt: string, receivedAtMs: number): number {
	return receivedAtMs + STALE_AFTER_MS - (parseTaipeiDateTime(generatedAt) - parseTaipeiDateTime(fetchedAt));
}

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
	kind: 'pending' | 'ongoing' | 'stale' | 'finished' | 'played';
	homeSets: number;
	awaySets: number;
	winner: Side | null;
	sets: readonly SetScore[];
	goldenScore: SetScore | null;
	currentSetLabel: string | null;
	updatedAt: string | null;
	showWinProb: boolean;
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
	showWinProb: false
};

export function scoreKey(group: Group, gameId: number): string {
	return `${group}:${gameId}`;
}

function matchesCard(match: CardMatchInput, score: CardScore | undefined): score is CardScore {
	if (!score || match.game_id === undefined) return false;
	const group = match.group ?? match.home?.group;
	return group !== undefined && score.group === group && score.game_id === match.game_id;
}

export function resolveMatchCard(
	match: CardMatchInput,
	score: CardScore | undefined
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

	if (!matchesCard(match, score)) {
		return { ...BASE_STATE, showWinProb: true };
	}

	const updatedAt = formatTaipeiHourMinute(score.fetched_at);
	if (score.status === 'ongoing') {
		return {
			...BASE_STATE,
			kind: score.stale === true ? 'stale' : 'ongoing',
			homeSets: score.home_sets_won,
			awaySets: score.away_sets_won,
			sets: score.sets,
			currentSetLabel: score.golden_set ? '黃金決勝局' : `第 ${score.sets.length} 局`,
			updatedAt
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
		updatedAt
	};
}

const HOME_HEADING = {
	pending: '下一場',
	ongoing: '進行中',
	stale: '今日賽事',
	finished: null,
	played: null
} as const;

export function resolveHomeMatch<T extends CardMatchInput & { game_id: number }>(
	matches: readonly T[],
	scoreOf: (gameId: number) => CardScore | undefined
) {
	const cards = unplayedMatches(matches).map((match) => ({
		match,
		card: resolveMatchCard(match, scoreOf(match.game_id))
	}));

	for (const [i, { match, card }] of cards.entries()) {
		const heading = HOME_HEADING[card.kind];
		if (!heading) continue;
		if (card.kind === 'stale' && cards.slice(i + 1).some((later) => later.card.kind !== 'pending')) {
			continue;
		}
		return { match, heading, showWinProb: card.showWinProb };
	}
	return null;
}

export type ReadPlan = { kind: 'read' } | { kind: 'wait'; delayMs: number } | { kind: 'none' };

export function readPlan(matches: readonly CardMatchInput[], now: Date): ReadPlan {
	const today = formatTaipeiDate(now);
	const nowMs = now.getTime();
	let minDelay: number | null = null;
	for (const match of matches) {
		if (isPlayed(match) || match.date !== today) continue;
		const startMs = scheduledStartMs(match.date, match.start_time);
		if (startMs === null) continue;
		const elapsed = nowMs - startMs;
		if (elapsed >= 0 && elapsed <= READ_WINDOW_MS) return { kind: 'read' };
		if (elapsed < 0 && (minDelay === null || -elapsed < minDelay)) minDelay = -elapsed;
	}
	return minDelay === null ? { kind: 'none' } : { kind: 'wait', delayMs: minDelay };
}

const TAIPEI_DATE_TIME = /^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?\+08:00$/;

function isPlainObject(value: unknown): value is Record<string, unknown> {
	return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNonNegativeInt(value: unknown): value is number {
	return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function parseTaipeiDateTime(value: string): number {
	return Date.parse(value.replace(/[Tt ]/, 'T'));
}

function isValidTaipeiDateTime(value: unknown): value is string {
	if (typeof value !== 'string' || !TAIPEI_DATE_TIME.test(value)) return false;
	return !Number.isNaN(parseTaipeiDateTime(value));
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
