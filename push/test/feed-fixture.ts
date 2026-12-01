import { Validator, type Schema } from '@cfworker/json-schema';
import schema from '../../web/schema/push_matches.schema.json';
import type { FeedMatch } from '../src/types';

const validator = new Validator(schema as Schema, '2020-12');

export const LINKS = { men: '/2026-27/men/matches/', women: '/2026-27/women/matches/', both: '/matches/' };

export function match(overrides: Partial<FeedMatch> = {}): FeedMatch {
	return {
		group: 'men',
		game_id: 1,
		date: '2026-11-07',
		start_time: '13:00',
		home: '臺電',
		away: '雲林美津濃',
		home_sets_won: 3,
		away_sets_won: 1,
		home_win_prob: null,
		...overrides
	};
}

export function feedOf(matches: FeedMatch[]) {
	const feed = { version: 1, generated_at: '2026-11-16T18:29:06+08:00', cup_id: 22, links: LINKS, matches };
	const result = validator.validate(feed);
	if (!result.valid) throw new Error(JSON.stringify(result.errors));
	return feed;
}

export function matchesSchema(data: unknown): boolean {
	return validator.validate(data).valid;
}
