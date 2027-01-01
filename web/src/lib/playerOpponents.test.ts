import { describe, expect, it } from 'vitest';
import type { PlayerOpponentRow, PlayerOpponentsData } from '#lib/data/types.js';
import { playerOpponents } from './playerOpponents.js';

const rows = (games: number) => [{ games }] as PlayerOpponentRow[];
const data: PlayerOpponentsData = {
	first_season: '2020-21',
	last_season: '2026-27',
	players: [
		{ player_id: 1, group: 'women', seasons: [{ cup_id: 22, rows: rows(9) }], all_time: rows(9) },
		{
			player_id: 1,
			group: 'men',
			seasons: [
				{ cup_id: 21, rows: rows(1) },
				{ cup_id: 22, rows: rows(2) }
			],
			all_time: rows(3)
		}
	]
};

describe('playerOpponents', () => {
	it('依 player_id 與組別找球員，取這一季與歷年累計', () => {
		expect(playerOpponents(data, 22, 'men', 1)).toEqual({
			season: rows(2),
			allTime: rows(3),
			firstSeason: '2020-21',
			lastSeason: '2026-27'
		});
	});

	it('這一季沒有項目或沒有這名球員時是 null', () => {
		expect(playerOpponents(data, 20, 'men', 1)).toBeNull();
		expect(playerOpponents(data, 22, 'men', 2)).toBeNull();
	});
});
