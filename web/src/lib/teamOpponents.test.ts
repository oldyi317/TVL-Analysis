import { describe, expect, it } from 'vitest';
import type { TeamOpponentsData, TeamOpponentRow } from '#lib/data/types.js';
import { teamOpponents } from './teamOpponents.js';

const row = (team_id: number): TeamOpponentRow => ({
	opponent: { team_id, name: `隊${team_id}`, short_name: `隊${team_id}`, cup_id: 22 },
	games: 1,
	wins: 1,
	losses: 0,
	sets_won: 3,
	sets_lost: 0,
	points_for: 75,
	points_against: 60
});

// 男女組的 team_id 會重複
const data: TeamOpponentsData = {
	first_season: '2020-21',
	last_season: '2026-27',
	teams: [
		{ team_id: 3, group: 'women', seasons: [{ cup_id: 22, rows: [row(4)] }], all_time: [row(4)] },
		{
			team_id: 3,
			group: 'men',
			seasons: [
				{ cup_id: 21, rows: [row(1)] },
				{ cup_id: 22, rows: [row(2), row(5)] }
			],
			all_time: [row(5), row(1)]
		}
	]
};

describe('teamOpponents', () => {
	it('只回這支球隊這一季與歷年累計的列、起訖賽季，列的順序照資料檔', () => {
		expect(teamOpponents(data, 22, 'men', 3)).toEqual({
			firstSeason: '2020-21',
			lastSeason: '2026-27',
			season: [row(2), row(5)],
			allTime: [row(5), row(1)]
		});
	});

	it('資料檔裡沒有這支球隊或這一季時是空的列', () => {
		expect(teamOpponents(data, 22, 'men', 99)).toMatchObject({ season: [], allTime: [] });
		expect(teamOpponents(data, 19, 'men', 3)).toMatchObject({ season: [], allTime: [row(5), row(1)] });
	});
});
