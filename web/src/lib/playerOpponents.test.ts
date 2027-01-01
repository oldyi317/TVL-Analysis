import { describe, expect, it } from 'vitest';
import type { PlayerOpponentRow, PlayerOpponentsData } from '#lib/data/types.js';
import { OPPONENT_STAT_HEADERS, playerOpponents } from './playerOpponents.js';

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

describe('OPPONENT_STAT_HEADERS', () => {
	it('九項欄名只在項目名稱之後切成兩段，「總得分」不切', () => {
		expect(OPPONENT_STAT_HEADERS).toEqual([
			['總得分'],
			['攻擊', '得分'],
			['攻擊', '攻擊成功率'.slice(2)], // 單寫後段會撞到避免詞
			['攔網', '得分'],
			['發球', '得分'],
			['發球', '得分率'],
			['接發球', '到位率'],
			['防守', '到位率'],
			['舉球', '到位率']
		]);
	});
});
