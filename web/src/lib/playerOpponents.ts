import { formatMetricValue } from '#lib/advanced.js';
import { goodOverTotal } from '#lib/boxScore.js';
import type { PlayerOpponentRow, PlayerOpponentsData } from '#lib/data/types.js';
import type { Group } from '#lib/site.js';
import { STAT_LABELS } from '#lib/statLabels.js';

// 對各隊數據的九項，表格欄序與卡片順序都照它
const OPPONENT_STATS = [
	{ key: 'total_points', average: 'points_per_game' },
	{ key: 'attack_points', average: 'attack_points_per_game' },
	{ key: 'attack_success_rate', good: 'attack_points', total: 'attack_total' },
	{ key: 'block_points', average: 'blocks_per_game' },
	{ key: 'serve_points', average: 'serve_points_per_game' },
	{ key: 'serve_point_rate', good: 'serve_points', total: 'serve_total' },
	{ key: 'receive_excellent_rate', good: 'receive_excellent', total: 'receive_total' },
	{ key: 'dig_excellent_rate', good: 'dig_excellent', total: 'dig_total' },
	{ key: 'set_excellent_rate', good: 'set_excellent', total: 'set_total' }
] as const;

// 表頭欄名切成 [前段, 後段]，只准在兩段之間折行（「接發球｜到位率」）；不切的只有一段
export const OPPONENT_STAT_HEADERS = OPPONENT_STATS.map(({ key }) => {
	const label: string = STAT_LABELS[key];
	return /^(.{2,}?)(..率|得分)$/.exec(label)?.slice(1) ?? [label];
});

export type OpponentStat = {
	key: (typeof OPPONENT_STATS)[number]['key'];
	label: string;
	value: string;
	note: string | null;
	low: boolean;
};

export function opponentStats(row: PlayerOpponentRow): OpponentStat[] {
	return OPPONENT_STATS.map((stat) => {
		const { key } = stat;
		const label = STAT_LABELS[key];
		if ('average' in stat) {
			const average = row.averages[stat.average];
			const note = average === null ? null : `場均 ${average}`;
			return { key, label, value: String(row[stat.key] ?? '—'), note, low: false };
		}
		const rate = row.rates[stat.key];
		// 比率有值時分母大於 0，得分與次數一定有
		const note = rate === null ? null : goodOverTotal(row[stat.good]!, row[stat.total]!);
		return { key, label, value: formatMetricValue(key, rate), note, low: row.low_sample.includes(stat.key) };
	});
}

export type PlayerOpponents = {
	firstSeason: string | null;
	lastSeason: string | null;
	season: PlayerOpponentRow[];
	allTime: PlayerOpponentRow[];
};

export function playerOpponents(
	data: PlayerOpponentsData,
	cupId: number,
	group: Group,
	playerId: number
): PlayerOpponents | null {
	const player = data.players.find((p) => p.group === group && p.player_id === playerId);
	const season = player?.seasons.find((s) => s.cup_id === cupId);
	if (!player || !season) return null;
	return {
		firstSeason: data.first_season,
		lastSeason: data.last_season,
		season: season.rows,
		allTime: player.all_time
	};
}
