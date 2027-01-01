import type { PlayerOpponentRow, PlayerOpponentsData } from '#lib/data/types.js';
import type { Group } from '#lib/site.js';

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
