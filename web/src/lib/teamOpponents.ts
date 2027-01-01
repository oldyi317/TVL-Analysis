import type { TeamOpponentsData, TeamOpponentRow } from '#lib/data/types.js';
import type { Group } from '#lib/site.js';

export type TeamOpponents = {
	firstSeason: string | null;
	lastSeason: string | null;
	season: TeamOpponentRow[];
	allTime: TeamOpponentRow[];
};

export function allTimeRange(first: string | null, last: string | null): string {
	if (first === null || last === null) return '歷年累計是所有有資料賽季的合計';
	if (first === last) return `歷年累計目前只有 ${first} 一季`;
	return `歷年累計是 ${first} 到 ${last} 的合計`;
}

export function teamOpponents(data: TeamOpponentsData, cupId: number, group: Group, teamId: number): TeamOpponents {
	const { first_season, last_season, teams } = data;
	const team = teams.find((t) => t.group === group && t.team_id === teamId);
	return {
		firstSeason: first_season,
		lastSeason: last_season,
		season: team?.seasons.find((s) => s.cup_id === cupId)?.rows ?? [],
		allTime: team?.all_time ?? []
	};
}
