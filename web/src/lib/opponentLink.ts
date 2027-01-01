import { detailLink } from '#lib/links.js';
import { seasons, type Group } from '#lib/site.js';

/** 對手在某一季的球隊頁。 */
export function opponentHref(cupId: number, group: Group, teamId: number): string {
	const season = seasons.find((s) => s.cup_id === cupId)!.name;
	return detailLink({ season, group }, 'teams', teamId);
}
