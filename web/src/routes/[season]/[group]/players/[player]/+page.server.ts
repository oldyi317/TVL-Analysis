import { error } from '@sveltejs/kit';
import { findAdvanced, findDistribution, inPrPool, playerGameLog } from '#lib/advanced.js';
import { parseId, requireSeasonGroup } from '#lib/route.js';
import { playerOpponents } from '#lib/playerOpponents.js';
import { boxScores, playerAdvanced, playerOpponentSplits } from '#lib/server/data.js';
import { findPlayerSeason, matchesFor, playerEntries } from '#lib/site.js';
import type { EntryGenerator, PageServerLoad } from './$types';

export const entries: EntryGenerator = playerEntries;

export const load: PageServerLoad = ({ params }) => {
	const { season, group } = requireSeasonGroup(params);
	const playerId = parseId(params.player);
	const found = playerId === undefined ? undefined : findPlayerSeason(season.cup_id, group, playerId);
	if (!found) error(404, '這一季沒有這位球員的登錄');
	const advanced = findAdvanced(playerAdvanced, season.cup_id, group, found.player.player_id);
	const distribution = inPrPool(advanced)
		? findDistribution(playerAdvanced, season.cup_id, group, advanced.position)
		: undefined;
	return {
		season,
		group,
		player: found.player,
		stats: found.season,
		team: found.team,
		advanced: advanced ?? null,
		distribution: distribution ?? null,
		opponents: playerOpponents(playerOpponentSplits, season.cup_id, group, found.player.player_id),
		gameLog: playerGameLog(boxScores, matchesFor(season.cup_id, group), season.cup_id, group, found.player.player_id)
	};
};
