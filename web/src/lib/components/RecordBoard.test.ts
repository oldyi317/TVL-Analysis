import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { MatchRecordRow, SeasonRecordRow } from '#lib/data/types.js';
import type { RecordRowView } from '#lib/records.js';
import { seasons, seasonTeam, teams } from '#lib/site.js';
import RecordBoard from './RecordBoard.svelte';

const season = seasons[0];
const teamRaw = teams.find((t) => t.group === 'men')!;
const team = seasonTeam(teamRaw, season.cup_id);

function bodyRows(html: string): string[] {
	const tbody = html.match(/<tbody[^>]*>([\s\S]*?)<\/tbody>/)?.[1] ?? '';
	return [...tbody.matchAll(/<tr[^>]*>[\s\S]*?<\/tr>/g)].map((m) => m[0]);
}

function seasonRow(player_id: number, rank: number, in_progress: boolean): RecordRowView<SeasonRecordRow> {
	return {
		rank,
		player_id,
		name: `球員${player_id}號`,
		value: 300 - player_id,
		cup_id: season.cup_id,
		season: season.name,
		games: 10,
		team_id: team.team_id,
		team_short: team.short_name,
		in_progress,
		team
	};
}

function matchRow(player_id: number, rank: number, in_progress: boolean): RecordRowView<MatchRecordRow> {
	return {
		rank,
		player_id,
		name: `球員${player_id}號`,
		value: 35 - player_id,
		cup_id: season.cup_id,
		season: season.name,
		match_date: '2026-01-10',
		team_id: team.team_id,
		team_short: team.short_name,
		opponent: '對手隊',
		game_id: 100 + player_id,
		in_progress,
		team
	};
}

describe('RecordBoard 進行中標記', () => {
	it('單季紀錄：in_progress 為真的列標示「進行中」，為假的列不標示', () => {
		const html = render(RecordBoard, {
			props: {
				board: { key: 'total_points', label: '總得分' },
				rows: [seasonRow(1, 1, true), seasonRow(2, 2, false)],
				kindLabel: '單季紀錄',
				group: 'men'
			}
		}).body.replace(/<!--[\s\S]*?-->/g, '');

		const rows = bodyRows(html);
		expect(rows).toHaveLength(2);
		expect(rows[0]).toContain('class="live');
		expect(rows[0]).toContain('進行中');
		expect(rows[0]).not.toContain('含進行中賽季');
		expect(rows[1]).not.toContain('進行中');
		expect(rows[1]).not.toContain('class="live');
	});

	it('單場紀錄：in_progress 為真的列標示「進行中」，為假的列不標示', () => {
		const html = render(RecordBoard, {
			props: {
				board: { key: 'total_points', label: '總得分' },
				rows: [matchRow(1, 1, true), matchRow(2, 2, false)],
				kindLabel: '單場紀錄',
				group: 'men'
			}
		}).body.replace(/<!--[\s\S]*?-->/g, '');

		const rows = bodyRows(html);
		expect(rows).toHaveLength(2);
		expect(rows[0]).toContain('class="live');
		expect(rows[0]).toContain('進行中');
		expect(rows[0]).not.toContain('含進行中賽季');
		expect(rows[1]).not.toContain('進行中');
		expect(rows[1]).not.toContain('class="live');
	});
});
