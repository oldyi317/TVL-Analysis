import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { PlayerGame } from '#lib/advanced.js';
import type { BoxRow } from '#lib/boxScore.js';
import { currentSeason, EXTENDED_SET_NOTE, teamsIn, type StandingsRow } from '#lib/site.js';
import BoxScoreTable from './BoxScoreTable.svelte';
import PlayerGameLog from './PlayerGameLog.svelte';
import StandingsTable from './StandingsTable.svelte';
import ExpandTableFixture from './__fixtures__/ExpandTableFixture.svelte';
import TwoBoxScoreTables from './__fixtures__/TwoBoxScoreTables.svelte';

type ParsedHeader = { wide: boolean; classes: string[] };
type ParsedCell = { tag: 'td' | 'th'; wide: boolean; classes: string[]; colspan: number | null };
type ParsedButton = { ariaControls: string | null; ariaExpanded: string | null };
type ParsedMainRow = { cells: ParsedCell[]; buttons: ParsedButton[] };
type ParsedDetailRow = { id: string | null; open: boolean; cells: ParsedCell[] };
type ParsedTable = { headers: ParsedHeader[]; mainRows: ParsedMainRow[]; detailRows: ParsedDetailRow[] };

function getAttr(attrs: string, name: string): string | null {
	const match = attrs.match(new RegExp(`(?:^|\\s)${name}="([^"]*)"`));
	return match ? match[1] : null;
}

function parseClasses(attrs: string): string[] {
	return (getAttr(attrs, 'class') ?? '').split(/\s+/).filter(Boolean);
}

function parseCells(rowHtml: string): ParsedCell[] {
	const cells: ParsedCell[] = [];
	for (const match of rowHtml.matchAll(/<(td|th)\b([^>]*)>[\s\S]*?<\/\1>/g)) {
		const tag = match[1] as 'td' | 'th';
		const attrs = match[2];
		const classes = parseClasses(attrs);
		const rawColspan = getAttr(attrs, 'colspan');
		cells.push({
			tag,
			wide: classes.includes('wide'),
			classes,
			colspan: rawColspan !== null ? Number(rawColspan) : null
		});
	}
	return cells;
}

function parseTables(html: string): ParsedTable[] {
	const clean = html.replace(/<!--[\s\S]*?-->/g, '');
	const tables: ParsedTable[] = [];

	for (const tableMatch of clean.matchAll(/<table\b[^>]*>([\s\S]*?)<\/table>/g)) {
		const body = tableMatch[1];
		const thead = body.match(/<thead\b[^>]*>([\s\S]*?)<\/thead>/)?.[1] ?? '';
		const tbody = body.match(/<tbody\b[^>]*>([\s\S]*?)<\/tbody>/)?.[1] ?? '';

		const headers: ParsedHeader[] = Array.from(thead.matchAll(/<th\b([^>]*)>/g), (m) => {
			const classes = parseClasses(m[1]);
			return { wide: classes.includes('wide'), classes };
		});

		const mainRows: ParsedMainRow[] = [];
		const detailRows: ParsedDetailRow[] = [];

		for (const rowMatch of tbody.matchAll(/<tr\b([^>]*)>([\s\S]*?)<\/tr>/g)) {
			const trAttrs = rowMatch[1];
			const trBody = rowMatch[2];
			const trClasses = parseClasses(trAttrs);

			if (trClasses.includes('main')) {
				const buttons: ParsedButton[] = Array.from(trBody.matchAll(/<button\b([^>]*)>/g), (m) => ({
					ariaControls: getAttr(m[1], 'aria-controls'),
					ariaExpanded: getAttr(m[1], 'aria-expanded')
				}));
				mainRows.push({ cells: parseCells(trBody), buttons });
			} else if (trClasses.includes('detail')) {
				detailRows.push({
					id: getAttr(trAttrs, 'id'),
					open: trClasses.includes('open'),
					cells: parseCells(trBody)
				});
			}
		}

		tables.push({ headers, mainRows, detailRows });
	}

	return tables;
}

function parseTable(html: string): ParsedTable {
	const tables = parseTables(html);
	expect(tables).toHaveLength(1);
	return tables[0];
}

const boxRows: BoxRow[] = [
	{
		player_id: 1,
		name: '王小明',
		number: 7,
		position: 'OH',
		total_points: 14,
		attack_points: 11,
		attack_total: 24,
		block_points: 2,
		serve_points: 1,
		serve_total: 10,
		receive_excellent: 6,
		receive_total: 12,
		dig_excellent: 5,
		dig_total: 9,
		set_excellent: 0,
		set_total: 0
	},
	{
		player_id: 2,
		name: '陳大華',
		number: 12,
		position: 'MB',
		total_points: 9,
		attack_points: 6,
		attack_total: 14,
		block_points: 3,
		serve_points: 0,
		serve_total: 7,
		receive_excellent: 1,
		receive_total: 2,
		dig_excellent: 2,
		dig_total: 4,
		set_excellent: 0,
		set_total: 1
	}
];

const gameLogRows: PlayerGame[] = [
	{
		gameId: 301,
		date: '2026-10-24',
		stage: '例行賽',
		side: 'home',
		opponent: '臺北鳳凰',
		won: true,
		score: [3, 1],
		golden: false,
		playedGoldenSet: false,
		metrics: {
			attack_success_rate: [10, 20, 50],
			serve_point_rate: [1, 8, 12.5],
			blocks_per_set: [2, 4, 0.5],
			receive_excellent_rate: [6, 12, 50],
			dig_excellent_rate: [4, 9, 44.44],
			set_excellent_rate: [0, 0, null]
		},
		stats: {
			sets_played: null,
			total_points: 13,
			attack_points: 10,
			block_points: 2,
			serve_points: 1,
			attack_total: 20,
			serve_total: 8,
			receive_excellent: 6,
			receive_total: 12,
			dig_excellent: 4,
			dig_total: 9,
			set_excellent: 0,
			set_total: 0
		}
	},
	{
		gameId: 302,
		date: '2026-10-25',
		stage: '例行賽',
		side: 'away',
		opponent: '三福產業',
		won: false,
		score: [1, 3],
		golden: false,
		playedGoldenSet: false,
		metrics: {
			attack_success_rate: [7, 18, 38.89],
			serve_point_rate: [0, 7, 0],
			blocks_per_set: [1, 4, 0.25],
			receive_excellent_rate: [4, 10, 40],
			dig_excellent_rate: [3, 6, 50],
			set_excellent_rate: [1, 2, 50]
		},
		stats: {
			sets_played: null,
			total_points: 8,
			attack_points: 7,
			block_points: 1,
			serve_points: 0,
			attack_total: 18,
			serve_total: 7,
			receive_excellent: 4,
			receive_total: 10,
			dig_excellent: 3,
			dig_total: 6,
			set_excellent: 1,
			set_total: 2
		}
	}
];

const menTeams = teamsIn(currentSeason.cup_id, 'men').slice(0, 2);

const standingsRows: StandingsRow[] = [
	{
		rank: 1,
		team: menTeams[0],
		wins: 5,
		losses: 1,
		win_pct: 0.833,
		points: 15,
		sets_won: 16,
		sets_lost: 6,
		extended_sets_won: 7,
		extended_sets_lost: 1,
		points_for: 510,
		points_against: 440,
		set_ratio: 2.667,
		point_ratio: 1.159,
		set_record: { '3-0': 3, '3-1': 1, '3-2': 1, '2-3': 1, '1-3': 0, '0-3': 0 },
		last5: ['W', 'W', 'L', 'W', 'W']
	},
	{
		rank: 2,
		team: menTeams[1],
		wins: 4,
		losses: 2,
		win_pct: 0.667,
		points: 12,
		sets_won: 14,
		sets_lost: 9,
		extended_sets_won: 2,
		extended_sets_lost: 4,
		points_for: 495,
		points_against: 470,
		set_ratio: 1.556,
		point_ratio: 1.053,
		set_record: { '3-0': 2, '3-1': 1, '3-2': 1, '2-3': 0, '1-3': 1, '0-3': 1 },
		last5: ['W', 'L', 'W', 'W', 'L']
	}
];

function describeExpandTable(tableName: string, renderHtml: () => string, expectedRows: number) {
	describe(tableName, () => {
		it(`${tableName}：每個主列的儲存格數等於表頭欄數`, () => {
			const table = parseTable(renderHtml());
			expect(table.headers.length).toBeGreaterThan(0);
			expect(table.mainRows).toHaveLength(expectedRows);
			for (const row of table.mainRows) {
				expect(row.cells).toHaveLength(table.headers.length);
			}
		});

		it(`${tableName}：每個主列儲存格的 wide 標記與表頭同位置一致`, () => {
			const table = parseTable(renderHtml());
			const headerWide = table.headers.map((h) => h.wide);
			expect(headerWide.some(Boolean)).toBe(true);
			for (const row of table.mainRows) {
				expect(row.cells.map((c) => c.wide)).toEqual(headerWide);
			}
		});

		it(`${tableName}：每個展開列只有一格，且 colspan 等於表頭不含 wide 的欄數`, () => {
			const table = parseTable(renderHtml());
			const expectedColspan = table.headers.filter((h) => !h.wide).length;
			expect(table.detailRows).toHaveLength(expectedRows);
			for (const detail of table.detailRows) {
				expect(detail.cells).toHaveLength(1);
				expect(detail.cells[0].colspan).toBe(expectedColspan);
			}
		});

		it(`${tableName}：每顆展開鈕的 aria-controls 與展開列 id 一一對應且不重複`, () => {
			const table = parseTable(renderHtml());
			const buttons = table.mainRows.flatMap((r) => r.buttons);
			const controlIds = buttons.map((b) => b.ariaControls);
			const detailIds = table.detailRows.map((d) => d.id);

			expect(buttons).toHaveLength(expectedRows);
			expect(detailIds).toHaveLength(expectedRows);
			for (const id of detailIds) {
				expect(id).toBeTruthy();
			}
			expect(new Set(detailIds).size).toBe(expectedRows);
			expect(new Set(controlIds).size).toBe(expectedRows);
			expect(controlIds).toEqual(detailIds);
		});

		it(`${tableName}：初始所有展開鈕 aria-expanded 為 false，且沒有展開列帶 open class`, () => {
			const table = parseTable(renderHtml());
			const buttons = table.mainRows.flatMap((r) => r.buttons);
			expect(buttons).toHaveLength(expectedRows);
			for (const button of buttons) {
				expect(button.ariaExpanded).toBe('false');
			}
			for (const detail of table.detailRows) {
				expect(detail.open).toBe(false);
			}
		});
	});
}

describeExpandTable(
	'BoxScoreTable 單場數據表',
	() => render(BoxScoreTable, { props: { rows: boxRows, label: '主隊 單場數據' } }).body,
	boxRows.length
);

describeExpandTable(
	'PlayerGameLog 逐場紀錄表',
	() => render(PlayerGameLog, { props: { gameLog: gameLogRows, season: currentSeason.name, group: 'men' } }).body,
	gameLogRows.length
);

describeExpandTable(
	'StandingsTable 戰績表',
	() => render(StandingsTable, { props: { rows: standingsRows } }).body,
	standingsRows.length
);

describe('StandingsTable 延長局', () => {
	const renderStandings = (extendedSets?: boolean) =>
		render(StandingsTable, { props: { rows: standingsRows, extendedSets } }).body.replace(/<!--[\s\S]*?-->/g, '');

	it('extendedSets 為 true 時有延長局欄、展開明細與小註', () => {
		const html = renderStandings(true);
		const table = parseTable(html);

		expect(html).toMatch(/局數比<\/th>\s*<th[^>]*class="[^"]*wide[^"]*"[^>]*>延長局<\/th>/);
		for (const row of table.mainRows) expect(row.cells).toHaveLength(table.headers.length);
		expect(html).toMatch(/<td[^>]*wide[^>]*>7-1<\/td>/);
		expect(html).toMatch(/<dt[^>]*>延長局<\/dt>\s*<dd[^>]*><b[^>]*>2-4<\/b>/);
		expect(html).toContain(EXTENDED_SET_NOTE);
	});

	it('不傳 extendedSets 時沒有延長局欄、值與小註', () => {
		const html = renderStandings();
		expect(parseTable(html).mainRows).toHaveLength(standingsRows.length);
		expect(html).toContain('局數比</th>');
		expect(html).toContain('2.667');

		expect(html).not.toContain('延長局');
		expect(html).not.toContain('7-1');
		expect(html).not.toContain('2-4');
	});
});

describe('同一次 render 出現兩張 BoxScoreTable', () => {
	it('BoxScoreTable：兩張表使用相同球員列時展開列 id 不撞，且各自按鈕對回自己的展開列', () => {
		const html = render(TwoBoxScoreTables, { props: { home: boxRows, away: boxRows } }).body;
		const tables = parseTables(html);
		expect(tables).toHaveLength(2);

		const ids0 = tables[0].detailRows.map((d) => d.id);
		const ids1 = tables[1].detailRows.map((d) => d.id);
		expect(ids0).toHaveLength(boxRows.length);
		expect(ids1).toHaveLength(boxRows.length);
		expect(new Set([...ids0, ...ids1]).size).toBe(boxRows.length * 2);

		expect(tables[0].mainRows.flatMap((r) => r.buttons.map((b) => b.ariaControls))).toEqual(ids0);
		expect(tables[1].mainRows.flatMap((r) => r.buttons.map((b) => b.ariaControls))).toEqual(ids1);
	});
});

describeExpandTable('ExpandTable 共用骨架', () => render(ExpandTableFixture).body, 2);

describe('ExpandTable 共用骨架額外契約', () => {
	it('ExpandTable：收合時展開列仍渲染 detail snippet 內容', () => {
		const html = render(ExpandTableFixture).body.replace(/<!--[\s\S]*?-->/g, '');
		const detailMatches = Array.from(
			html.matchAll(/<tr\b[^>]*class="[^"]*\bdetail\b[^"]*"[^>]*>[\s\S]*?<\/tr>/g),
			(m) => m[0]
		);
		expect(detailMatches).toHaveLength(2);
		expect(detailMatches[0]).toContain('甲-次要一');
		expect(detailMatches[0]).toContain('甲-次要二');
		expect(detailMatches[1]).toContain('乙-次要一');
		expect(detailMatches[1]).toContain('乙-次要二');
	});

	it('ExpandTable：未設定 class 且非 wide 的表頭欄不輸出空 class 屬性', () => {
		const html = render(ExpandTableFixture).body.replace(/<!--[\s\S]*?-->/g, '');
		const thead = html.match(/<thead\b[^>]*>[\s\S]*?<\/thead>/)?.[0] ?? '';
		expect(thead).toContain('<th scope="col">項目</th>');
		expect(thead).not.toContain('class=""');
	});

	it('ExpandTable：同一次 render 出現兩張表時展開列 id 不撞，且各自按鈕對回自己的展開列', () => {
		const html = render(ExpandTableFixture, { props: { twice: true } }).body;
		const tables = parseTables(html);
		expect(tables).toHaveLength(2);

		const ids0 = tables[0].detailRows.map((d) => d.id);
		const ids1 = tables[1].detailRows.map((d) => d.id);
		expect(ids0).toHaveLength(2);
		expect(ids1).toHaveLength(2);
		expect(new Set([...ids0, ...ids1]).size).toBe(4);

		expect(tables[0].mainRows.flatMap((r) => r.buttons.map((b) => b.ariaControls))).toEqual(ids0);
		expect(tables[1].mainRows.flatMap((r) => r.buttons.map((b) => b.ariaControls))).toEqual(ids1);
	});
});
