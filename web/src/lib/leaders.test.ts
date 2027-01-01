import { describe, expect, it, vi } from 'vitest';
import { chartOption } from '#lib/chart/spec.js';
import type { VolumeRate } from '#lib/data/types.js';
import { teamPalette } from '#lib/color.js';
import { seasons, seasonTeam, teams, teamsIn } from '#lib/site.js';
import {
	emptyText,
	filterBoard,
	filterVolumeRate,
	formatThroughDate,
	parsePositionParam,
	POSITION_FILTERS,
	toVolumeRateView,
	visibleRows,
	VOLUME_RATE_TECHNIQUES,
	volumeRateNote,
	volumeRateOption,
	type LeaderBoardView,
	type LeaderRowView
} from './leaders.js';

vi.mock('#lib/chart/spec.js', async (importOriginal) => {
	const original = await importOriginal<typeof import('#lib/chart/spec.js')>();
	return { ...original, chartOption: vi.fn(original.chartOption) };
});

const lastSpec = () => vi.mocked(chartOption).mock.lastCall![0];

const rows = (ranks: number[]) => ranks.map((rank, i) => ({ rank, player_id: i + 1 }));

describe('排行榜前 10 名截斷', () => {
	it('超過 10 人只留前 10 名', () => {
		const shown = visibleRows(rows([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]));
		expect(shown.map((r) => r.rank)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
	});

	it('第 10 名並列時全部顯示', () => {
		const shown = visibleRows(rows([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 13]));
		expect(shown.map((r) => r.rank)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10]);
	});

	it('不足 10 人全數顯示', () => {
		expect(visibleRows(rows([1, 1, 3]))).toHaveLength(3);
	});
});

describe('統計至日期', () => {
	it('ISO 日期轉成「X 月 X 日」', () => {
		expect(formatThroughDate('2026-11-02')).toBe('11 月 2 日');
	});
});

describe('量率散點', () => {
	const men = teams.find((t) => t.group === 'men')!;
	const point = (player_id: number, count: number, rate: number, position: string | null = 'OH') => ({
		player_id,
		name: `球員${player_id}`,
		team_id: men.team_id,
		team_short: men.short_name,
		position,
		count,
		rate
	});
	const attack: VolumeRate = {
		key: 'attack_success_rate',
		median_count: 30,
		median_rate: 50,
		points: [point(1, 40, 60), point(2, 20, 40)]
	};
	const view = toVolumeRateView(attack, 'men', seasons[0].cup_id);

	it('四種技術依序為攻擊、接發球、防守、舉球，軸名用正式統計名稱', () => {
		expect(VOLUME_RATE_TECHNIQUES.map((t) => t.label)).toEqual(['攻擊', '接發球', '防守', '舉球']);
		expect([view.technique, view.countLabel, view.rateLabel]).toEqual(['攻擊', '攻擊次數', '攻擊成功率']);
		expect(view.points[0].team).toBe(seasonTeam(men, seasons[0].cup_id).short_name);
	});

	it('隊伍對不到 teams.json 時丟錯', () => {
		const broken = { ...attack, points: [{ ...point(1, 40, 60), team_id: -1 }] };
		expect(() => toVolumeRateView(broken, 'men', seasons[0].cup_id)).toThrow('-1');
	});

	it('散點以次數為橫軸、率為縱軸，兩軸中位數畫虛線', () => {
		const option = volumeRateOption(view)!.option as any;
		expect(option.xAxis.name).toBe('攻擊次數');
		expect(option.yAxis.name).toBe('攻擊成功率（%）');
		const [series] = option.series;
		expect(series.type).toBe('scatter');
		expect(series.data.map((d: { value: number[] }) => d.value)).toEqual([
			[40, 60],
			[20, 40]
		]);
		const medians = option.series.at(-1);
		expect(medians.markLine.data).toEqual([{ xAxis: 30 }, { yAxis: 50 }]);
		expect(medians.markLine.lineStyle.type).toBe('dashed');
	});

	it('一隊一個 series：順序照 teams.json、顏色用隊色的圖表色、圖例只列有人達門檻的隊、中位數虛線不隨任一隊隱藏', () => {
		const [a, b] = teamsIn(seasons[0].cup_id, 'men');
		const mixed: VolumeRate = {
			...attack,
			points: [
				{ ...point(1, 40, 60), team_id: b.team_id, team_short: b.short_name },
				{ ...point(2, 20, 40), team_id: a.team_id, team_short: a.short_name },
				{ ...point(3, 25, 45), team_id: b.team_id, team_short: b.short_name }
			]
		};
		const mixedView = toVolumeRateView(mixed, 'men', seasons[0].cup_id);
		expect(mixedView.points.map((p) => p.color)).toEqual([b, a, b].map((t) => teamPalette(t.color).chart));
		const option = volumeRateOption(mixedView)!.option as any;
		expect(option.legend.show).not.toBe(false);
		expect(option.legend.data).toEqual([a.short_name, b.short_name]);
		const [sa, sb, medians] = option.series;
		expect([sa.name, sb.name]).toEqual([a.short_name, b.short_name]);
		expect([sa.itemStyle.color, sb.itemStyle.color]).toEqual([a, b].map((t) => teamPalette(t.color).chart));
		expect(sb.data.map((d: { value: number[] }) => d.value)).toEqual([
			[40, 60],
			[25, 45]
		]);
		expect([sa.markLine, sb.markLine]).toEqual([undefined, undefined]);
		expect(medians.markLine.data).toEqual([{ xAxis: 30 }, { yAxis: 50 }]);
		expect(option.legend.data).not.toContain(medians.name);
	});

	it('圖例依球隊順序列出隊名，橫軸刻度標籤放不下就隱藏', () => {
		const names = ['屏東台電', '雲林美津濃', '臺北國北獅', '桃園臺產', '獅子王'];
		const teams = names.map((name, i) => ({ team_id: i + 1, name, color: '#123456' }));
		const points = teams.map((t) => ({ ...view.points[0], team_id: t.team_id, team: t.name }));
		const option = volumeRateOption({ ...view, teams, points })!.option as any;
		expect(lastSpec().legend).toEqual(names);
		expect(option.xAxis.axisLabel.hideOverlap).toBe(true);
	});

	it('點的提示顯示球員、隊名、次數與率', () => {
		const option = volumeRateOption(view)!.option as any;
		const tip = option.tooltip.formatter({ data: option.series[0].data[0] });
		expect(tip).toBe(`球員1（${view.points[0].team}）<br/>攻擊次數：40<br/>攻擊成功率：60%`);
	});

	it('提示行保留球員與隊名的原文', () => {
		const name = '<img src=x onerror=alert(1)>';
		const option = volumeRateOption({ ...view, points: [{ ...view.points[0], name, team: '<b>隊</b>' }] })!
			.option as any;
		const tip = lastSpec().tooltip;
		if (tip.trigger !== 'item') throw new Error('散點提示應使用 item');
		const data = option.series[0].data[0];
		expect(tip.lines({ name, value: data.value, data })).toEqual([
			`${name}（<b>隊</b>）`,
			'攻擊次數：40',
			'攻擊成功率：60%'
		]);
	});

	it('沒有球員達門檻時不產生圖', () => {
		expect(volumeRateOption({ ...view, points: [], median_count: null, median_rate: null })).toBeNull();
	});

	it('說明寫出門檻與兩軸中位數', () => {
		expect(volumeRateNote(view, '門檻：攻擊次數達所屬球隊已打局數 × 2（目前 20 次）', null)).toBe(
			'只列達比率榜門檻的球員，攻擊次數達所屬球隊已打局數 × 2（目前 20 次）；虛線是兩軸中位數（攻擊次數 30、攻擊成功率 50%），右上是量大又準、左下是量少又不準。'
		);
	});

	it('篩位置時說明寫明虛線是全部位置的中位數，其餘文字不變', () => {
		const all = volumeRateNote(view, '門檻：測試門檻', null);
		expect(volumeRateNote(view, '門檻：測試門檻', 'MB')).toBe(
			all.replace('虛線是兩軸中位數', '虛線是全部位置的兩軸中位數')
		);
		expect(all).not.toContain('全部位置');
	});

	it('舉球榜門檻帶只計舉球（S）時句子仍通順', () => {
		expect(volumeRateNote(view, '門檻：舉球次數達所屬球隊已打局數 × 5（目前 50 次），只計舉球（S）', null)).toContain(
			'只列達比率榜門檻的球員，舉球次數達所屬球隊已打局數 × 5（目前 50 次），只計舉球（S）；虛線是'
		);
	});
});

describe('位置篩選', () => {
	const men = teams.find((t) => t.group === 'men')!;
	const team = seasonTeam(men, seasons[0].cup_id);
	const makeRow = (
		rank: number,
		player_id: number,
		position: string | null,
		value: number,
		title: string | null = null,
		makeup = false
	): LeaderRowView => ({
		rank,
		player_id,
		name: `球員${player_id}`,
		team_id: team.team_id,
		team_short: team.short_name,
		position,
		value,
		numerator: null,
		denominator: null,
		title,
		makeup,
		team
	});

	it('位置選項順序與中文標籤正確', () => {
		expect(POSITION_FILTERS).toEqual([
			{ code: null, label: '全部' },
			{ code: 'OH', label: '主攻' },
			{ code: 'MB', label: '攔中' },
			{ code: 'OP', label: '副攻' },
			{ code: 'S', label: '舉球' },
			{ code: 'L', label: '自由' }
		]);
	});

	it('parsePositionParam 只認五個代碼，其餘或大小寫不符回 null', () => {
		expect(parsePositionParam('OH')).toBe('OH');
		expect(parsePositionParam('MB')).toBe('MB');
		expect(parsePositionParam('OP')).toBe('OP');
		expect(parsePositionParam('S')).toBe('S');
		expect(parsePositionParam('L')).toBe('L');
		expect(parsePositionParam('xyz')).toBeNull();
		expect(parsePositionParam('')).toBeNull();
		expect(parsePositionParam(null)).toBeNull();
		expect(parsePositionParam('mb')).toBeNull();
		expect(parsePositionParam('MB ')).toBeNull();
	});

	it('filterBoard 在 position 為 null 時原樣回傳', () => {
		const board: LeaderBoardView = {
			key: 'total_points',
			label: '總得分',
			kind: 'count',
			threshold: null,
			position: null,
			rows: [makeRow(1, 1, 'OH', 100, '得分王'), makeRow(2, 2, null, 80)]
		};
		expect(filterBoard(board, null)).toBe(board);
	});

	it('filterBoard 篩選後名次從 1 連續並保留並列與跳號，列為原榜子集合且保留稱號與門檻', () => {
		const board: LeaderBoardView = {
			key: 'total_points',
			label: '總得分',
			kind: 'count',
			threshold: '門檻：測試門檻',
			position: null,
			rows: [
				makeRow(1, 1, 'OH', 100, '得分王'),
				makeRow(2, 2, 'MB', 90),
				makeRow(2, 3, 'MB', 90),
				makeRow(4, 4, 'OH', 80),
				makeRow(5, 5, 'MB', 70, null, true),
				makeRow(6, 6, null, 60)
			]
		};
		const mb = filterBoard(board, 'MB');
		expect(mb.threshold).toBe('門檻：測試門檻');
		expect(
			mb.rows.map((r) => ({ player_id: r.player_id, rank: r.rank, value: r.value, title: r.title, makeup: r.makeup }))
		).toEqual([
			{ player_id: 2, rank: 1, value: 90, title: null, makeup: false },
			{ player_id: 3, rank: 1, value: 90, title: null, makeup: false },
			{ player_id: 5, rank: 3, value: 70, title: null, makeup: true }
		]);

		const oh = filterBoard(board, 'OH');
		expect(oh.rows.map((r) => ({ player_id: r.player_id, rank: r.rank, value: r.value, title: r.title }))).toEqual([
			{ player_id: 1, rank: 1, value: 100, title: '得分王' },
			{ player_id: 4, rank: 2, value: 80, title: null }
		]);

		const blockBoard: LeaderBoardView = {
			key: 'block_points',
			label: '攔網得分',
			kind: 'count',
			threshold: null,
			position: null,
			rows: [makeRow(1, 10, 'MB', 30, '攔網王'), makeRow(2, 11, 'OH', 25)]
		};
		expect(
			filterBoard(blockBoard, 'MB').rows.map((r) => ({ player_id: r.player_id, rank: r.rank, title: r.title }))
		).toEqual([{ player_id: 10, rank: 1, title: '攔網王' }]);
	});

	it('沒有位置的球員選任何位置都不出現，選全部時在', () => {
		const board: LeaderBoardView = {
			key: 'total_points',
			label: '總得分',
			kind: 'count',
			threshold: null,
			position: null,
			rows: [makeRow(1, 1, 'OH', 100), makeRow(2, 99, null, 80)]
		};
		expect(filterBoard(board, null).rows.map((r) => r.player_id)).toEqual([1, 99]);
		for (const code of ['OH', 'MB', 'OP', 'S', 'L'] as const) {
			expect(filterBoard(board, code).rows.some((r) => r.player_id === 99)).toBe(false);
		}
	});

	it('filterVolumeRate 篩選點與 teams，中位數不重算', () => {
		const [a, b] = teamsIn(seasons[0].cup_id, 'men');
		const raw: VolumeRate = {
			key: 'attack_success_rate',
			median_count: 30,
			median_rate: 50,
			points: [
				{
					player_id: 1,
					name: '球員1',
					team_id: a.team_id,
					team_short: a.short_name,
					position: 'OH',
					count: 40,
					rate: 60
				},
				{
					player_id: 2,
					name: '球員2',
					team_id: b.team_id,
					team_short: b.short_name,
					position: 'MB',
					count: 35,
					rate: 55
				},
				{
					player_id: 3,
					name: '球員3',
					team_id: a.team_id,
					team_short: a.short_name,
					position: null,
					count: 25,
					rate: 45
				}
			]
		};
		const full = toVolumeRateView(raw, 'men', seasons[0].cup_id);
		expect(filterVolumeRate(full, null)).toBe(full);
		const filtered = filterVolumeRate(full, 'MB');
		expect(filtered.points.map((p) => p.player_id)).toEqual([2]);
		expect(filtered.teams.map((t) => t.team_id)).toEqual([b.team_id]);
		expect(filtered.median_count).toBe(30);
		expect(filtered.median_rate).toBe(50);
	});

	it('emptyText 依榜的種類、限定位置與所選位置回傳對應文案', () => {
		const count = { kind: 'count', position: null } as const;
		const rate = { kind: 'rate', position: null } as const;
		const setterCount = { kind: 'count', position: 'S' } as const;
		const setterRate = { kind: 'rate', position: 'S' } as const;
		expect(emptyText(count, null)).toBe('目前所有球員這項都是 0');
		expect(emptyText(count, 'L')).toBe('這個位置的球員這項都是 0');
		expect(emptyText(rate, null)).toBe('尚無球員達門檻');
		expect(emptyText(rate, 'MB')).toBe('這個位置沒有球員達到門檻');
		expect(emptyText(setterCount, null)).toBe('目前所有球員這項都是 0');
		expect(emptyText(setterCount, 'S')).toBe('這個位置的球員這項都是 0');
		expect(emptyText(setterCount, 'MB')).toBe('這張榜只計舉球（S）');
		expect(emptyText(setterRate, null)).toBe('尚無球員達門檻');
		expect(emptyText(setterRate, 'S')).toBe('這個位置沒有球員達到門檻');
		expect(emptyText(setterRate, 'MB')).toBe('這張榜只計舉球（S）');
	});
});
