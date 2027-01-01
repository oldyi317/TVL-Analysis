import { describe, expect, it, vi } from 'vitest';
import { chartOption } from '#lib/chart/spec.js';
import { teamPalette } from '#lib/color.js';
import type {
	TeamAdvanced,
	TeamAdvancedData,
	TeamGameMetrics,
	TeamMetric,
	TeamMetrics,
	TeamScoring,
	TeamTrendGame
} from '#lib/data/types.js';
import {
	metricsConclusion,
	metricsDotOption,
	metricsTable,
	postgameComparison,
	postgameMetricRows,
	postgameSourceRows,
	pregameBarOption,
	pregameComparison,
	pregameConclusion,
	pregameTable,
	SCORE_SOURCES,
	SCORING_ROWS,
	scoringConclusion,
	scoringDotOption,
	scoringKeys,
	scoringLabel,
	scoringTable,
	sourcesBarOption,
	sourcesConclusion,
	sourcesHeight,
	sourcesTable,
	teamComparison,
	trendConclusion,
	trendTable,
	teamTrendOption
} from './teamAdvanced.js';

vi.mock('#lib/chart/spec.js', async (importOriginal) => {
	const original = await importOriginal<typeof import('#lib/chart/spec.js')>();
	return { ...original, chartOption: vi.fn(original.chartOption) };
});

const lastSpec = () => vi.mocked(chartOption).mock.lastCall![0];

function axisLines(index: number) {
	const tip = lastSpec().tooltip;
	if (tip.trigger !== 'axis') throw new Error('此圖應使用 axis');
	return tip.lines(index);
}

const metric = (value: number | null, rank: number | null): TeamMetric => ({
	numerator: 0,
	denominator: value === null ? 0 : 10,
	value,
	rank
});

const emptyScoring = (): TeamScoring => ({
	points_per_set: metric(null, null),
	attack_points_per_set: metric(null, null),
	blocks_per_set: metric(null, null),
	serve_points_per_set: metric(null, null),
	opponent_error_points_per_set: metric(null, null),
	points_per_game: metric(null, null),
	attack_points_per_game: metric(null, null),
	blocks_per_game: metric(null, null),
	serve_points_per_game: metric(null, null),
	opponent_error_points_per_game: metric(null, null)
});

const team = (
	team_id: number,
	ranks: Partial<Record<keyof TeamMetrics, number | null>>,
	games = 3,
	scoring: Partial<TeamScoring> = {}
): TeamAdvanced => {
	const m = (key: keyof TeamMetrics) => {
		const rank = ranks[key] === undefined ? 1 : ranks[key];
		return metric(rank === null ? null : 60 - rank * 10, rank);
	};
	return {
		team_id,
		games,
		points: { attack: 40, block: 10, serve: 10, opponent_error: 40, total: 100 },
		metrics: {
			attack_success_rate: m('attack_success_rate'),
			serve_point_rate: m('serve_point_rate'),
			receive_excellent_rate: m('receive_excellent_rate'),
			dig_excellent_rate: m('dig_excellent_rate'),
			set_excellent_rate: m('set_excellent_rate'),
			blocks_per_set: m('blocks_per_set')
		},
		scoring: { ...emptyScoring(), ...scoring },
		trend: []
	};
};

const data = (teams: TeamAdvanced[]): TeamAdvancedData => ({
	team_advanced: [{ cup_id: 21, group: 'men', teams }]
});

const others = (ranks: number[]) =>
	ranks.map((r, i) =>
		team(100 + i, {
			attack_success_rate: r,
			serve_point_rate: r,
			receive_excellent_rate: r,
			dig_excellent_rate: r,
			set_excellent_rate: r,
			blocks_per_set: r
		})
	);

describe('teamComparison', () => {
	it('依賽季、組別、球隊找出本隊與組內各隊', () => {
		const t = team(4, {});
		const c = teamComparison(data([t, team(1, {})]), 21, 'men', 4);
		expect(c?.team).toBe(t);
		expect(c?.teams).toHaveLength(2);
		expect(teamComparison(data([t]), 21, 'women', 4)).toBeUndefined();
		expect(teamComparison(data([t]), 21, 'men', 9)).toBeUndefined();
	});
});

describe('metricsConclusion', () => {
	it('取名次最好的一項加上最差的一項', () => {
		const t = team(4, {
			attack_success_rate: 5,
			serve_point_rate: 3,
			receive_excellent_rate: 1,
			dig_excellent_rate: 2,
			set_excellent_rate: 4,
			blocks_per_set: 3
		});
		const c = teamComparison(data([t, ...others([2, 3, 4, 6, 6])]), 21, 'men', 4)!;
		expect(metricsConclusion(c)).toBe('接發球到位率 第 1 / 6，攻擊成功率 第 5 / 6');
	});

	it('名次並列時寫並列', () => {
		const t = team(4, {
			attack_success_rate: 1,
			serve_point_rate: 2,
			receive_excellent_rate: 2,
			dig_excellent_rate: 2,
			set_excellent_rate: 2,
			blocks_per_set: 3
		});
		const tied = team(5, {
			attack_success_rate: 1,
			serve_point_rate: 1,
			receive_excellent_rate: 1,
			dig_excellent_rate: 1,
			set_excellent_rate: 1,
			blocks_per_set: 3
		});
		const c = teamComparison(data([t, tied, ...others([4])]), 21, 'men', 4)!;
		expect(metricsConclusion(c)).toBe('攻擊成功率 並列第 1 / 3，每局攔網 並列第 3 / 3');
	});

	it('分母沒有值的指標不列入，名次分母只數有值的隊', () => {
		const t = team(4, {
			attack_success_rate: 2,
			serve_point_rate: 2,
			receive_excellent_rate: 2,
			dig_excellent_rate: 2,
			set_excellent_rate: null,
			blocks_per_set: 1
		});
		const a = team(1, {
			attack_success_rate: 1,
			serve_point_rate: 3,
			receive_excellent_rate: 3,
			dig_excellent_rate: 3,
			set_excellent_rate: 1,
			blocks_per_set: 3
		});
		const b = team(2, {
			attack_success_rate: null,
			serve_point_rate: 4,
			receive_excellent_rate: 4,
			dig_excellent_rate: 4,
			set_excellent_rate: 2,
			blocks_per_set: 4
		});
		const c = teamComparison(data([t, a, b]), 21, 'men', 4)!;
		expect(metricsConclusion(c)).toBe('每局攔網 第 1 / 3，攻擊成功率 第 2 / 2');
	});

	it('各項名次都相同時合成一句', () => {
		const c = teamComparison(data([team(4, {}), ...others([2])]), 21, 'men', 4)!;
		expect(metricsConclusion(c)).toBe('各項球隊指標都是第 1 / 2');
	});

	it('已賽未滿 3 場不產生', () => {
		const c = teamComparison(data([team(4, {}, 2), ...others([2])]), 21, 'men', 4)!;
		expect(metricsConclusion(c)).toBeNull();
	});
});

type DotPoint = { value: [number, number]; name: string; itemStyle: { opacity: number } };
type DotOption = {
	yAxis: { data: string[] };
	series: { data: DotPoint[] }[];
	tooltip: { formatter: (p: { data: DotPoint }) => string };
};

describe('metricsDotOption', () => {
	const withAttack = (team_id: number, value: number | null, rank: number | null) => {
		const t = team(team_id, {});
		t.metrics.attack_success_rate = metric(value, rank);
		return t;
	};
	const names: Record<number, string> = { 1: '屏東台電', 2: '雲林美津濃', 4: '臺北鳳凰', 5: '龍邁建設' };
	const option = (teams: TeamAdvanced[]) =>
		metricsDotOption(teamComparison(data(teams), 21, 'men', 4)!, (id) => names[id]).option as DotOption;
	const attackRow = (o: DotOption) => o.series[0].data.filter((p) => p.value[1] === 0);

	it('每列一項指標，依固定順序', () => {
		expect(option([team(4, {})]).yAxis.data).toEqual([
			'攻擊成功率',
			'發球得分率',
			'接發球到位率',
			'防守到位率',
			'舉球到位率',
			'每局攔網'
		]);
	});

	it('各列以組內最低到最高換算位置，沒有值的隊不畫', () => {
		const o = option([withAttack(4, 45, 2), withAttack(1, 50, 1), withAttack(2, 40, 3), withAttack(5, null, null)]);
		const x = Object.fromEntries(attackRow(o).map((p) => [p.name, p.value[0]]));
		expect(x).toEqual({ 臺北鳳凰: 50, 屏東台電: 100, 雲林美津濃: 0 });
	});

	it('組內各隊同值時置中', () => {
		const o = option([withAttack(4, 45, 1), withAttack(1, 45, 1)]);
		expect(attackRow(o).map((p) => p.value[0])).toEqual([50, 50]);
	});

	it('本隊強調並畫在最上層，其他隊淡化', () => {
		const row = attackRow(option([withAttack(4, 45, 2), withAttack(1, 50, 1)]));
		expect(row.map((p) => [p.name, p.itemStyle.opacity])).toEqual([
			['屏東台電', 0.35],
			['臺北鳳凰', 1]
		]);
	});

	it('tooltip 顯示隊名、數值與組內名次', () => {
		const o = option([withAttack(4, 45, 2), withAttack(1, 50, 1)]);
		const phoenix = attackRow(o).find((p) => p.name === '臺北鳳凰')!;
		expect(o.tooltip.formatter({ data: phoenix })).toBe('臺北鳳凰<br/>攻擊成功率：45%（第 2 / 2）');
		const blocks = o.series[0].data.find((p) => p.value[1] === 5 && p.name === '屏東台電')!;
		expect(o.tooltip.formatter({ data: blocks })).toBe('屏東台電<br/>每局攔網：50（並列第 1 / 2）');
	});

	it('提示行保留隊名原文', () => {
		const c = teamComparison(data([withAttack(4, 45, 1)]), 21, 'men', 4)!;
		const o = metricsDotOption(c, () => '<img src=x onerror=alert(1)>').option as DotOption;
		const tip = lastSpec().tooltip;
		if (tip.trigger !== 'item') throw new Error('指標點圖應使用 item');
		const point = attackRow(o)[0];
		expect(tip.lines({ name: point.name, value: point.value, data: point })).toEqual([
			'<img src=x onerror=alert(1)>',
			'攻擊成功率：45%（第 1 / 1）'
		]);
	});
});

describe('metricsTable', () => {
	it('每隊一列、每項指標一欄，本隊在最前，其他隊依資料順序', () => {
		const t = team(4, { attack_success_rate: 2, set_excellent_rate: null });
		const names: Record<number, string> = { 4: '臺北鳳凰', 100: '甲隊', 101: '乙隊' };
		const rows = metricsTable(teamComparison(data([...others([1, 3]), t]), 21, 'men', 4)!, (id) => names[id]);
		expect(rows.map((r) => [r.name, r.isTeam])).toEqual([
			['臺北鳳凰', true],
			['甲隊', false],
			['乙隊', false]
		]);
		expect(rows[0].cells[0]).toEqual({ key: 'attack_success_rate', value: '40%', rank: '第 2 / 3' });
		expect(rows[0].cells[4]).toEqual({ key: 'set_excellent_rate', value: '—', rank: '—' });
		expect(rows[1].cells[0]).toEqual({ key: 'attack_success_rate', value: '50%', rank: '第 1 / 3' });
	});
});

const withPoints = (t: TeamAdvanced, p: Partial<TeamAdvanced['points']>): TeamAdvanced => {
	const points = { ...t.points, ...p };
	points.total = p.total ?? points.attack + points.block + points.serve + points.opponent_error;
	return { ...t, points };
};
// 以對手失誤得分佔比控制名次；其餘三項固定 25 / 10 / 15（共 50）
const byError = (id: number, error: number, games = 3) =>
	withPoints(team(id, {}, games), { attack: 25, block: 10, serve: 15, opponent_error: error });
const shares = (id: number, attack: number, block: number, serve: number, opponent_error: number) =>
	withPoints(team(id, {}), { attack, block, serve, opponent_error });
const comparison = (teams: TeamAdvanced[]) => teamComparison(data(teams), 21, 'men', teams[0].team_id)!;

describe('sourcesConclusion', () => {
	it('四項正式名稱', () => {
		expect(SCORE_SOURCES.map((s) => s.label)).toEqual(['攻擊得分', '攔網得分', '發球得分', '對手失誤得分']);
	});

	it('佔比最高的一端：寫組內最高並四捨五入整數', () => {
		// 本隊：25/10/15/error=50 → 對手失誤 50%；對手失誤佔比最高
		const c = comparison([byError(4, 50), byError(1, 10), byError(2, 20)]);
		expect(sourcesConclusion(c)).toBe('對手失誤得分佔 50%，組內最高');
	});

	it('並列最低：其他項不在兩端時取最低端，並列寫並列', () => {
		// 各隊佔比（攻擊／攔網／發球／對手失誤，總分 100）；本隊攻擊 10% 與另一隊並列最低
		const c = comparison([
			shares(4, 10, 30, 30, 30),
			shares(1, 40, 20, 20, 20),
			shares(2, 20, 40, 40, 0),
			shares(3, 10, 10, 10, 70)
		]);
		expect(sourcesConclusion(c)).toBe('攻擊得分佔 10%，組內並列最低');
	});

	it('不在兩端時寫第 k 高，名次相同偏好由高端、再依項目順序', () => {
		const c = comparison([
			shares(4, 20, 20, 20, 40),
			shares(1, 40, 10, 30, 20),
			shares(2, 30, 30, 10, 30),
			shares(3, 5, 35, 10, 50)
		]);
		expect(sourcesConclusion(c)).toBe('發球得分佔 20%，組內第 2 高');
	});

	it('四項都並列最高時取第一項', () => {
		const c = comparison([byError(4, 50), byError(1, 50)]);
		expect(sourcesConclusion(c)).toBe('攻擊得分佔 25%，組內並列最高');
	});

	it('已賽未滿 3 場、可比較的隊少於 2、total 為 0 都不產生', () => {
		expect(sourcesConclusion(comparison([byError(4, 10, 2), byError(1, 20)]))).toBeNull();
		expect(sourcesConclusion(comparison([byError(4, 10)]))).toBeNull();
		const zero = withPoints(team(1, {}), { attack: 0, block: 0, serve: 0, opponent_error: 0 });
		expect(sourcesConclusion(comparison([byError(4, 10), zero]))).toBeNull();
	});
});

type BarOption = {
	yAxis: { data: string[]; inverse: boolean };
	xAxis: { min: number; max: number };
	legend: { data: string[] };
	series: { name: string; stack: string; data: { value: number; itemStyle: { opacity: number } }[] }[];
	tooltip: { formatter: (p: { dataIndex: number }[]) => string };
};

describe('sourcesBarOption', () => {
	const names: Record<number, string> = { 1: '屏東台電', 4: '臺北鳳凰', 2: '雲林美津濃' };
	const zero = withPoints(team(2, {}), { attack: 0, block: 0, serve: 0, opponent_error: 0 });
	const option = () =>
		sourcesBarOption(comparison([byError(4, 50), byError(1, 10), zero]), (id) => names[id]).option as BarOption;

	it('本隊在最上面並註明本隊，total 為 0 的隊不畫', () => {
		const o = option();
		expect(o.yAxis.inverse).toBe(true);
		expect(o.yAxis.data).toEqual(['臺北鳳凰（本隊）', '屏東台電']);
	});

	it('四個 series 同一堆疊、佔比到小數 1 位、其他隊淡化', () => {
		const o = option();
		expect(o.series.map((s) => s.name)).toEqual(['攻擊得分', '攔網得分', '發球得分', '對手失誤得分']);
		expect(new Set(o.series.map((s) => s.stack)).size).toBe(1);
		expect(o.series[0].data.map((d) => d.value)).toEqual([25, 41.7]);
		expect(o.series[0].data.map((d) => d.itemStyle.opacity)).toEqual([1, 0.35]);
		expect(o.xAxis).toMatchObject({ min: 0, max: 100 });
		expect(o.legend.data).toHaveLength(4);
	});

	it('得分來源窄圖每 50 標一次，寬圖每 20 標一次', () => {
		option();
		const spec = lastSpec();
		expect(spec.grid).toEqual({ top: 8 });
		expect(spec.narrow).toEqual({ xAxis: { interval: 50 } });
		expect(spec.xAxis.interval).toBe(20);
	});

	it('tooltip 顯示四項得分數與佔比，並註明推算值', () => {
		const text = option().tooltip.formatter([{ dataIndex: 0 }]);
		expect(text).toContain('臺北鳳凰');
		expect(text).toContain('對手失誤得分：50 分（50%）');
		expect(text.endsWith('對手失誤得分是推算值：比分總分 − 技術得分')).toBe(true);
	});

	it('提示行保留隊名原文', () => {
		sourcesBarOption(comparison([byError(4, 50)]), () => '<img src=x onerror=alert(1)>');
		expect(axisLines(0)[0]).toBe('<img src=x onerror=alert(1)>');
	});
});

describe('sourcesTable', () => {
	it('本隊在第一列，各列有四項得分數與佔比及比分總分', () => {
		const names: Record<number, string> = { 4: '臺北鳳凰', 1: '屏東台電' };
		const rows = sourcesTable(comparison([byError(1, 10), byError(4, 50)].reverse()), (id) => names[id]);
		expect(rows.map((r) => [r.name, r.isTeam, r.total])).toEqual([
			['臺北鳳凰', true, 100],
			['屏東台電', false, 60]
		]);
		expect(rows[0].cells[3]).toEqual({ key: 'opponent_error', points: 50, share: '50%' });
		expect(rows[1].cells[3]).toEqual({ key: 'opponent_error', points: 10, share: '17%' });
	});
});

describe('sourcesHeight', () => {
	it('圖高跟著圖畫的隊數：每隊 2.25rem 再加 6rem', () => {
		const c = comparison([byError(4, 50), byError(1, 10), byError(2, 20), byError(3, 30)]);
		expect(sourcesHeight(c)).toBe('15rem');
	});

	it('總得分為 0 的隊圖不畫，也不算進圖高', () => {
		const zero = withPoints(team(3, {}), { attack: 0, block: 0, serve: 0, opponent_error: 0 });
		const c = comparison([byError(4, 50), byError(1, 10), byError(2, 20), zero]);
		expect(sourcesHeight(c)).toBe('12.75rem');
		expect(sourcesTable(c, (id) => `球隊 ${id}`)).toHaveLength(3);
	});
});

describe('pregameComparison', () => {
	it('依賽季、組別找出主客兩隊與組內各隊', () => {
		const home = team(4, {});
		const away = team(1, {});
		const m = pregameComparison(data([home, away, team(2, {})]), 21, 'men', 4, 1);
		expect(m?.home).toBe(home);
		expect(m?.away).toBe(away);
		expect(m?.teams).toHaveLength(3);
	});

	it('任一隊本季沒有單場數據就沒有對戰比較，也不拿別季代替', () => {
		const d: TeamAdvancedData = {
			team_advanced: [
				{ cup_id: 21, group: 'men', teams: [team(4, {}), team(1, {})] },
				{ cup_id: 22, group: 'men', teams: [team(4, {})] }
			]
		};
		expect(pregameComparison(d, 22, 'men', 4, 1)).toBeUndefined();
		expect(pregameComparison(d, 21, 'women', 4, 1)).toBeUndefined();
		expect(pregameComparison(data([team(4, {}), team(1, {}, 0)]), 21, 'men', 4, 1)).toBeUndefined();
	});
});

describe('pregameConclusion', () => {
	const pair = (home: TeamAdvanced, away: TeamAdvanced) => ({ home, away, teams: [home, away] });
	const better = { attack_success_rate: 1, serve_point_rate: 1, receive_excellent_rate: 1, dig_excellent_rate: 1 };
	const worse = { attack_success_rate: 2, serve_point_rate: 2, receive_excellent_rate: 2, dig_excellent_rate: 2 };

	it('領先項數多的隊伍先講，再講另一隊', () => {
		const home = team(4, { ...better, set_excellent_rate: 2, blocks_per_set: 2 });
		const away = team(1, { ...worse, set_excellent_rate: 1, blocks_per_set: 1 });
		expect(pregameConclusion(pair(home, away), '台電', '鳳凰')).toBe('台電 在 4 項指標領先，鳳凰 在 2 項領先');
		expect(pregameConclusion(pair(away, home), '鳳凰', '台電')).toBe('台電 在 4 項指標領先，鳳凰 在 2 項領先');
	});

	it('一隊全面領先時只講領先的一隊；數值相同與缺值的項目不算', () => {
		const home = team(4, { ...worse, set_excellent_rate: 1, blocks_per_set: null });
		const away = team(1, { ...better, set_excellent_rate: 1, blocks_per_set: 1 });
		expect(pregameConclusion(pair(home, away), '台電', '鳳凰')).toBe('鳳凰 在 4 項指標領先');
	});

	it('兩隊領先項數相同', () => {
		const home = team(4, {
			attack_success_rate: 1,
			serve_point_rate: 1,
			receive_excellent_rate: 1,
			dig_excellent_rate: 2,
			set_excellent_rate: 2,
			blocks_per_set: 2
		});
		const away = team(1, {
			attack_success_rate: 2,
			serve_point_rate: 2,
			receive_excellent_rate: 2,
			dig_excellent_rate: 1,
			set_excellent_rate: 1,
			blocks_per_set: 1
		});
		expect(pregameConclusion(pair(home, away), '台電', '鳳凰')).toBe('兩隊各在 3 項指標領先');
	});

	it('任一隊已賽未滿 3 場不產生結論', () => {
		expect(pregameConclusion(pair(team(4, better), team(1, worse, 2)), '台電', '鳳凰')).toBeNull();
		expect(pregameConclusion(pair(team(4, better, 2), team(1, worse)), '台電', '鳳凰')).toBeNull();
	});
});

describe('pregameBarOption', () => {
	const home = team(4, { attack_success_rate: 1, blocks_per_set: null });
	const away = team(1, { attack_success_rate: 2 });
	const m = { home, away, teams: [home, away, team(2, { attack_success_rate: 3 })] };
	const option = () =>
		pregameBarOption(m, { home: '台電', away: '鳳凰' }, { home: '#c00000', away: '#0050a0' }).option as any;

	it('主隊在左、客隊在右', () => {
		const [h, a] = option().series;
		expect(h).toMatchObject({ name: '台電' });
		expect(a).toMatchObject({ name: '鳳凰' });
		expect(h.data.every((d: { value: number | null }) => d.value === null || d.value <= 0)).toBe(true);
		expect(a.data.every((d: { value: number | null }) => d.value === null || d.value >= 0)).toBe(true);
	});

	it('長條用 teamPalette().chart 圖表隊色，不用原始 hex（#175）', () => {
		const [h, a] = (
			pregameBarOption(m, { home: '台電', away: '鳳凰' }, { home: '#0B304B', away: '#0A4951' }).option as any
		).series;
		expect(h.itemStyle.color).toBe(teamPalette('#0B304B').chart);
		expect(h.itemStyle.color).not.toBe('#0B304B');
		expect(a.itemStyle.color).toBe(teamPalette('#0A4951').chart);
		expect(a.itemStyle.color).not.toBe('#0A4951');
	});

	it('長條以組內最高值為滿格；缺值不畫', () => {
		const [h, a] = option().series;
		expect(h.data[0].value).toBe(-100);
		expect(a.data[0].value).toBe(80);
		expect(h.data[5].value).toBeNull();
	});

	it('圖寬 480px 以下指標名稱移到長條上方、兩側各留 64px 放數值標籤；更寬時名稱在左、兩側依比例留空間', () => {
		option();
		const spec = lastSpec();
		expect(spec.narrow).toEqual({
			grid: { left: 64, right: 64 },
			xAxis: { min: -100, max: 100 },
			yAxis: { axisLabel: { inside: true, margin: 0, verticalAlign: 'bottom', padding: [0, 0, 12, 0] } }
		});
		expect(spec.grid).toMatchObject({ left: 8, right: 16 });
		expect(spec.xAxis).toMatchObject({ min: -170, max: 170 });
		expect(spec.yAxis.axisLabel).toEqual({ inside: false, margin: 8, verticalAlign: 'middle', padding: 0 });
	});

	it('tooltip 顯示兩隊數值', () => {
		const text = option().tooltip.formatter([{ dataIndex: 0 }]);
		expect(text).toContain('攻擊成功率');
		expect(text).toContain('台電：50%');
		expect(text).toContain('鳳凰：40%');
		expect(option().tooltip.formatter([{ dataIndex: 5 }])).toContain('台電：—');
	});

	it('提示行保留隊名原文', () => {
		pregameBarOption(m, { home: '<img src=x onerror=alert(1)>', away: '鳳凰' }, { home: '#c00000', away: '#0050a0' });
		expect(axisLines(0)).toEqual(['攻擊成功率', '<img src=x onerror=alert(1)>：50%', '鳳凰：40%']);
	});
});

describe('pregameTable', () => {
	it('每項指標一列，並列兩隊數值與組內名次', () => {
		const home = team(4, { attack_success_rate: 1, blocks_per_set: null });
		const away = team(1, { attack_success_rate: 2 });
		const rows = pregameTable({ home, away, teams: [home, away, team(2, { attack_success_rate: 3 })] });
		expect(rows).toHaveLength(6);
		expect(rows[0]).toEqual({
			key: 'attack_success_rate',
			label: '攻擊成功率',
			home: { value: '50%', rank: '第 1 / 3' },
			away: { value: '40%', rank: '第 2 / 3' }
		});
		expect(rows[5].home).toEqual({ value: '—', rank: '—' });
	});
});

const gameMetric = (numerator: number, denominator: number, scale = 100) => ({
	numerator,
	denominator,
	value: denominator === 0 ? null : Math.round((numerator / denominator) * scale * 100) / 100
});

describe('球隊逐場趨勢', () => {
	const game = (
		game_id: number,
		date: string,
		opponent_id: number | null,
		attack: [number, number],
		blocks: [number, number] = [2, 3]
	): TeamTrendGame => {
		const zero = gameMetric(0, 0);
		const metrics: TeamGameMetrics = {
			attack_success_rate: gameMetric(...attack),
			serve_point_rate: zero,
			receive_excellent_rate: zero,
			dig_excellent_rate: zero,
			set_excellent_rate: zero,
			blocks_per_set: gameMetric(...blocks, 1)
		};
		const points = {
			attack: attack[0],
			block: blocks[0],
			serve: 0,
			opponent_error: 20,
			total: attack[0] + blocks[0] + 20
		};
		return { game_id, date, opponent_id, points, metrics };
	};
	const withTrend = (trend: TeamTrendGame[]): TeamAdvanced => {
		const sum = (key: keyof TeamGameMetrics, part: 'numerator' | 'denominator') =>
			trend.reduce((n, g) => n + g.metrics[key][part], 0);
		const total = (key: keyof TeamGameMetrics, scale: number) => {
			const den = sum(key, 'denominator');
			return {
				numerator: sum(key, 'numerator'),
				denominator: den,
				value: den ? Math.round((sum(key, 'numerator') / den) * scale * 100) / 100 : null,
				rank: 1
			};
		};
		return {
			...team(4, {}, trend.length),
			metrics: {
				attack_success_rate: total('attack_success_rate', 100),
				serve_point_rate: total('serve_point_rate', 100),
				receive_excellent_rate: total('receive_excellent_rate', 100),
				dig_excellent_rate: total('dig_excellent_rate', 100),
				set_excellent_rate: total('set_excellent_rate', 100),
				blocks_per_set: total('blocks_per_set', 1)
			},
			trend
		};
	};
	const names: Record<number, string> = { 1: '台電', 2: '美津濃' };
	const teamName = (id: number) => names[id];
	// 前 2 場 攻擊 10/40 = 25%；近 3 場 30/60 = 50%；整季 40/100 = 40% → 高 10 個百分點
	const season = withTrend([
		game(1, '2026-01-03', 1, [5, 20]),
		game(2, '2026-01-10', 2, [5, 20]),
		game(3, '2026-01-17', 1, [10, 20]),
		game(4, '2026-01-24', 2, [10, 20]),
		game(5, '2026-01-31', null, [10, 20], [4, 4])
	]);

	type Fmt = (p: { dataIndex: number }[]) => string;
	type O = {
		xAxis: { data: string[] };
		yAxis: { min?: number; max?: number; name: string };
		series: { name: string; connectNulls: boolean; data: unknown[] }[];
		tooltip: { formatter: Fmt };
	};

	it('折線沿用球員逐場趨勢的做法：MM/DD、比率 y 軸 0–100、分母為 0 是空點', () => {
		const o = teamTrendOption(season, 'attack_success_rate', teamName).option as O;
		expect(o.xAxis.data).toEqual(['01/03', '01/10', '01/17', '01/24', '01/31']);
		expect(o.yAxis).toMatchObject({ min: 0, max: 100, name: '%' });
		expect(o.series.map((s) => s.name)).toEqual(['攻擊成功率']);
		expect(o.series[0].connectNulls).toBe(false);
		expect(o.series[0].data).toEqual([25, 25, 50, 50, 50]);
		expect((teamTrendOption(season, 'serve_point_rate', teamName).option as O).series[0].data).toEqual([
			null,
			null,
			null,
			null,
			null
		]);
	});

	it('提示框列出日期、對手與分子分母；對手不明時只列日期', () => {
		const o = teamTrendOption(season, 'attack_success_rate', teamName).option as O;
		expect(o.tooltip.formatter([{ dataIndex: 1 }])).toBe('2026-01-10 對 美津濃<br/>攻擊成功率：25%（得分 5／20）');
		expect(o.tooltip.formatter([{ dataIndex: 4 }])).toBe('2026-01-31<br/>攻擊成功率：50%（得分 10／20）');
		const blocks = teamTrendOption(season, 'blocks_per_set', teamName).option as O;
		expect(blocks.yAxis.max).toBeUndefined();
		expect(blocks.tooltip.formatter([{ dataIndex: 4 }])).toContain('每局攔網：1（攔網 4／4 局）');
	});

	it('提示行保留對手隊名原文', () => {
		teamTrendOption(season, 'attack_success_rate', () => '<img src=x onerror=alert(1)>');
		expect(axisLines(1)).toEqual(['2026-01-10 對 <img src=x onerror=alert(1)>', '攻擊成功率：25%（得分 5／20）']);
	});

	it('結論是近 3 場加總後再除，與本季整體的差距', () => {
		expect(trendConclusion(season, 'attack_success_rate')).toBe('近 3 場攻擊成功率比本季整體高 10 個百分點');
		// 每局攔網：近 3 場 8/10 = 0.8；整季 12/16 = 0.75
		expect(trendConclusion(season, 'blocks_per_set')).toBe('近 3 場每局攔網比本季整體多 0.05 次');
	});

	it('比本季低時說低，差距四捨五入為 0 時說持平', () => {
		const down = withTrend([
			game(1, '2026-01-03', 1, [9, 10]),
			...[2, 3, 4].map((i) => game(i, `2026-01-1${i}`, 1, [5, 10]))
		]);
		expect(trendConclusion(down, 'attack_success_rate')).toBe('近 3 場攻擊成功率比本季整體低 10 個百分點');
		const flat = withTrend([1, 2, 3, 4].map((i) => game(i, `2026-01-1${i}`, 1, [5, 10])));
		expect(trendConclusion(flat, 'attack_success_rate')).toBe('近 3 場攻擊成功率與本季整體持平');
	});

	it('已賽 3 場以下（近 3 場即整季）、或近 3 場分母為 0 時不產生結論', () => {
		const two = withTrend([game(1, '2026-01-03', 1, [5, 10]), game(2, '2026-01-10', 2, [6, 10])]);
		expect(trendConclusion(two, 'attack_success_rate')).toBeNull();
		const three = withTrend([
			game(1, '2026-01-03', 1, [5, 10]),
			game(2, '2026-01-10', 2, [6, 10]),
			game(3, '2026-01-17', 1, [9, 10])
		]);
		expect(trendConclusion(three, 'attack_success_rate')).toBeNull();
		expect(trendConclusion(season, 'serve_point_rate')).toBeNull();
	});

	it('表格每場一列，列出日期、對手與六項指標', () => {
		const rows = trendTable(season, teamName);
		expect(rows).toHaveLength(5);
		expect(rows[0]).toMatchObject({ game_id: 1, date: '2026-01-03', opponent: '台電' });
		expect(rows[4].opponent).toBe('—');
		expect(rows[0].cells.map((c) => c.value)).toEqual(['25%', '—', '—', '—', '—', '0.67']);
	});
});

describe('賽後對戰比較', () => {
	const trendGame = (
		game_id: number,
		opponent_id: number,
		points: TeamAdvanced['points'],
		overrides: Partial<TeamGameMetrics> = {}
	): TeamTrendGame => ({
		game_id,
		date: '2026-01-10',
		opponent_id,
		points,
		metrics: {
			attack_success_rate: gameMetric(40, 100),
			serve_point_rate: gameMetric(5, 50),
			receive_excellent_rate: gameMetric(30, 60),
			dig_excellent_rate: gameMetric(20, 40),
			set_excellent_rate: gameMetric(35, 70),
			blocks_per_set: gameMetric(6, 3, 1),
			...overrides
		}
	});
	const withGames = (team_id: number, trend: TeamTrendGame[]): TeamAdvanced => ({
		...team(team_id, {}, Math.max(1, trend.length)),
		trend
	});

	it('兩隊都有該場單場數據時回傳雙方該場資料，任一隊缺資料或賽季組別不符回 undefined', () => {
		const homeGame = trendGame(10, 1, { attack: 40, block: 6, serve: 5, opponent_error: 24, total: 75 });
		const awayGame = trendGame(10, 4, { attack: 35, block: 8, serve: 5, opponent_error: 17, total: 65 });
		const d = data([withGames(4, [homeGame]), withGames(1, [awayGame])]);

		expect(postgameComparison(d, 21, 'men', 10, 4, 1)).toEqual({ home: homeGame, away: awayGame });
		expect(postgameComparison(d, 21, 'men', 99, 4, 1)).toBeUndefined();
		expect(postgameComparison(d, 21, 'women', 10, 4, 1)).toBeUndefined();
		expect(postgameComparison(d, 22, 'men', 10, 4, 1)).toBeUndefined();
		expect(postgameComparison(data([withGames(4, [homeGame]), withGames(1, [])]), 21, 'men', 10, 4, 1)).toBeUndefined();
	});

	it('得分來源列出五列並標示較高一方，同值不標示', () => {
		const home = trendGame(10, 1, { attack: 40, block: 6, serve: 5, opponent_error: 24, total: 75 });
		const away = trendGame(10, 4, { attack: 35, block: 8, serve: 5, opponent_error: 17, total: 65 });

		expect(postgameSourceRows({ home, away })).toEqual([
			{ key: 'attack', label: '攻擊得分', home: '40', away: '35', leader: 'home' },
			{ key: 'block', label: '攔網得分', home: '6', away: '8', leader: 'away' },
			{ key: 'serve', label: '發球得分', home: '5', away: '5', leader: null },
			{ key: 'opponent_error', label: '對手失誤得分', home: '24', away: '17', leader: 'home' },
			{ key: 'total', label: '總得分', home: '75', away: '65', leader: 'home' }
		]);
	});

	it('對手失誤得分推算為負值時顯示「—」且不標示較高一方，0 仍顯示 0', () => {
		const home = trendGame(10, 1, { attack: 80, block: 0, serve: 0, opponent_error: -5, total: 75 });
		const away = trendGame(10, 4, { attack: 50, block: 5, serve: 5, opponent_error: 0, total: 60 });

		const rows = postgameSourceRows({ home, away });
		expect(rows.find((r) => r.key === 'opponent_error')).toEqual({
			key: 'opponent_error',
			label: '對手失誤得分',
			home: '—',
			away: '0',
			leader: null
		});
		expect(rows.find((r) => r.key === 'attack')).toEqual({
			key: 'attack',
			label: '攻擊得分',
			home: '80',
			away: '50',
			leader: 'home'
		});
		expect(rows.find((r) => r.key === 'total')).toEqual({
			key: 'total',
			label: '總得分',
			home: '75',
			away: '60',
			leader: 'home'
		});
	});

	it('球隊指標六列格式與球隊頁逐場趨勢一致，分母為 0 顯示「—」且不標示較高一方', () => {
		const homeGame = trendGame(
			10,
			1,
			{ attack: 40, block: 6, serve: 5, opponent_error: 24, total: 75 },
			{
				attack_success_rate: gameMetric(45, 100),
				serve_point_rate: gameMetric(0, 0),
				set_excellent_rate: gameMetric(30, 60),
				blocks_per_set: gameMetric(6, 3, 1)
			}
		);
		const awayGame = trendGame(
			10,
			4,
			{ attack: 35, block: 9, serve: 5, opponent_error: 16, total: 65 },
			{
				attack_success_rate: gameMetric(40, 100),
				serve_point_rate: gameMetric(5, 50),
				set_excellent_rate: gameMetric(30, 60),
				blocks_per_set: gameMetric(9, 3, 1)
			}
		);
		const homeTeam = withGames(4, [homeGame]);
		const rows = postgameMetricRows({ home: homeGame, away: awayGame });

		expect(rows).toEqual([
			{ key: 'attack_success_rate', label: '攻擊成功率', home: '45%', away: '40%', leader: 'home' },
			{ key: 'serve_point_rate', label: '發球得分率', home: '—', away: '10%', leader: null },
			{ key: 'receive_excellent_rate', label: '接發球到位率', home: '50%', away: '50%', leader: null },
			{ key: 'dig_excellent_rate', label: '防守到位率', home: '50%', away: '50%', leader: null },
			{ key: 'set_excellent_rate', label: '舉球到位率', home: '50%', away: '50%', leader: null },
			{ key: 'blocks_per_set', label: '每局攔網', home: '2', away: '3', leader: 'away' }
		]);
		const trendRow = trendTable(homeTeam, () => '對手')[0];
		expect(rows.map((r) => r.home)).toEqual(trendRow.cells.map((c) => c.value));
	});
});

describe('球隊得分量', () => {
	const scoringSet = (
		pts: [number | null, number | null],
		atk: [number | null, number | null] = [14, 1],
		blk: [number | null, number | null] = [2.5, 1],
		srv: [number | null, number | null] = [1.5, 1],
		opp: [number | null, number | null] = [5.15, 1],
		ptsGame: [number | null, number | null] = [81.2, 2],
		atkGame: [number | null, number | null] = [48, 1],
		blkGame: [number | null, number | null] = [9, 1],
		srvGame: [number | null, number | null] = [5, 1],
		oppGame: [number | null, number | null] = [19.2, 1]
	): TeamScoring => ({
		points_per_set: metric(...pts),
		attack_points_per_set: metric(...atk),
		blocks_per_set: metric(...blk),
		serve_points_per_set: metric(...srv),
		opponent_error_points_per_set: metric(...opp),
		points_per_game: metric(...ptsGame),
		attack_points_per_game: metric(...atkGame),
		blocks_per_game: metric(...blkGame),
		serve_points_per_game: metric(...srvGame),
		opponent_error_points_per_game: metric(...oppGame)
	});

	it('五列順序與每局／場均十項正式名稱固定', () => {
		expect(SCORING_ROWS.map((r) => r.rowLabel)).toEqual(['得分', '攻擊得分', '攔網', '發球得分', '對手失誤得分']);
		expect(scoringKeys('per_set')).toEqual([
			'points_per_set',
			'attack_points_per_set',
			'blocks_per_set',
			'serve_points_per_set',
			'opponent_error_points_per_set'
		]);
		expect(scoringKeys('per_game')).toEqual([
			'points_per_game',
			'attack_points_per_game',
			'blocks_per_game',
			'serve_points_per_game',
			'opponent_error_points_per_game'
		]);
		expect(scoringKeys('per_set').map(scoringLabel)).toEqual([
			'每局得分',
			'每局攻擊得分',
			'每局攔網',
			'每局發球得分',
			'每局對手失誤得分'
		]);
		expect(scoringKeys('per_game').map(scoringLabel)).toEqual([
			'場均得分',
			'場均攻擊得分',
			'場均攔網',
			'場均發球得分',
			'場均對手失誤得分'
		]);
	});

	it('scoringConclusion：依模式顯示每局或場均得分與名次，含並列', () => {
		const self = team(4, {}, 5, scoringSet([23.15, 1], [14, 1], [2.5, 1], [1.5, 1], [5.15, 1], [81.2, 2]));
		const tied = team(1, {}, 5, scoringSet([21.5, 2], [13, 2], [2.0, 2], [1.5, 1], [5.0, 2], [81.2, 2]));
		const leaderGame = team(2, {}, 5, scoringSet([21.0, 3], [12, 3], [2.0, 2], [1.0, 3], [6.0, 3], [84.0, 1]));
		const others3 = [3, 5, 6].map((id, idx) =>
			team(id, {}, 5, scoringSet([19 - idx, 4 + idx], [11, 4], [1.5, 4], [1, 4], [4, 4], [75 - idx, 4 + idx]))
		);
		const c = teamComparison(data([self, tied, leaderGame, ...others3]), 21, 'men', 4)!;

		expect(scoringConclusion(c, 'per_set')).toBe('每局得分 23.15 分，組內第 1 / 6');
		expect(scoringConclusion(c, 'per_game')).toBe('場均得分 81.2 分，組內並列第 2 / 6');
	});

	it('scoringConclusion：已賽未滿 3 場或分母為 0 缺值時回傳 null', () => {
		const fewGames = team(4, {}, 2, scoringSet([23.15, 1]));
		expect(scoringConclusion(teamComparison(data([fewGames]), 21, 'men', 4)!, 'per_set')).toBeNull();

		const missing = team(4, {}, 5, scoringSet([null, null], [14, 1], [2.5, 1], [1.5, 1], [5.15, 1], [null, null]));
		const c = teamComparison(data([missing]), 21, 'men', 4)!;
		expect(scoringConclusion(c, 'per_set')).toBeNull();
		expect(scoringConclusion(c, 'per_game')).toBeNull();
	});

	type ScoringDotPoint = {
		value: [number, number];
		name: string;
		detail: string;
		isTeam: boolean;
		symbolSize: number;
		itemStyle: { opacity: number };
	};
	type ScoringDotOption = {
		xAxis: { min: number; max: number; interval: number };
		yAxis: { type: string; data: string[]; inverse: boolean };
		series: { type: string; name: string; data: ScoringDotPoint[] }[];
		tooltip: { formatter: (p: { data: ScoringDotPoint }) => string };
	};

	it('scoringDotOption：五列順序、低到高換算、缺值不畫、同值置中、本隊上層淡化與切換', () => {
		const names: Record<number, string> = { 4: '臺北鳳凰', 1: '屏東台電', 2: '雲林美津濃', 5: '龍邁建設' };
		const self = team(4, {}, 4, scoringSet([22, 2], [12, 1], [2, 1], [1, 1], [7, 1], [80, 2], [44, 1]));
		const t1 = team(1, {}, 4, scoringSet([24, 1], [12, 1], [2, 1], [1, 1], [9, 1], [88, 1], [44, 1]));
		const t2 = team(2, {}, 4, scoringSet([20, 3], [12, 1], [2, 1], [1, 1], [5, 1], [72, 3], [44, 1]));
		const t5 = team(
			5,
			{},
			4,
			scoringSet([null, null], [null, null], [null, null], [null, null], [null, null], [null, null])
		);

		const c = teamComparison(data([t1, self, t2, t5]), 21, 'men', 4)!;
		const perSet = scoringDotOption(c, 'per_set', (id) => names[id]).option as ScoringDotOption;
		expect(perSet.xAxis).toMatchObject({ min: 0, max: 100, interval: 100 });
		expect(perSet.yAxis).toEqual({
			type: 'category',
			data: ['得分', '攻擊得分', '攔網', '發球得分', '對手失誤得分'],
			inverse: true
		});
		expect(perSet.series[0].name).toBe('每局得分');

		const row0 = perSet.series[0].data.filter((p) => p.value[1] === 0);
		expect(Object.fromEntries(row0.map((p) => [p.name, p.value[0]]))).toEqual({
			臺北鳳凰: 50,
			屏東台電: 100,
			雲林美津濃: 0
		});
		expect(row0.map((p) => [p.name, p.symbolSize, p.itemStyle.opacity])).toEqual([
			['屏東台電', 10, 0.35],
			['雲林美津濃', 10, 0.35],
			['臺北鳳凰', 16, 1]
		]);

		// 同值置中 50
		const row1 = perSet.series[0].data.filter((p) => p.value[1] === 1);
		expect(row1.map((p) => p.value[0])).toEqual([50, 50, 50]);

		const phoenixPoint = row0.find((p) => p.name === '臺北鳳凰')!;
		expect(perSet.tooltip.formatter({ data: phoenixPoint })).toBe('臺北鳳凰<br/>每局得分：22（第 2 / 3）');

		const perGame = scoringDotOption(c, 'per_game', (id) => names[id]).option as ScoringDotOption;
		expect(perGame.series[0].name).toBe('場均得分');
		const gamePhoenix = perGame.series[0].data.find((p) => p.value[1] === 0 && p.name === '臺北鳳凰')!;
		expect(perGame.tooltip.formatter({ data: gamePhoenix })).toBe('臺北鳳凰<br/>場均得分：80（第 2 / 3）');
	});

	it('scoringDotOption：tooltip 提示行保留隊名原文', () => {
		const self = team(4, {}, 3, scoringSet([23, 1]));
		const c = teamComparison(data([self]), 21, 'men', 4)!;
		const o = scoringDotOption(c, 'per_set', () => '<img src=x onerror=alert(1)>').option as ScoringDotOption;
		const tip = lastSpec().tooltip;
		if (tip.trigger !== 'item') throw new Error('得分量點圖應使用 item');
		const point = o.series[0].data[0];
		expect(tip.lines({ name: point.name, value: point.value, data: point })).toEqual([
			'<img src=x onerror=alert(1)>',
			'每局得分：23（第 1 / 1）'
		]);
	});

	it('scoringTable：本隊在最前，依模式切換五格數值與名次，缺值顯示 —', () => {
		const names: Record<number, string> = { 4: '臺北鳳凰', 1: '屏東台電', 2: '雲林美津濃' };
		const self = team(4, {}, 3, scoringSet([23.15, 1], [14, 1], [2.5, 1], [1.5, 1], [null, null], [81.2, 2]));
		const t1 = team(1, {}, 3, scoringSet([22.0, 2], [13, 2], [2.0, 2], [1.5, 1], [5.5, 1], [84.0, 1]));
		const t2 = team(2, {}, 3, scoringSet([20.0, 3], [12, 3], [1.5, 3], [1.0, 3], [5.5, 1], [78.0, 3]));
		const c = teamComparison(data([t1, self, t2]), 21, 'men', 4)!;

		const setRows = scoringTable(c, 'per_set', (id) => names[id]);
		expect(setRows.map((r) => [r.name, r.isTeam])).toEqual([
			['臺北鳳凰', true],
			['屏東台電', false],
			['雲林美津濃', false]
		]);
		expect(setRows[0].cells).toEqual([
			{ key: 'points_per_set', value: '23.15', rank: '第 1 / 3' },
			{ key: 'attack_points_per_set', value: '14', rank: '第 1 / 3' },
			{ key: 'blocks_per_set', value: '2.5', rank: '第 1 / 3' },
			{ key: 'serve_points_per_set', value: '1.5', rank: '並列第 1 / 3' },
			{ key: 'opponent_error_points_per_set', value: '—', rank: '—' }
		]);
		expect(setRows[1].cells[4]).toEqual({
			key: 'opponent_error_points_per_set',
			value: '5.5',
			rank: '並列第 1 / 2'
		});

		const gameRows = scoringTable(c, 'per_game', (id) => names[id]);
		expect(gameRows[0].cells[0]).toEqual({
			key: 'points_per_game',
			value: '81.2',
			rank: '第 2 / 3'
		});
		expect(gameRows[1].cells[0]).toEqual({
			key: 'points_per_game',
			value: '84',
			rank: '第 1 / 3'
		});
	});
});
