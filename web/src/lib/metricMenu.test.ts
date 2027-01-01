import { describe, expect, it } from 'vitest';
import type { PlayerAdvancedEntry, PositionDistribution } from '#lib/data/types.js';
import { METRIC_KEYS, type GameLogEntry, type MetricKey } from './advanced.js';
import { metricMenu, pickMetric } from './metricMenu.js';

const metric = (value: number | null) => ({ numerator: value ?? 0, denominator: value === null ? 0 : 10, value });

const advancedEntry = (
	over: {
		eligible?: MetricKey[];
		blocks_per_set?: number | null;
		serve_point_rate?: number | null;
		dig_excellent_rate?: number | null;
		position?: string | null;
	} = {}
): PlayerAdvancedEntry => ({
	player_id: 1,
	cup_id: 22,
	group: 'men',
	position: over.position ?? 'OH',
	games: 10,
	team_sets: 36,
	below_threshold: false,
	eligible: over.eligible ?? [...METRIC_KEYS],
	ratios: {
		attack_success_rate: metric(45),
		receive_excellent_rate: metric(50),
		serve_point_rate: metric(over.serve_point_rate === undefined ? 6 : over.serve_point_rate),
		dig_excellent_rate: metric(over.dig_excellent_rate === undefined ? 40 : over.dig_excellent_rate),
		points_per_game: metric(12),
		set_excellent_rate: metric(60),
		blocks_per_set: metric(over.blocks_per_set === undefined ? 0.5 : over.blocks_per_set),
		blocks_per_game: metric(1.5),
		defense_load: metric(80),
		defense_efficiency: metric(42)
	},
	pr: {
		attack_success_rate: 75,
		receive_excellent_rate: 60,
		serve_point_rate: 50,
		dig_excellent_rate: 55,
		set_excellent_rate: 80,
		blocks_per_set: 70,
		blocks_per_game: 65,
		defense_efficiency: 58
	}
});

const positionDist = (emptyMetrics: readonly MetricKey[] = []): PositionDistribution => ({
	cup_id: 22,
	group: 'men',
	position: 'OH',
	metrics: Object.fromEntries(
		METRIC_KEYS.map((k) => [
			k,
			emptyMetrics.includes(k) ? { median: null, values: [] } : { median: 50, values: [30, 50, 70] }
		])
	) as PositionDistribution['metrics']
});

const gameEntry = (blocksPerSet: number | null): GameLogEntry => ({
	date: '2026-01-10',
	golden: false,
	metrics: {
		attack_success_rate: [10, 20, 50],
		serve_point_rate: [1, 10, 10],
		blocks_per_set: [blocksPerSet === null ? 1 : blocksPerSet * 3, blocksPerSet === null ? null : 3, blocksPerSet],
		receive_excellent_rate: [5, 10, 50],
		dig_excellent_rate: [4, 10, 40],
		set_excellent_rate: [0, 0, null]
	},
	stats: {
		sets_played: 3,
		attack_total: 20,
		attack_points: 10,
		block_points: 1,
		serve_total: 10,
		serve_points: 1,
		receive_total: 10,
		receive_excellent: 5,
		dig_total: 10,
		dig_excellent: 4,
		set_total: 0,
		set_excellent: 0,
		total_points: 12
	}
});

describe('metricMenu', () => {
	it('依位置回傳 pr 完整清單，非舉球（S）不列舉球到位率', () => {
		const input = {
			advanced: advancedEntry(),
			distribution: positionDist(),
			gameLog: [gameEntry(0.5)]
		};
		expect(metricMenu({ ...input, position: 'S' }).pr).toEqual([
			'attack_success_rate',
			'receive_excellent_rate',
			'serve_point_rate',
			'dig_excellent_rate',
			'set_excellent_rate',
			'blocks_per_set',
			'blocks_per_game',
			'defense_efficiency'
		]);
		expect(metricMenu({ ...input, position: 'L' }).pr).toEqual([
			'attack_success_rate',
			'receive_excellent_rate',
			'serve_point_rate',
			'dig_excellent_rate',
			'defense_efficiency'
		]);
		for (const position of ['OH', 'MB', 'OP']) {
			expect(metricMenu({ ...input, position }).pr).toEqual([
				'attack_success_rate',
				'receive_excellent_rate',
				'serve_point_rate',
				'dig_excellent_rate',
				'blocks_per_set',
				'blocks_per_game',
				'defense_efficiency'
			]);
		}
	});

	it('每局攔網值為 null 時 pr 不列它，場均攔網與其他值為 null 的項目照列', () => {
		const advanced = advancedEntry({
			blocks_per_set: null,
			serve_point_rate: null,
			dig_excellent_rate: null
		});
		expect(
			metricMenu({
				advanced,
				distribution: positionDist(),
				gameLog: [gameEntry(null)],
				position: 'OH'
			}).pr
		).toEqual([
			'attack_success_rate',
			'receive_excellent_rate',
			'serve_point_rate',
			'dig_excellent_rate',
			'blocks_per_game',
			'defense_efficiency'
		]);
	});

	it('advanced 為 null 時 pr 與 distribution 為空，trend 仍可用', () => {
		const menu = metricMenu({
			advanced: null,
			distribution: positionDist(),
			gameLog: [gameEntry(0.5)],
			position: 'OH'
		});
		expect(menu.pr).toEqual([]);
		expect(menu.distribution).toEqual({ keys: [], initial: undefined });
		expect(menu.trend).toEqual({
			keys: [
				'points',
				'attack_success_rate',
				'serve_point_rate',
				'blocks_per_set',
				'block_points',
				'receive_excellent_rate',
				'dig_excellent_rate',
				'set_excellent_rate'
			],
			initial: 'attack_success_rate'
		});
	});

	it('distribution.keys 只列達標項目且依 METRIC_KEYS 排序；distribution 為 null 時為空', () => {
		const advanced = advancedEntry({
			eligible: ['defense_efficiency', 'points_per_game', 'attack_success_rate'],
			dig_excellent_rate: null
		});
		const distribution = positionDist(['points_per_game']);
		expect(
			metricMenu({
				advanced,
				distribution,
				gameLog: [gameEntry(0.5)],
				position: 'OH'
			}).distribution.keys
		).toEqual(['attack_success_rate', 'points_per_game', 'defense_efficiency']);
		expect(
			metricMenu({
				advanced,
				distribution: null,
				gameLog: [gameEntry(0.5)],
				position: 'OH'
			}).distribution
		).toEqual({ keys: [], initial: undefined });
	});

	it('位置 L 即使 eligible 含攔網項目，三份清單都不列攔網', () => {
		const menu = metricMenu({
			advanced: advancedEntry({
				position: 'L',
				eligible: ['receive_excellent_rate', 'blocks_per_set', 'blocks_per_game', 'dig_excellent_rate'],
				blocks_per_set: 0.5
			}),
			distribution: positionDist(),
			gameLog: [gameEntry(0.5)],
			position: 'L'
		});
		expect(menu.pr).toEqual([
			'attack_success_rate',
			'receive_excellent_rate',
			'serve_point_rate',
			'dig_excellent_rate',
			'defense_efficiency'
		]);
		expect(menu.distribution.keys).toEqual(['receive_excellent_rate', 'dig_excellent_rate']);
		expect(menu.trend.keys).toEqual([
			'points',
			'attack_success_rate',
			'serve_point_rate',
			'receive_excellent_rate',
			'dig_excellent_rate',
			'set_excellent_rate'
		]);
	});

	it('逐場紀錄全無每局攔網值或無場次時趨勢不列每局攔網；任一場有值含 0 即列入', () => {
		const withoutBps = [
			'points',
			'attack_success_rate',
			'serve_point_rate',
			'block_points',
			'receive_excellent_rate',
			'dig_excellent_rate',
			'set_excellent_rate'
		];
		const withBps = [
			'points',
			'attack_success_rate',
			'serve_point_rate',
			'blocks_per_set',
			'block_points',
			'receive_excellent_rate',
			'dig_excellent_rate',
			'set_excellent_rate'
		];
		expect(metricMenu({ advanced: null, distribution: null, gameLog: [], position: 'MB' }).trend.keys).toEqual(
			withoutBps
		);
		expect(
			metricMenu({ advanced: null, distribution: null, gameLog: [gameEntry(null), gameEntry(null)], position: 'MB' })
				.trend.keys
		).toEqual(withoutBps);
		expect(
			metricMenu({ advanced: null, distribution: null, gameLog: [gameEntry(null), gameEntry(0)], position: 'MB' }).trend
				.keys
		).toEqual(withBps);
		expect(
			metricMenu({ advanced: null, distribution: null, gameLog: [gameEntry(null), gameEntry(0.67)], position: 'MB' })
				.trend.keys
		).toEqual(withBps);
	});

	it('依位置決定分佈圖與逐場趨勢的 initial，偏好項不在清單時退回第一項', () => {
		const fullAdv = advancedEntry();
		const dist = positionDist();
		const log = [gameEntry(0.5)];
		const expectedInitials: [string | null, MetricKey, string][] = [
			['S', 'set_excellent_rate', 'set_excellent_rate'],
			['L', 'receive_excellent_rate', 'receive_excellent_rate'],
			['OH', 'attack_success_rate', 'attack_success_rate'],
			['OP', 'attack_success_rate', 'attack_success_rate'],
			['MB', 'blocks_per_set', 'blocks_per_set'],
			[null, 'attack_success_rate', 'points'],
			['X', 'attack_success_rate', 'points']
		];
		for (const [position, distInit, trendInit] of expectedInitials) {
			const menu = metricMenu({ advanced: fullAdv, distribution: dist, gameLog: log, position });
			expect(menu.distribution.initial).toBe(distInit);
			expect(menu.trend.initial).toBe(trendInit);
		}
		expect(
			metricMenu({
				advanced: advancedEntry({ eligible: ['serve_point_rate', 'dig_excellent_rate'] }),
				distribution: dist,
				gameLog: log,
				position: 'S'
			}).distribution.initial
		).toBe('serve_point_rate');
		expect(
			metricMenu({
				advanced: advancedEntry({ eligible: ['attack_success_rate', 'blocks_per_game'] }),
				distribution: dist,
				gameLog: log,
				position: 'MB'
			}).distribution.initial
		).toBe('attack_success_rate');
		expect(
			metricMenu({
				advanced: fullAdv,
				distribution: dist,
				gameLog: [gameEntry(null)],
				position: 'MB'
			}).trend.initial
		).toBe('block_points');
	});
});

describe('pickMetric', () => {
	it('選取項在清單裡就沿用，不在或為 null 就退回 initial；換回原清單時恢復原選擇', () => {
		const seasonA = metricMenu({
			advanced: advancedEntry({ eligible: ['attack_success_rate', 'dig_excellent_rate'] }),
			distribution: positionDist(),
			gameLog: [gameEntry(0.5)],
			position: 'OH'
		}).distribution;
		const seasonB = metricMenu({
			advanced: advancedEntry({ eligible: ['attack_success_rate', 'serve_point_rate'] }),
			distribution: positionDist(),
			gameLog: [gameEntry(0.5)],
			position: 'OH'
		}).distribution;

		expect(pickMetric(seasonA, null)).toBe('attack_success_rate');
		const selected: MetricKey = 'dig_excellent_rate';
		expect(pickMetric(seasonA, selected)).toBe('dig_excellent_rate');
		expect(pickMetric(seasonB, selected)).toBe('attack_success_rate');
		expect(pickMetric(seasonA, selected)).toBe('dig_excellent_rate');

		const empty = { keys: [] as MetricKey[], initial: undefined };
		expect(pickMetric(empty, selected)).toBeUndefined();
		expect(pickMetric(empty, null)).toBeUndefined();
	});
});
