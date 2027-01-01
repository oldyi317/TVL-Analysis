import {
	METRIC_KEYS,
	PR_METRICS,
	TREND_METRICS,
	type GameLogEntry,
	type MetricKey,
	type PrKey,
	type TrendMetric
} from '#lib/advanced.js';
import type { PlayerAdvancedEntry, PositionDistribution } from '#lib/data/types.js';

const BLOCK_METRICS: ReadonlySet<string> = new Set(['blocks_per_set', 'blocks_per_game', 'block_points']);

const PREFERRED_METRICS: Record<string, readonly (MetricKey | TrendMetric)[]> = {
	S: ['set_excellent_rate'],
	L: ['receive_excellent_rate'],
	OH: ['attack_success_rate'],
	OP: ['attack_success_rate'],
	MB: ['blocks_per_set', 'block_points']
};

const hiddenFor = (position: string | null, key: string) => position === 'L' && BLOCK_METRICS.has(key);

function initialMetric<K extends string>(keys: readonly K[], position: string | null): K | undefined {
	for (const preferred of PREFERRED_METRICS[position ?? ''] ?? []) {
		const found = keys.find((key) => key === preferred);
		if (found !== undefined) return found;
	}
	return keys[0];
}

export function metricMenu({
	advanced,
	distribution,
	gameLog,
	position
}: {
	advanced: PlayerAdvancedEntry | null;
	distribution: PositionDistribution | null;
	gameLog: readonly GameLogEntry[];
	position: string | null;
}): {
	pr: PrKey[];
	distribution: { keys: MetricKey[]; initial: MetricKey | undefined };
	trend: { keys: TrendMetric[]; initial: TrendMetric };
} {
	const pr = advanced
		? PR_METRICS.filter(
				(key) =>
					!hiddenFor(position, key) &&
					(key !== 'set_excellent_rate' || position === 'S') &&
					(key !== 'blocks_per_set' || advanced.ratios.blocks_per_set.value !== null)
			)
		: [];
	const distributionKeys =
		advanced && distribution
			? METRIC_KEYS.filter((key) => !hiddenFor(position, key) && advanced.eligible.includes(key))
			: [];
	const hasBlocksPerSet = gameLog.some((entry) => entry.metrics.blocks_per_set[2] !== null);
	const trendKeys = TREND_METRICS.filter(
		(key) => !hiddenFor(position, key) && (key !== 'blocks_per_set' || hasBlocksPerSet)
	);
	return {
		pr,
		distribution: { keys: distributionKeys, initial: initialMetric(distributionKeys, position) },
		trend: { keys: trendKeys, initial: initialMetric(trendKeys, position) ?? 'points' }
	};
}

export function pickMetric<K extends string, I extends K | undefined>(
	menu: { keys: readonly K[]; initial: I },
	selected: K | null
): K | I {
	return selected !== null && menu.keys.includes(selected) ? selected : menu.initial;
}
