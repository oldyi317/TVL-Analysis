import { setsWon } from '#lib/match.js';
import type { MatchView } from '#lib/site.js';
import { shortDate, type SeasonVenue, type VenueModel } from '../model.svelte.js';

export type Point2D = { x: number; y: number };

export function matchSummary(match: MatchView): string {
	const date = shortDate(match.date);
	const matchup = `${match.home.short_name} 對 ${match.away.short_name}`;
	if (match.sets.length > 0) {
		const [h, a] = setsWon(match.sets);
		return `${date} ${matchup}（${h}:${a}）`;
	}
	if (match.start_time) {
		return `${date} ${match.start_time} ${matchup}`;
	}
	return `${date} ${matchup}`;
}

export function weekDatesText(matches: readonly MatchView[]): string {
	const dates = [...new Set(matches.map((m) => shortDate(m.date)))];
	if (dates.length <= 2) return dates.join('、');
	return `${dates[0]}–${dates[dates.length - 1]}`;
}

export function unmatchedForSelection(model: VenueModel): MatchView[] {
	if (model.selected === 'all') return model.unmatched;
	return model.unmatched.filter((m) => m.week === model.selected);
}

/**
 * 決定性推開重疊座標，保留原本幾何順序；只用來在放大框或子圖裡分開 2–5px 黏在一起的點。
 */
export function separatePoints<T extends { no: number; x: number; y: number }>(
	items: readonly T[],
	minDist: number,
	bounds: { minX: number; maxX: number; minY: number; maxY: number }
): (T & { px: number; py: number; shifted: boolean })[] {
	const pts = items.map((item) => ({ ...item, px: item.x, py: item.y }));
	for (let round = 0; round < 60; round++) {
		for (let i = 0; i < pts.length; i++) {
			for (let j = i + 1; j < pts.length; j++) {
				const a = pts[i];
				const b = pts[j];
				let dx = b.px - a.px;
				let dy = b.py - a.py;
				if (dx === 0 && dy === 0) {
					dx = 0.5;
					dy = 0.5;
				}
				const d = Math.hypot(dx, dy);
				if (d >= minDist) continue;
				const push = (minDist - d) / 2 / d;
				a.px -= dx * push;
				a.py -= dy * push;
				b.px += dx * push;
				b.py += dy * push;
			}
		}
		for (const p of pts) {
			p.px = Math.min(Math.max(p.px, bounds.minX), bounds.maxX);
			p.py = Math.min(Math.max(p.py, bounds.minY), bounds.maxY);
		}
	}
	return pts.map((p) => ({
		...p,
		shifted: Math.hypot(p.px - p.x, p.py - p.y) > 1.5
	}));
}

export function venueAriaLabel(venue: SeasonVenue, model: VenueModel): string {
	const state = model.stateOf(venue);
	const prefix = state === 'focus' ? '本週焦點場館：' : '';
	return `${prefix}${venue.name}，${venue.county}，共 ${venue.weeks.length} 週 ${venue.matches.length} 場`;
}
