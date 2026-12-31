import type { DotState, SeasonVenue, VenueModel } from '../model.svelte.js';
import { venueAriaLabel } from '../agy/helpers.js';

export type MapDot = { key: string; x: number; y: number; state: DotState; venues: SeasonVenue[] };
export type Place = (v: SeasonVenue) => { x: number; y: number };
export type Picking = {
	clusterNos: number[];
	no: number | null;
	detailNo: number | null;
	pick: (dot: MapDot) => void;
};

function clusterPool(venues: readonly SeasonVenue[], state: DotState, place: Place, gap: number): MapDot[] {
	const out: { pts: { v: SeasonVenue; x: number; y: number }[]; x: number; y: number }[] = [];
	for (const v of venues) {
		const p = place(v);
		const near = out.find((c) => c.pts.some((m) => Math.hypot(m.x - p.x, m.y - p.y) < gap));
		if (near) {
			near.pts.push({ v, x: p.x, y: p.y });
			near.x = near.pts.reduce((s, m) => s + m.x, 0) / near.pts.length;
			near.y = near.pts.reduce((s, m) => s + m.y, 0) / near.pts.length;
		} else {
			out.push({ pts: [{ v, x: p.x, y: p.y }], x: p.x, y: p.y });
		}
	}
	return out.map((c) => ({
		key: `${state}-${c.pts.map((m) => m.v.no).join('-')}`,
		x: c.x,
		y: c.y,
		state,
		venues: c.pts.map((m) => m.v)
	}));
}

export function mapDots(model: VenueModel, place: Place, gap: number): MapDot[] {
	if (model.selected === 'all') return clusterPool(model.venues, 'normal', place, gap);
	const focus = model.venues.filter((v) => model.stateOf(v) === 'focus');
	const dim = model.venues.filter((v) => model.stateOf(v) !== 'focus');
	return [
		...clusterPool(dim, 'dim', place, gap),
		...focus.map((v): MapDot => ({ key: `focus-${v.no}`, ...place(v), state: 'focus', venues: [v] }))
	];
}

export function dotAriaLabel(dot: MapDot, model: VenueModel): string {
	if (dot.venues.length === 1) return venueAriaLabel(dot.venues[0], model);
	return `${dot.venues.length} 個場館：${dot.venues.map((v) => v.name).join('、')}`;
}
