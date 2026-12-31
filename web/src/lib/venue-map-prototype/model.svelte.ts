// 拋棄式原型（issue #470）
import { goto } from '$app/navigation';
import { page } from '$app/state';
import { formatTaipeiDate } from '#lib/datetime.js';
import { matchesFor, type Group, type MatchView } from '#lib/site.js';
import outline300 from './outline-300.json';
import outline600 from './outline-600.json';
import outline1200 from './outline-1200.json';
import venueList from './venues.json';

export type Venue = (typeof venueList)[number];
export type Outline = typeof outline600;
export type SeasonVenue = Venue & {
	x: number;
	y: number;
	matches: MatchView[];
	weeks: number[];
	mapUrl: string;
};
export type Selected = number | 'all';
export type DotState = 'focus' | 'normal' | 'dim';

export const OUTLINES: Record<string, Outline> = {
	'300': outline300,
	'600': outline600,
	'1200': outline1200
};
// D–I 是第二輪（Codex、agy），名稱與位置在 round2-registry.ts
export const VARIANTS = {
	A: '獨立一格、圖為主',
	B: '圖文並排、清單為主',
	C: '併進下一場賽事',
	D: '',
	E: '',
	F: '',
	G: '',
	H: '',
	I: ''
};
export type Variant = keyof typeof VARIANTS;

const unique = <T>(values: T[]) => [...new Set(values)];

export function shortDate(date: string): string {
	const [, m, d] = date.split('-');
	return `${Number(m)}/${Number(d)}`;
}

export function createVenueModel(input: () => { cupId: number; group: Group }) {
	let ready = $state(false);
	$effect(() => {
		ready = true;
	});

	const query = (key: string) => (ready ? page.url.searchParams.get(key) : null);
	const variant = $derived((query('variant') ?? 'A') as Variant);
	const simplify = $derived(OUTLINES[query('simplify') ?? ''] ? query('simplify')! : '600');
	const border = $derived(query('border') ?? '1');
	const wklabel = $derived(query('wklabel') ?? '1');
	const empty = $derived(query('empty') === '1');
	const todayParam = $derived(query('today') ?? '');
	const today = $derived(
		/^\d{4}-\d{2}-\d{2}$/.test(todayParam) ? todayParam : formatTaipeiDate(new Date())
	);
	const outline = $derived(OUTLINES[simplify]);

	const matches = $derived(
		[...matchesFor(input().cupId, input().group)].sort((a, b) => a.date.localeCompare(b.date))
	);
	const weeks = $derived(
		unique(matches.flatMap((m) => (m.week === null ? [] : [m.week]))).sort((a, b) => a - b)
	);
	const focusWeek = $derived(matches.find((m) => m.date >= today)?.week ?? null);
	// 切換週次只記在記憶體；焦點週變了才回到預設
	let selected: Selected = $derived(focusWeek ?? 'all');

	const venues = $derived.by(() => {
		if (empty) return [];
		const p = outline.projection;
		return venueList.flatMap((venue): SeasonVenue[] => {
			const played = matches.filter((m) => venue.aliases.includes(m.venue));
			if (!played.length) return [];
			return [
				{
					...venue,
					x: (venue.lon * p.k - p.xmin) * p.scale + p.pad,
					y: (p.ymax - venue.lat) * p.scale + p.pad,
					matches: played,
					weeks: unique(played.flatMap((m) => (m.week === null ? [] : [m.week]))),
					mapUrl: `https://www.google.com/maps/search/?api=1&query=${venue.lat},${venue.lon}`
				}
			];
		});
	});
	const unmatched = $derived(
		empty ? [] : matches.filter((m) => !venueList.some((v) => v.aliases.includes(m.venue)))
	);

	function weekLabel(week: number): string {
		const inWeek = matches.filter((m) => m.week === week);
		const base = `第 ${week} 週`;
		if (wklabel === '2') {
			return `${base} ${unique(inWeek.flatMap((m) => m.stage ?? [])).join('、')}`;
		}
		if (wklabel === '3') {
			const first = shortDate(inWeek[0].date);
			const last = shortDate(inWeek[inWeek.length - 1].date);
			if (first === last) return `${base} ${first}`;
			const [fm] = first.split('/');
			const [lm, ld] = last.split('/');
			return `${base} ${first}–${fm === lm ? ld : last}`;
		}
		return base;
	}

	function stateOf(venue: SeasonVenue): DotState {
		if (selected === 'all') return 'normal';
		return venue.weeks.includes(selected) ? 'focus' : 'dim';
	}

	function setParam(key: string, value: string) {
		const url = new URL(page.url.href);
		if (value) url.searchParams.set(key, value);
		else url.searchParams.delete(key);
		goto(url, { replace: true, reset: false });
	}

	return {
		get ready() {
			return ready;
		},
		get variant() {
			return Object.hasOwn(VARIANTS, variant) ? variant : 'A';
		},
		get simplify() {
			return simplify;
		},
		get border() {
			return border;
		},
		get wklabel() {
			return wklabel;
		},
		get empty() {
			return empty;
		},
		get today() {
			return today;
		},
		get todayParam() {
			return todayParam;
		},
		get outline() {
			return outline;
		},
		get matches() {
			return matches;
		},
		get weeks() {
			return weeks;
		},
		get focusWeek() {
			return focusWeek;
		},
		get selected() {
			return selected;
		},
		set selected(value: Selected) {
			selected = value;
		},
		get venues() {
			return venues;
		},
		get unmatched() {
			return unmatched;
		},
		weekLabel,
		stateOf,
		setParam
	};
}

export type VenueModel = ReturnType<typeof createVenueModel>;

// 圖在 width×height 的框裡置中等比縮放（與 svg 的 preserveAspectRatio 預設一致）
export function fit(outline: Outline, width: number, height: number) {
	const { width: vw, height: vh } = outline.projection;
	const scale = Math.min(width / vw, height / vh);
	const ox = (width - vw * scale) / 2;
	const oy = (height - vh * scale) / 2;
	return (p: { x: number; y: number }) => ({ x: ox + p.x * scale, y: oy + p.y * scale });
}
