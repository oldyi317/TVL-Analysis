import type { VenueEntry } from '#lib/data/types.js';
import { setsWon } from '#lib/match.js';

export const UNKNOWN_VENUE = '場館未定';

export type WeekSelection = number | 'all';

export type VenueWeekMatch = {
	game_id: number;
	date: string;
	weekday: string;
	start_time?: string | null;
	venue: string | null;
	stage: string | null;
	week: number | null;
	home: { name: string; short_name: string };
	away: { name: string; short_name: string };
	sets: readonly [number, number][];
};

export type VenueWeeksInput<M extends VenueWeekMatch = VenueWeekMatch> = {
	matches: readonly M[];
	venues: readonly VenueEntry[];
	today: string;
	selected?: WeekSelection | null;
	expanded?: boolean;
	pickedVenue?: string | null;
	pickedCluster?: readonly string[] | null;
	frame?: MapFrame | null;
};

/** 輪廓成品的畫布與投影參數（`taiwanOutline.json` 的 width、height、projection） */
export type MapFrame = {
	width: number;
	height: number;
	projection: { k: number; x0: number; y0: number; scale: number };
};

export type MapDot = {
	key: string;
	kind: 'venue' | 'cluster';
	venueNames: string[];
	/** 圓心在地圖上的位置，0 到 1，分別相對於地圖的寬與高 */
	x: number;
	y: number;
	state: 'selected' | 'normal' | 'dimmed';
	label: string | null;
	ariaLabel: string;
};

export type MapDotsInput = {
	venues: readonly VenueEntry[];
	frame: MapFrame;
	/** null：選的是「整季」；空陣列：選了某一週但那一週的館畫不出來 */
	selectedNames: readonly string[] | null;
	zoom: number;
};

/** 鏡頭：畫面中央對著地圖上的哪一點（0 到 1，相對於地圖的寬與高），以及拉近幾倍 */
export type MapCamera = { x: number; y: number; zoom: number };

export type WeekRow = {
	week: number;
	label: string;
	venueLabel: string;
	county: string | null;
	datesText: string;
	isFocus: boolean;
	isSelected: boolean;
	matchedVenueNames: string[];
	unmatchedVenues: string[];
	hasMissingVenue: boolean;
};

export type VenueWeekGroup<M extends VenueWeekMatch = VenueWeekMatch> = {
	week: number | null;
	label: string;
	datesText: string;
	matchCount: number;
	matches: M[];
};

export type SeasonVenueGroup<M extends VenueWeekMatch = VenueWeekMatch> = {
	venue: VenueEntry;
	mapUrl: string;
	weeks: VenueWeekGroup<M>[];
	matchCount: number;
};

export type OtherVenueGroup<M extends VenueWeekMatch = VenueWeekMatch> = {
	kind: 'unmatched' | 'missing';
	name: string;
	weeks: VenueWeekGroup<M>[];
	matchCount: number;
};

export type UnmappedWeekDetail<M extends VenueWeekMatch = VenueWeekMatch> = {
	kind: 'unmatched' | 'missing';
	name: string;
	week: number;
	label: string;
	datesText: string;
	matches: M[];
};

export type VenueDetail<M extends VenueWeekMatch = VenueWeekMatch> =
	| { kind: 'cluster'; venues: SeasonVenueGroup<M>[] }
	| { kind: 'picked'; venue: SeasonVenueGroup<M> }
	| { kind: 'prompt' }
	| { kind: 'week'; week: number; venues: SeasonVenueGroup<M>[]; unmapped: UnmappedWeekDetail<M>[] }
	| { kind: 'unmapped'; week: number; items: UnmappedWeekDetail<M>[] };

export type VenueWeeksView<M extends VenueWeekMatch = VenueWeekMatch> = {
	visible: boolean;
	focusWeek: number | null;
	defaultSelection: WeekSelection;
	selected: WeekSelection;
	showReturnToFocus: boolean;
	allWeeks: WeekRow[];
	visibleWeeks: WeekRow[];
	totalWeeks: number;
	canExpand: boolean;
	expanded: boolean;
	venueGroups: SeasonVenueGroup<M>[];
	otherGroups: OtherVenueGroup<M>[];
	detail: VenueDetail<M>;
	dots: MapDot[];
	camera: MapCamera;
};

/** 兩個館的圓心距離小於地圖寬度的這個比例就合成一顆 */
export const CLUSTER_THRESHOLD = 0.12;
/** 鏡頭最多拉近幾倍 */
const MAX_ZOOM = 1.7;
/** 拉近後所選的館要落在畫面中央的這個比例以內 */
const ZOOM_SPAN = 0.65;
const WHOLE_ISLAND: MapCamera = { x: 0.5, y: 0.5, zoom: 1 };

const VISIBLE_WINDOW_SIZE = 3;
const EXPANDABLE_MIN_WEEKS = 4;

export function venueMapUrl(venue: Pick<VenueEntry, 'lat' | 'lon'>): string {
	return `https://www.google.com/maps/search/?api=1&query=${venue.lat},${venue.lon}`;
}

function formatMonthDay(isoDate: string): string {
	const [, month, day] = isoDate.split('-').map(Number);
	return `${month}/${day}`;
}

export function formatVenueMatch(
	match: Pick<VenueWeekMatch, 'date' | 'start_time' | 'home' | 'away' | 'sets'>
): string {
	const md = formatMonthDay(match.date);
	const matchup = `${match.home.short_name} 對 ${match.away.short_name}`;
	if (match.sets.length > 0) {
		const [h, a] = setsWon(match.sets);
		return `${md} ${matchup}（${h}:${a}）`;
	}
	return match.start_time ? `${md} ${match.start_time} ${matchup}` : `${md} ${matchup}`;
}

type VenueKind =
	| { kind: 'missing' }
	| { kind: 'matched'; venue: VenueEntry }
	| { kind: 'unmatched'; name: string };

function classifyVenue(
	venue: string | null,
	venueByName: ReadonlyMap<string, VenueEntry>
): VenueKind {
	if (venue === null || venue === '' || venue === UNKNOWN_VENUE) return { kind: 'missing' };
	const entry = venueByName.get(venue);
	return entry ? { kind: 'matched', venue: entry } : { kind: 'unmatched', name: venue };
}

function pushBucket<K, V>(map: Map<K, V[]>, key: K, value: V): void {
	const list = map.get(key);
	if (list) list.push(value);
	else map.set(key, [value]);
}

function compareMatches(a: VenueWeekMatch, b: VenueWeekMatch): number {
	if (a.date !== b.date) return a.date < b.date ? -1 : 1;
	const ta = a.start_time ?? '';
	const tb = b.start_time ?? '';
	if (ta !== tb) return ta < tb ? -1 : 1;
	return a.game_id - b.game_id;
}

function formatWeekLabel(week: number | null): string {
	return week === null ? '未定週次' : `第 ${week} 週`;
}

function formatDatesText(dates: readonly string[]): string {
	const sorted = [...new Set(dates)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
	if (sorted.length === 0) return '';
	if (sorted.length === 1) return formatMonthDay(sorted[0]);
	if (sorted.length === 2) return `${formatMonthDay(sorted[0])}、${formatMonthDay(sorted[1])}`;
	return `${formatMonthDay(sorted[0])}–${formatMonthDay(sorted[sorted.length - 1])}`;
}

function findFocusWeek(matches: readonly VenueWeekMatch[], today: string): number | null {
	let bestDate: string | null = null;
	let bestWeek: number | null = null;
	for (const m of matches) {
		if (m.week === null || m.date < today) continue;
		if (bestDate === null || m.date < bestDate || (m.date === bestDate && m.week < bestWeek!)) {
			bestDate = m.date;
			bestWeek = m.week;
		}
	}
	return bestWeek;
}

function resolveSelection(
	requested: WeekSelection | null | undefined,
	availableWeeks: ReadonlySet<number>,
	defaultSelection: WeekSelection
): WeekSelection {
	if (requested === 'all') return 'all';
	if (typeof requested === 'number' && availableWeeks.has(requested)) return requested;
	return defaultSelection;
}

function groupVenueWeeks<M extends VenueWeekMatch>(matches: readonly M[]): VenueWeekGroup<M>[] {
	const byWeek = new Map<number | null, M[]>();
	for (const m of matches) {
		pushBucket(byWeek, m.week, m);
	}
	const keys = [...byWeek.keys()].sort((a, b) => {
		if (a === null) return 1;
		if (b === null) return -1;
		return a - b;
	});
	return keys.map((week) => {
		const list = byWeek.get(week)!;
		return {
			week,
			label: formatWeekLabel(week),
			datesText: formatDatesText(list.map((m) => m.date)),
			matchCount: list.length,
			matches: list
		};
	});
}

function partitionByVenue<M extends VenueWeekMatch>(
	sortedMatches: readonly M[],
	venueByName: ReadonlyMap<string, VenueEntry>
): { venueGroups: SeasonVenueGroup<M>[]; otherGroups: OtherVenueGroup<M>[] } {
	const matchedBuckets = new Map<string, { venue: VenueEntry; matches: M[] }>();
	const unmatchedBuckets = new Map<string, M[]>();
	const missingMatches: M[] = [];

	for (const m of sortedMatches) {
		const kind = classifyVenue(m.venue, venueByName);
		if (kind.kind === 'missing') {
			missingMatches.push(m);
		} else if (kind.kind === 'matched') {
			const bucket = matchedBuckets.get(kind.venue.name);
			if (bucket) bucket.matches.push(m);
			else matchedBuckets.set(kind.venue.name, { venue: kind.venue, matches: [m] });
		} else {
			pushBucket(unmatchedBuckets, kind.name, m);
		}
	}

	const venueGroups: SeasonVenueGroup<M>[] = [...matchedBuckets.values()].map(({ venue, matches }) => ({
		venue,
		mapUrl: venueMapUrl(venue),
		weeks: groupVenueWeeks(matches),
		matchCount: matches.length
	}));

	const otherGroups: OtherVenueGroup<M>[] = [...unmatchedBuckets.entries()].map(([name, matches]) => ({
		kind: 'unmatched',
		name,
		weeks: groupVenueWeeks(matches),
		matchCount: matches.length
	}));
	if (missingMatches.length > 0) {
		otherGroups.push({
			kind: 'missing',
			name: UNKNOWN_VENUE,
			weeks: groupVenueWeeks(missingMatches),
			matchCount: missingMatches.length
		});
	}

	return { venueGroups, otherGroups };
}

function buildWeekRows<M extends VenueWeekMatch>(
	matchesByWeek: ReadonlyMap<number, M[]>,
	venueByName: ReadonlyMap<string, VenueEntry>,
	focusWeek: number | null,
	selected: WeekSelection
): WeekRow[] {
	const weeks = [...matchesByWeek.keys()].sort((a, b) => a - b);
	return weeks.map((week) => {
		const list = matchesByWeek.get(week)!;
		const matchedVenues: VenueEntry[] = [];
		const seenMatched = new Set<string>();
		const unmatchedVenues: string[] = [];
		const seenUnmatched = new Set<string>();
		let hasMissingVenue = false;

		for (const m of list) {
			const kind = classifyVenue(m.venue, venueByName);
			if (kind.kind === 'missing') {
				hasMissingVenue = true;
			} else if (kind.kind === 'matched') {
				if (!seenMatched.has(kind.venue.name)) {
					seenMatched.add(kind.venue.name);
					matchedVenues.push(kind.venue);
				}
			} else if (!seenUnmatched.has(kind.name)) {
				seenUnmatched.add(kind.name);
				unmatchedVenues.push(kind.name);
			}
		}

		const counties = [...new Set(matchedVenues.map((v) => v.county))];
		const venueLabel =
			matchedVenues.length > 0
				? [...matchedVenues.map((v) => v.short_name), ...unmatchedVenues].join('、')
				: unmatchedVenues.length > 0
					? unmatchedVenues.join('、')
					: UNKNOWN_VENUE;

		return {
			week,
			label: formatWeekLabel(week),
			venueLabel,
			county: counties.length > 0 ? counties.join('、') : null,
			datesText: formatDatesText(list.map((m) => m.date)),
			isFocus: week === focusWeek,
			isSelected: selected === week,
			matchedVenueNames: matchedVenues.map((v) => v.name),
			unmatchedVenues,
			hasMissingVenue
		};
	});
}

function sliceVisibleWeeks(
	allWeeks: readonly WeekRow[],
	selected: WeekSelection,
	focusWeek: number | null,
	expanded: boolean
): WeekRow[] {
	const total = allWeeks.length;
	if (expanded || total < EXPANDABLE_MIN_WEEKS) return [...allWeeks];
	const anchor = selected === 'all' ? focusWeek : selected;
	const idx = anchor === null ? -1 : allWeeks.findIndex((r) => r.week === anchor);
	const start =
		idx === -1 ? 0 : Math.max(0, Math.min(idx - 1, total - VISIBLE_WINDOW_SIZE));
	return allWeeks.slice(start, start + VISIBLE_WINDOW_SIZE);
}

function buildUnmappedWeekDetails<M extends VenueWeekMatch>(
	weekMatches: readonly M[],
	venueByName: ReadonlyMap<string, VenueEntry>,
	week: number
): UnmappedWeekDetail<M>[] {
	const unmatchedBuckets = new Map<string, M[]>();
	const missingMatches: M[] = [];
	for (const m of weekMatches) {
		const kind = classifyVenue(m.venue, venueByName);
		if (kind.kind === 'missing') missingMatches.push(m);
		else if (kind.kind === 'unmatched') pushBucket(unmatchedBuckets, kind.name, m);
	}

	const label = formatWeekLabel(week);
	const toDetail = (
		kind: 'unmatched' | 'missing',
		name: string,
		matches: M[]
	): UnmappedWeekDetail<M> => ({
		kind,
		name,
		week,
		label,
		datesText: formatDatesText(matches.map((m) => m.date)),
		matches
	});

	const items = [...unmatchedBuckets.entries()].map(([name, matches]) =>
		toDetail('unmatched', name, matches)
	);
	if (missingMatches.length > 0) {
		items.push(toDetail('missing', UNKNOWN_VENUE, missingMatches));
	}
	return items;
}

function buildDetail<M extends VenueWeekMatch>(
	pickedCluster: readonly string[] | null,
	pickedVenue: string | null,
	selected: WeekSelection,
	venueGroupByName: ReadonlyMap<string, SeasonVenueGroup<M>>,
	weekRowByNumber: ReadonlyMap<number, WeekRow>,
	matchesByWeek: ReadonlyMap<number, M[]>,
	venueByName: ReadonlyMap<string, VenueEntry>
): VenueDetail<M> {
	const cluster = (pickedCluster ?? []).flatMap((name) => venueGroupByName.get(name) ?? []);
	if (cluster.length > 0) return { kind: 'cluster', venues: cluster };
	if (pickedVenue) {
		const picked = venueGroupByName.get(pickedVenue);
		if (picked) return { kind: 'picked', venue: picked };
	}
	if (selected === 'all') return { kind: 'prompt' };

	const row = weekRowByNumber.get(selected)!;
	const venues = row.matchedVenueNames.map((name) => venueGroupByName.get(name)!);
	const unmapped = buildUnmappedWeekDetails(matchesByWeek.get(selected)!, venueByName, selected);
	if (venues.length > 0) {
		return { kind: 'week', week: selected, venues, unmapped };
	}
	return { kind: 'unmapped', week: selected, items: unmapped };
}

function placeVenue(venue: VenueEntry, frame: MapFrame): { x: number; y: number } {
	const { k, x0, y0, scale } = frame.projection;
	return {
		x: ((venue.lon * k - x0) * scale) / frame.width,
		y: ((y0 - venue.lat) * scale) / frame.height
	};
}

/** 鏡頭要對著哪裡：所選的館的正中間，拉近到它們都還在畫面中央；沒有所選的館時看整座島 */
export function buildMapCamera(input: Omit<MapDotsInput, 'zoom'>): MapCamera {
	const { venues, frame, selectedNames } = input;
	const points = venues
		.filter((v) => selectedNames?.includes(v.name))
		.map((v) => placeVenue(v, frame));
	if (points.length === 0) return WHOLE_ISLAND;
	const xs = points.map((p) => p.x);
	const ys = points.map((p) => p.y);
	const spanX = Math.max(...xs) - Math.min(...xs);
	const spanY = Math.max(...ys) - Math.min(...ys);
	return {
		x: Math.min(...xs) + spanX / 2,
		y: Math.min(...ys) + spanY / 2,
		zoom: Math.max(1, Math.min(MAX_ZOOM, ZOOM_SPAN / spanX, ZOOM_SPAN / spanY))
	};
}

/** 把各館算成地圖上的圓點，相近的合成一顆；距離照拉近 `zoom` 倍之後的樣子算 */
export function buildMapDots(input: MapDotsInput): MapDot[] {
	const { venues, frame, selectedNames, zoom } = input;
	const placed = venues.map((venue, index) => ({
		index,
		name: venue.name,
		shortName: venue.short_name,
		...placeVenue(venue, frame)
	}));
	type Placed = (typeof placed)[number];
	const near = (a: Placed, b: Placed) => 
		(Math.hypot((a.x - b.x) * frame.width, (a.y - b.y) * frame.height) / frame.width) *
			zoom <
		CLUSTER_THRESHOLD;

	const isSelected = (p: Placed) => selectedNames?.includes(p.name) ?? false;

	let groups: Placed[][] = placed.filter(isSelected).map((p) => [p]);
	for (const p of placed.filter((q) => !isSelected(q))) {
		const joined = groups.filter((g) => g.some((q) => !isSelected(q) && near(p, q)));
		const merged = [...joined.flat(), p].sort((a, b) => a.index - b.index);
		groups = [...groups.filter((g) => !joined.includes(g)), merged];
	}

	return groups
		.sort((a, b) => a[0].index - b[0].index)
		.map((members): MapDot => {
		const venueNames = members.map((m) => m.name);
		return {
			key: venueNames.join('|'),
			kind: members.length > 1 ? 'cluster' : 'venue',
			venueNames,
			x: members.reduce((sum, m) => sum + m.x, 0) / members.length,
			y: members.reduce((sum, m) => sum + m.y, 0) / members.length,
			state: isSelected(members[0])
				? 'selected'
				: selectedNames === null
					? 'normal'
					: 'dimmed',
			label: isSelected(members[0]) ? members[0].shortName : null,
			ariaLabel:
				members.length > 1
					? `${members.length} 個場館：${venueNames.join('、')}`
					: venueNames[0]
		};
	});
}

/** 整理單一組別單一賽季的場館週次清單、各館賽事與資訊區塊狀態 */
export function buildVenueWeeks<M extends VenueWeekMatch = VenueWeekMatch>(
	input: VenueWeeksInput<M>
): VenueWeeksView<M> {
	const sortedMatches = [...input.matches].sort(compareMatches);
	// 認館採嚴格全等比對，由匯出期對回正式場館名稱後才匹配場館表
	const venueByName = new Map(input.venues.map((v) => [v.name, v]));

	const matchesByWeek = new Map<number, M[]>();
	for (const m of sortedMatches) {
		if (m.week === null) continue;
		pushBucket(matchesByWeek, m.week, m);
	}

	const focusWeek = findFocusWeek(sortedMatches, input.today);
	const defaultSelection: WeekSelection = focusWeek ?? 'all';
	const selected = resolveSelection(
		input.selected,
		new Set(matchesByWeek.keys()),
		defaultSelection
	);
	const expanded = input.expanded ?? false;

	const allWeeks = buildWeekRows(matchesByWeek, venueByName, focusWeek, selected);
	const visibleWeeks = sliceVisibleWeeks(allWeeks, selected, focusWeek, expanded);
	const { venueGroups, otherGroups } = partitionByVenue(sortedMatches, venueByName);

	const venueGroupByName = new Map(venueGroups.map((g) => [g.venue.name, g]));
	const weekRowByNumber = new Map(allWeeks.map((r) => [r.week, r]));
	const detail = buildDetail(
		input.pickedCluster ?? null,
		input.pickedVenue ?? null,
		selected,
		venueGroupByName,
		weekRowByNumber,
		matchesByWeek,
		venueByName
	);

	const mapInput = input.frame && {
		venues: venueGroups.map((g) => g.venue),
		frame: input.frame,
		selectedNames: selected === 'all' ? null : weekRowByNumber.get(selected)!.matchedVenueNames
	};
	const camera = mapInput ? buildMapCamera(mapInput) : WHOLE_ISLAND;

	return {
		visible: venueGroups.length > 0,
		focusWeek,
		defaultSelection,
		selected,
		showReturnToFocus: focusWeek !== null && selected !== focusWeek,
		allWeeks,
		visibleWeeks,
		totalWeeks: allWeeks.length,
		canExpand: allWeeks.length >= EXPANDABLE_MIN_WEEKS,
		expanded,
		venueGroups,
		otherGroups,
		detail,
		dots: mapInput ? buildMapDots({ ...mapInput, zoom: camera.zoom }) : [],
		camera
	};
}
