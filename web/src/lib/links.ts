// 站內連結統一在這裡產生，路徑參數一律編碼，路徑一律補結尾斜線。
// 這次只將既有規則收在一處，網址結構相同，因此沒有另寫 ADR。
import { resolve } from '$app/paths';
import { detailListOf, sectionOf, type ListSection, type Section } from '#lib/nav.js';
import type { RecordKindInfo } from '#lib/records.js';
import type { Group } from '#lib/site.js';

type Place = { season: string; group: Group };
type Params = Partial<Record<string, string>>;
type RecordKind = Exclude<RecordKindInfo['path'], ''>;

export const notificationsLink = `${resolve('/notifications')}/`;

function placeParams(place: Place) {
	return { season: encodeURIComponent(place.season), group: encodeURIComponent(place.group) };
}

function validGroup(group: string | undefined): group is Group {
	return group === 'men' || group === 'women';
}

export function sectionLink(place: Place, section: Section, opts?: { month?: string }): string {
	const params = placeParams(place);
	switch (section) {
		case 'home':
			return `${resolve('/[season]/[group]', params)}/`;
		case 'matches': {
			const href = `${resolve('/[season]/[group]/matches', params)}/`;
			return opts?.month ? `${href}#m-${opts.month}` : href;
		}
		case 'standings':
			return `${resolve('/[season]/[group]/standings', params)}/`;
		case 'teams':
			return `${resolve('/[season]/[group]/teams', params)}/`;
		case 'players':
			return `${resolve('/[season]/[group]/players', params)}/`;
		case 'leaders':
			return `${resolve('/[season]/[group]/leaders', params)}/`;
		case 'records':
			return recordsLink(place.group);
		case 'notifications':
			return notificationsLink;
	}
}

export function detailLink(place: Place, kind: ListSection, id: number | string): string {
	const params = placeParams(place);
	const value = encodeURIComponent(id);
	switch (kind) {
		case 'matches':
			return `${resolve('/[season]/[group]/matches/[game]', { ...params, game: value })}/`;
		case 'teams':
			return `${resolve('/[season]/[group]/teams/[team]', { ...params, team: value })}/`;
		case 'players':
			return `${resolve('/[season]/[group]/players/[player]', { ...params, player: value })}/`;
	}
}

export function recordsLink(group: Group, kind?: RecordKind): string {
	return `${resolve('/records/[group]/[[kind=recordKind]]', {
		group: encodeURIComponent(group),
		kind: kind && (encodeURIComponent(kind) as RecordKind)
	})}/`;
}

export function listLinkOf(routeId: string | null, params: Params, date?: string): string | undefined {
	const section = detailListOf(routeId);
	const { season, group } = params;
	if (!section || !season || !validGroup(group)) return undefined;
	return sectionLink({ season, group }, section, { month: date?.slice(0, 7) });
}

export function switchLink(
	routeId: string | null,
	params: Params,
	change: { season: string } | { group: Group },
	exists: (place: Place, kind: 'teams' | 'players', id: string) => boolean
): string | undefined {
	if (!params['season' in change ? 'season' : 'group']) return undefined;
	const section = sectionOf(routeId);
	if (!section) return undefined;
	if (section === 'records' && 'group' in change) {
		const { kind } = params;
		if (kind !== undefined && kind !== 'cumulative' && kind !== 'match') return undefined;
		return recordsLink(change.group, kind);
	}

	const season = 'season' in change ? change.season : params.season;
	const group = 'group' in change ? change.group : params.group;
	if (!season || !validGroup(group)) return undefined;
	const place = { season, group };
	const detail = detailListOf(routeId);
	if ('season' in change && (detail === 'teams' || detail === 'players')) {
		const id = detail === 'teams' ? params.team : params.player;
		if (id && exists(place, detail, id)) return detailLink(place, detail, id);
	}
	return sectionLink(place, section);
}
