import { describe, expect, it, vi } from 'vitest';
import {
	aboutLink,
	detailLink,
	listLinkOf,
	notificationsLink,
	recordsLink,
	seasonPagePaths,
	sectionLink,
	switchLink
} from '#lib/links.js';

const place = { season: '2025-26', group: 'men' } as const;
const home = '/[season]/[group]';
const matches = '/[season]/[group]/matches';
const game = '/[season]/[group]/matches/[game]';
const team = '/[season]/[group]/teams/[team]';
const player = '/[season]/[group]/players/[player]';
const records = '/records/[group]/[[kind=recordKind]]';

describe('sectionLink', () => {
	it.each([
		['home', '/2025-26/men/'],
		['matches', '/2025-26/men/matches/'],
		['standings', '/2025-26/men/standings/'],
		['teams', '/2025-26/men/teams/'],
		['players', '/2025-26/men/players/'],
		['leaders', '/2025-26/men/leaders/'],
		['records', '/records/men/'],
		['notifications', '/notifications/']
	] as const)('%s', (section, expected) => {
		expect(sectionLink(place, section)).toBe(expected);
	});

	it('賽事列表帶日期時落在該月份錨點', () => {
		expect(sectionLink(place, 'matches', { date: '2025-12-07' })).toBe('/2025-26/men/matches/#m-2025-12');
	});

	it('編碼賽季名', () => {
		expect(sectionLink({ ...place, season: 'a b' }, 'teams')).toBe('/a%20b/men/teams/');
	});
});

it('通知頁與關於本站連結不需要賽季與組別', () => {
	expect(notificationsLink).toBe('/notifications/');
	expect(aboutLink).toBe('/about/');
});

describe('detailLink', () => {
	it('單場、球隊與球員的詳情頁接受數字或字串 id', () => {
		expect(detailLink({ season: '2026-27', group: 'men' }, 'matches', '5')).toBe('/2026-27/men/matches/5/');
		expect(detailLink(place, 'teams', 3)).toBe('/2025-26/men/teams/3/');
		expect(detailLink({ season: '2026-27', group: 'women' }, 'players', '9')).toBe('/2026-27/women/players/9/');
	});

	it('編碼賽季名與 id', () => {
		expect(detailLink({ ...place, season: 'a b' }, 'matches', '1')).toBe('/a%20b/men/matches/1/');
		expect(detailLink(place, 'players', 'a/b')).toBe('/2025-26/men/players/a%2Fb/');
	});
});

describe('recordsLink', () => {
	it('預設頁省略種類，其餘帶上紀錄種類', () => {
		expect(recordsLink('men')).toBe('/records/men/');
		expect(recordsLink('women', 'match')).toBe('/records/women/match/');
		expect(recordsLink('men', 'cumulative')).toBe('/records/men/cumulative/');
	});
});

describe('listLinkOf', () => {
	it('詳情頁返回所屬列表，只有單場頁可帶月份錨點', () => {
		expect(listLinkOf(game, place, '2025-12-07')).toBe('/2025-26/men/matches/#m-2025-12');
		expect(listLinkOf(game, place)).toBe('/2025-26/men/matches/');
		expect(listLinkOf(team, place, '2025-12-07')).toBe('/2025-26/men/teams/');
		expect(listLinkOf(player, place)).toBe('/2025-26/men/players/');
	});

	it('非詳情頁、缺賽季、組別不合法時沒有返回連結', () => {
		expect(listLinkOf(matches, place)).toBeUndefined();
		expect(listLinkOf(team, { group: 'men' })).toBeUndefined();
		expect(listLinkOf(player, { ...place, group: 'unknown' })).toBeUndefined();
	});
});

describe('switchLink', () => {
	it.each([
		[home, '/2026-27/men/', '/2025-26/women/'],
		[matches, '/2026-27/men/matches/', '/2025-26/women/matches/'],
		[game, '/2026-27/men/matches/', '/2025-26/women/matches/']
	])('%s 切換賽季或組別', (route, seasonHref, groupHref) => {
		const params = route === game ? { ...place, game: '5' } : place;
		const exists = vi.fn();
		expect(switchLink(route, params, { season: '2026-27' }, exists)).toBe(seasonHref);
		expect(switchLink(route, params, { group: 'women' }, exists)).toBe(groupHref);
		expect(exists).not.toHaveBeenCalled();
	});

	it.each([
		[team, 'team', 'teams', '/2026-27/men/teams/7/', '/2026-27/men/teams/', '/2025-26/women/teams/'],
		[player, 'player', 'players', '/2026-27/men/players/7/', '/2026-27/men/players/', '/2025-26/women/players/']
	] as const)('%s 只在目標賽季也有此 id 時保留詳情頁', (route, param, kind, detailHref, seasonList, groupList) => {
		const params = { ...place, [param]: '7' };
		const change = { season: '2026-27' };
		const exists = vi.fn().mockReturnValueOnce(true).mockReturnValueOnce(false);
		expect(switchLink(route, params, change, exists)).toBe(detailHref);
		expect(switchLink(route, params, change, exists)).toBe(seasonList);
		expect(exists.mock.calls).toEqual([
			[{ ...place, ...change }, kind, '7'],
			[{ ...place, ...change }, kind, '7']
		]);
		exists.mockClear();
		expect(switchLink(route, params, { group: 'women' }, exists)).toBe(groupList);
		expect(exists).not.toHaveBeenCalled();
	});

	it('歷史紀錄頁換組別保留種類，沒有賽季可以切換', () => {
		const exists = vi.fn();
		const change = { group: 'women' } as const;
		expect(switchLink(records, { group: 'men' }, change, exists)).toBe('/records/women/');
		expect(switchLink(records, { group: 'men', kind: 'match' }, change, exists)).toBe('/records/women/match/');
		expect(switchLink(records, { group: 'men' }, { season: '2026-27' }, exists)).toBeUndefined();
	});

	it('通知頁沒有賽季或組別可以切換', () => {
		expect(switchLink('/notifications', {}, { group: 'women' }, vi.fn())).toBeUndefined();
		expect(switchLink('/notifications', {}, { season: '2026-27' }, vi.fn())).toBeUndefined();
	});

	it('關於本站沒有賽季或組別可以切換', () => {
		expect(switchLink('/about', {}, { group: 'women' }, vi.fn())).toBeUndefined();
		expect(switchLink('/about', {}, { season: '2026-27' }, vi.fn())).toBeUndefined();
	});

	it('切換後編碼目標賽季名', () => {
		expect(switchLink(home, place, { season: 'a b' }, vi.fn())).toBe('/a%20b/men/');
	});
});

describe('seasonPagePaths', () => {
	const matches = [
		{ season: '2026-27', group: 'men', game: '5' },
		{ season: '2025-26', group: 'men', game: '6' }
	] as const;
	const players = [
		{ season: '2026-27', group: 'women', player: '9' },
		{ season: '2025-26', group: 'men', player: '8' }
	] as const;

	it('只回該賽季的單場頁與球員頁', () => {
		expect(seasonPagePaths('2026-27', matches, players)).toEqual([
			'/2026-27/men/matches/5/',
			'/2026-27/women/players/9/'
		]);
	});

	it('賽季名含空白時編碼', () => {
		expect(seasonPagePaths('a b', [{ season: 'a b', group: 'men', game: '1' }], [])).toEqual(['/a%20b/men/matches/1/']);
	});
});
