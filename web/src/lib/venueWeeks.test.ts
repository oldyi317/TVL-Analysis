import { describe, expect, it } from 'vitest';
import type { VenueEntry } from '#lib/data/types.js';
import type { MatchView } from '#lib/site.js';
import {
	UNKNOWN_VENUE,
	buildMapCamera,
	buildMapDots,
	buildVenueWeeks,
	formatVenueMatch,
	venueMapUrl,
	type VenueWeekMatch,
	type WeekSelection
} from './venueWeeks.js';
import outline from '#lib/taiwanOutline.json';

const TAIPEI: VenueEntry = {
	name: '臺北體育館',
	short_name: '台北館',
	county: '臺北市',
	lat: 25.0518,
	lon: 121.5512
};

const XINZHUANG: VenueEntry = {
	name: '新北市立新莊體育館',
	short_name: '新莊館',
	county: '新北市',
	lat: 25.0413,
	lon: 121.4487
};

const TAICHUNG: VenueEntry = {
	name: '國立臺灣體育運動大學體育館',
	short_name: '臺體大',
	county: '臺中市',
	lat: 24.1492,
	lon: 120.6881
};

const KAOHSIUNG: VenueEntry = {
	name: '鳳山體育館',
	short_name: '鳳山館',
	county: '高雄市',
	lat: 22.6219,
	lon: 120.3547
};

const ALL_VENUES: readonly VenueEntry[] = [TAIPEI, XINZHUANG, TAICHUNG, KAOHSIUNG];

let nextId = 1;
function makeMatch(overrides: Partial<VenueWeekMatch> = {}): VenueWeekMatch {
	return {
		game_id: nextId++,
		date: '2026-01-10',
		weekday: '六',
		start_time: '15:00',
		venue: TAIPEI.name,
		stage: '例行賽',
		week: 1,
		home: { name: '屏東台電', short_name: '台電' },
		away: { name: '臺北鯨華', short_name: '鯨華' },
		sets: [],
		...overrides
	};
}

describe('型別相容性', () => {
	it('MatchView 可直接傳入 buildVenueWeeks 並保留泛型的額外欄位', () => {
		const viewMatches = [] as unknown as MatchView[];
		const result = buildVenueWeeks({
			matches: viewMatches,
			venues: ALL_VENUES,
			today: '2026-01-01'
		});
		expect(result.visible).toBe(false);
	});
});

describe('焦點週與預設選取', () => {
	it('今天正好是比賽日時，焦點週為當天的比賽週', () => {
		const matches = [
			makeMatch({ date: '2026-01-03', week: 1 }),
			makeMatch({ date: '2026-01-10', week: 2 }),
			makeMatch({ date: '2026-01-17', week: 3 })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-10' });
		expect(res.focusWeek).toBe(2);
		expect(res.defaultSelection).toBe(2);
		expect(res.selected).toBe(2);
		expect(res.showReturnToFocus).toBe(false);
	});

	it('同一週兩個比賽日之間，焦點仍停在該週', () => {
		const matches = [
			makeMatch({ date: '2026-01-10', week: 2 }),
			makeMatch({ date: '2026-01-14', week: 2 }),
			makeMatch({ date: '2026-01-24', week: 3 })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-12' });
		expect(res.focusWeek).toBe(2);
	});

	it.each([7, 14, 21])('最後一個比賽日隔天跳到下一週（休兵 %i 天）', (gapDays) => {
		const nextDate = new Date(Date.UTC(2026, 0, 11 + gapDays)).toISOString().slice(0, 10);
		const matches = [
			makeMatch({ date: '2026-01-10', week: 1 }),
			makeMatch({ date: '2026-01-11', week: 1 }),
			makeMatch({ date: nextDate, week: 2 })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-12' });
		expect(res.focusWeek).toBe(2);
	});

	it('開季前還沒開打時，焦點週是第一週', () => {
		const matches = [
			makeMatch({ date: '2026-01-10', week: 1 }),
			makeMatch({ date: '2026-01-17', week: 2 })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2025-12-20' });
		expect(res.focusWeek).toBe(1);
	});

	it('全季打完之後沒有焦點週，預設選取落回 all', () => {
		const matches = [
			makeMatch({
				date: '2026-01-10',
				week: 1,
				sets: [
					[25, 20],
					[25, 18],
					[25, 22]
				]
			}),
			makeMatch({ date: '2026-01-17', week: 2 })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-02-01' });
		expect(res.focusWeek).toBeNull();
		expect(res.defaultSelection).toBe('all');
		expect(res.selected).toBe('all');
		expect(res.showReturnToFocus).toBe(false);
	});

	it('不管賽果欄位，只看 m.week !== null 且 m.date >= today', () => {
		const matches = [
			makeMatch({
				date: '2026-01-10',
				week: 1,
				sets: [
					[25, 20],
					[25, 20],
					[25, 20]
				]
			}),
			makeMatch({ date: '2026-01-17', week: 2, sets: [] })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-10' });
		expect(res.focusWeek).toBe(1);
	});

	it('同一天若有多個週次，取較小的 week', () => {
		const matches = [
			makeMatch({ game_id: 10, date: '2026-02-01', week: 5 }),
			makeMatch({ game_id: 11, date: '2026-02-01', week: 3 })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-02-01' });
		expect(res.focusWeek).toBe(3);
	});

	it('某一週該組沒有賽事時直接跳過該週', () => {
		// 此組沒有第 3 週賽事，第 2 週結束隔天應直接跳到第 4 週
		const matches = [
			makeMatch({ date: '2026-01-10', week: 2 }),
			makeMatch({ date: '2026-01-24', week: 4 })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-11' });
		expect(res.focusWeek).toBe(4);
	});

	it('被改到很後面的補賽只在它自己的比賽日區間把焦點帶回去', () => {
		const matches = [
			makeMatch({ date: '2026-01-10', week: 1 }),
			makeMatch({ date: '2026-03-28', week: 2 }),
			makeMatch({ date: '2026-01-24', week: 3 }),
			makeMatch({ date: '2026-01-31', week: 4 })
		];
		// 第 1 週結束隔天，最近比賽日是第 3 週（不是被延後到 3/28 的第 2 週）
		expect(buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-11' }).focusWeek).toBe(3);
		// 第 4 週結束後，最近比賽日才是補賽日 3/28，焦點回到第 2 週
		expect(buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-02-01' }).focusWeek).toBe(2);
	});

	it('選取不同週或整季時顯示「回到焦點週」條件正確，無效週次落回預設選取', () => {
		const matches = [
			makeMatch({ date: '2026-01-10', week: 1 }),
			makeMatch({ date: '2026-01-17', week: 2 })
		];
		const pick1 = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-16',
			selected: 1
		});
		expect(pick1.selected).toBe(1);
		expect(pick1.showReturnToFocus).toBe(true);

		const pickAll = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-16',
			selected: 'all'
		});
		expect(pickAll.selected).toBe('all');
		expect(pickAll.showReturnToFocus).toBe(true);

		const invalid = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-16',
			selected: 99
		});
		expect(invalid.selected).toBe(2);
		expect(invalid.showReturnToFocus).toBe(false);
	});
});

describe('週次清單與視窗裁切', () => {
	const sixWeeks = [1, 2, 3, 4, 5, 6].map((w) =>
		makeMatch({
			game_id: 100 + w,
			date: `2026-01-${String(w * 4).padStart(2, '0')}`,
			week: w,
			venue: TAIPEI.name
		})
	);

	it('預設 3 列以所選週為中心', () => {
		const res = buildVenueWeeks({
			matches: sixWeeks,
			venues: ALL_VENUES,
			today: '2026-01-01',
			selected: 4
		});
		expect(res.canExpand).toBe(true);
		expect(res.totalWeeks).toBe(6);
		expect(res.visibleWeeks.map((r) => r.week)).toEqual([3, 4, 5]);
		expect(res.visibleWeeks.find((r) => r.week === 4)?.isSelected).toBe(true);
	});

	it('所選週在頭或尾時往另一邊補滿 3 列', () => {
		const atHead = buildVenueWeeks({
			matches: sixWeeks,
			venues: ALL_VENUES,
			today: '2026-01-01',
			selected: 1
		});
		expect(atHead.visibleWeeks.map((r) => r.week)).toEqual([1, 2, 3]);

		const atTail = buildVenueWeeks({
			matches: sixWeeks,
			venues: ALL_VENUES,
			today: '2026-01-01',
			selected: 6
		});
		expect(atTail.visibleWeeks.map((r) => r.week)).toEqual([4, 5, 6]);
	});

	it('選「all」時以焦點週為中心；沒有焦點週時取最前 3 週', () => {
		const withFocus = buildVenueWeeks({
			matches: sixWeeks,
			venues: ALL_VENUES,
			today: '2026-01-10', // 焦點第 3 週
			selected: 'all'
		});
		expect(withFocus.visibleWeeks.map((r) => r.week)).toEqual([2, 3, 4]);

		const noFocus = buildVenueWeeks({
			matches: sixWeeks,
			venues: ALL_VENUES,
			today: '2026-03-01',
			selected: 'all'
		});
		expect(noFocus.visibleWeeks.map((r) => r.week)).toEqual([1, 2, 3]);
	});

	it('不滿 4 週全部列出且 canExpand 為 false', () => {
		const threeWeeks = sixWeeks.slice(0, 3);
		const res = buildVenueWeeks({
			matches: threeWeeks,
			venues: ALL_VENUES,
			today: '2026-01-01'
		});
		expect(res.canExpand).toBe(false);
		expect(res.visibleWeeks.map((r) => r.week)).toEqual([1, 2, 3]);
	});

	it('展開後列出全部週次', () => {
		const res = buildVenueWeeks({
			matches: sixWeeks,
			venues: ALL_VENUES,
			today: '2026-01-01',
			expanded: true
		});
		expect(res.expanded).toBe(true);
		expect(res.visibleWeeks.map((r) => r.week)).toEqual([1, 2, 3, 4, 5, 6]);
	});

	it('每列格式含短名稱、縣市、日期（1 天 / 2 天 / 3 天以上）、同一週兩個館、對不到與沒填場館', () => {
		const matches = [
			// 第 1 週：1 天、1 個館
			makeMatch({ date: '2026-01-02', week: 1, venue: TAIPEI.name }),
			// 第 2 週：2 天、同一週兩個館（跨縣市）
			makeMatch({ date: '2026-01-09', week: 2, venue: TAIPEI.name }),
			makeMatch({ date: '2026-01-10', week: 2, venue: XINZHUANG.name }),
			// 第 3 週：3 天、同館
			makeMatch({ date: '2026-01-16', week: 3, venue: TAICHUNG.name }),
			makeMatch({ date: '2026-01-17', week: 3, venue: TAICHUNG.name }),
			makeMatch({ date: '2026-01-18', week: 3, venue: TAICHUNG.name }),
			// 第 4 週：對不到場館表
			makeMatch({ date: '2026-01-24', week: 4, venue: '新莊館（舊寫法）' }),
			// 第 5 週：沒填場館（null / '' / '場館未定' 一視同仁）
			makeMatch({ date: '2026-01-30', week: 5, venue: null }),
			makeMatch({ date: '2026-01-31', week: 5, venue: '' }),
			makeMatch({ date: '2026-02-01', week: 5, venue: UNKNOWN_VENUE }),
			// 第 6 週：對得到與對不到混在同一週，並有同縣市兩館去重
			makeMatch({ date: '2026-02-07', week: 6, venue: TAIPEI.name }),
			makeMatch({ date: '2026-02-08', week: 6, venue: '未知臨時場館' })
		];

		const res = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-01',
			expanded: true
		});

		const [w1, w2, w3, w4, w5, w6] = res.allWeeks;
		expect(w1).toMatchObject({
			week: 1,
			label: '第 1 週',
			venueLabel: '台北館',
			county: '臺北市',
			datesText: '1/2',
			matchedVenueNames: [TAIPEI.name],
			unmatchedVenues: [],
			hasMissingVenue: false
		});
		expect(w2).toMatchObject({
			week: 2,
			label: '第 2 週',
			venueLabel: '台北館、新莊館',
			county: '臺北市、新北市',
			datesText: '1/9、1/10',
			matchedVenueNames: [TAIPEI.name, XINZHUANG.name]
		});
		expect(w3).toMatchObject({
			week: 3,
			label: '第 3 週',
			venueLabel: '臺體大',
			county: '臺中市',
			datesText: '1/16–1/18'
		});
		expect(w4).toMatchObject({
			week: 4,
			label: '第 4 週',
			venueLabel: '新莊館（舊寫法）',
			county: null,
			datesText: '1/24',
			matchedVenueNames: [],
			unmatchedVenues: ['新莊館（舊寫法）'],
			hasMissingVenue: false
		});
		expect(w5).toMatchObject({
			week: 5,
			label: '第 5 週',
			venueLabel: '場館未定',
			county: null,
			datesText: '1/30–2/1',
			matchedVenueNames: [],
			unmatchedVenues: [],
			hasMissingVenue: true
		});
		expect(w6).toMatchObject({
			week: 6,
			label: '第 6 週',
			venueLabel: '台北館、未知臨時場館',
			county: '臺北市',
			datesText: '2/7、2/8',
			matchedVenueNames: [TAIPEI.name],
			unmatchedVenues: ['未知臨時場館']
		});
	});
});

describe('各館比賽週、otherGroups、地圖網址與資訊區塊', () => {
	it('同一個館用好幾週、同一週跨兩個階段合併為一週、賽事依日期/時間/game_id 排序', () => {
		const matches = [
			makeMatch({
				game_id: 20,
				date: '2026-03-15',
				start_time: '17:00',
				week: 19,
				stage: '總決賽',
				venue: TAIPEI.name
			}),
			makeMatch({
				game_id: 19,
				date: '2026-03-14',
				start_time: '15:00',
				week: 19,
				stage: '挑戰賽',
				venue: TAIPEI.name
			}),
			makeMatch({
				game_id: 2,
				date: '2026-01-10',
				start_time: '15:00',
				week: 1,
				stage: '例行賽',
				venue: TAIPEI.name
			}),
			makeMatch({
				game_id: 1,
				date: '2026-01-10',
				start_time: '13:00',
				week: 1,
				stage: '例行賽',
				venue: TAIPEI.name
			}),
			makeMatch({
				game_id: 30,
				date: '2026-03-20',
				start_time: null,
				week: null,
				stage: null,
				venue: TAIPEI.name
			})
		];

		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-01' });
		expect(res.visible).toBe(true);
		expect(res.venueGroups).toHaveLength(1);
		const group = res.venueGroups[0];
		expect(group.venue).toEqual(TAIPEI);
		expect(group.mapUrl).toBe('https://www.google.com/maps/search/?api=1&query=25.0518,121.5512');
		expect(group.matchCount).toBe(5);
		expect(group.weeks.map((w) => [w.week, w.label, w.datesText, w.matchCount])).toEqual([
			[1, '第 1 週', '1/10', 2],
			[19, '第 19 週', '3/14、3/15', 2],
			[null, '未定週次', '3/20', 1]
		]);
		expect(group.weeks[0].matches.map((m) => m.game_id)).toEqual([1, 2]);
		expect(group.weeks[1].matches.map((m) => m.game_id)).toEqual([19, 20]);

		// allWeeks 也把跨階段第 19 週合併成同一列
		expect(res.allWeeks.map((w) => w.week)).toEqual([1, 19]);
	});

	it('對不到與沒填場館歸在 otherGroups（先對不到再場館未定）', () => {
		const matches = [
			makeMatch({ date: '2026-01-03', week: 1, venue: null }),
			makeMatch({ date: '2026-01-10', week: 2, venue: '測試場地A' }),
			makeMatch({ date: '2026-01-17', week: 3, venue: TAIPEI.name }),
			makeMatch({ date: '2026-01-24', week: 4, venue: '測試場地B' })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-01' });
		expect(res.otherGroups.map((g) => [g.kind, g.name, g.matchCount])).toEqual([
			['unmatched', '測試場地A', 1],
			['unmatched', '測試場地B', 1],
			['missing', UNKNOWN_VENUE, 1]
		]);
	});

	it('沒有任何一場對得到場館表時 visible 為 false', () => {
		const matches = [
			makeMatch({ date: '2026-01-03', week: 1, venue: '某未知場館' }),
			makeMatch({ date: '2026-01-10', week: 2, venue: UNKNOWN_VENUE })
		];
		const res = buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-01' });
		expect(res.visible).toBe(false);
		expect(res.venueGroups).toEqual([]);
		expect(res.otherGroups).toHaveLength(2);
	});

	it('資訊區塊狀態：picked / prompt / week / unmapped', () => {
		const matches = [
			makeMatch({ game_id: 1, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ game_id: 2, date: '2026-01-10', week: 2, venue: TAIPEI.name }),
			makeMatch({ game_id: 3, date: '2026-01-17', week: 3, venue: '神秘體育館' }),
			makeMatch({ game_id: 4, date: '2026-01-18', week: 3, venue: null }),
			makeMatch({ game_id: 5, date: '2026-01-24', week: 4, venue: XINZHUANG.name }),
			makeMatch({ game_id: 6, date: '2026-01-25', week: 4, venue: '臨時館' })
		];

		// 1. picked
		const picked = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-01',
			selected: 3,
			pickedVenue: TAIPEI.name
		});
		expect(picked.detail.kind).toBe('picked');
		if (picked.detail.kind === 'picked') {
			expect(picked.detail.venue.venue).toEqual(TAIPEI);
			expect(picked.detail.venue.weeks.map((w) => w.week)).toEqual([1, 2]);
		}

		// 2. prompt (selected === 'all')
		const prompt = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-01',
			selected: 'all'
		});
		expect(prompt.detail).toEqual({ kind: 'prompt' });

		// 3. week (第 4 週同時有對到的館與對不到的館)
		const weekDetail = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-01',
			selected: 4
		});
		expect(weekDetail.detail.kind).toBe('week');
		if (weekDetail.detail.kind === 'week') {
			expect(weekDetail.detail.week).toBe(4);
			expect(weekDetail.detail.venues.map((v) => v.venue.name)).toEqual([XINZHUANG.name]);
			expect(weekDetail.detail.unmapped).toHaveLength(1);
			expect(weekDetail.detail.unmapped[0]).toMatchObject({
				kind: 'unmatched',
				name: '臨時館',
				week: 4,
				label: '第 4 週',
				datesText: '1/25'
			});
		}

		// 4. unmapped (第 3 週完全沒有對得到的館)
		const unmappedDetail = buildVenueWeeks({
			matches,
			venues: ALL_VENUES,
			today: '2026-01-01',
			selected: 3
		});
		expect(unmappedDetail.detail.kind).toBe('unmapped');
		if (unmappedDetail.detail.kind === 'unmapped') {
			expect(unmappedDetail.detail.week).toBe(3);
			expect(unmappedDetail.detail.items.map((i) => [i.kind, i.name, i.datesText])).toEqual([
				['unmatched', '神秘體育館', '1/17'],
				['missing', UNKNOWN_VENUE, '1/18']
			]);
		}
	});
});

describe('helper 函式', () => {
	it('venueMapUrl 產生正確 Google 地圖搜尋網址', () => {
		expect(venueMapUrl(KAOHSIUNG)).toBe(
			'https://www.google.com/maps/search/?api=1&query=22.6219,120.3547'
		);
	});

	it('formatVenueMatch 格式化已完賽、未開打有時間與未開打無時間', () => {
		const played = makeMatch({
			date: '2026-01-03',
			start_time: '15:00',
			sets: [
				[25, 20],
				[20, 25],
				[25, 18],
				[25, 21]
			]
		});
		expect(formatVenueMatch(played)).toBe('1/3 台電 對 鯨華（3:1）');

		const upcomingTimed = makeMatch({
			date: '2026-01-10',
			start_time: '17:30',
			sets: []
		});
		expect(formatVenueMatch(upcomingTimed)).toBe('1/10 17:30 台電 對 鯨華');

		const upcomingNoTime = makeMatch({
			date: '2026-02-05',
			start_time: null,
			sets: []
		});
		expect(formatVenueMatch(upcomingNoTime)).toBe('2/5 台電 對 鯨華');
	});
});

const FRAME = { width: 100, height: 100, projection: { k: 1, x0: 0, y0: 100, scale: 1 } };

function venueAt(name: string, lon: number, lat = 50): VenueEntry {
	return { name, short_name: `${name}短`, county: '臺北市', lat, lon };
}

function dotsOf(
	venues: VenueEntry[],
	selectedNames: string[] | null = null,
	zoom = 1,
	frame = FRAME
) {
	return buildMapDots({ venues, frame, selectedNames, zoom });
}

describe('地圖圓點', () => {

	it('距離嚴格小於門檻才合成一顆，恰好 0.12 不合', () => {
		expect(dotsOf([venueAt('甲', 0), venueAt('乙', 11.9)]).map((d) => d.kind)).toEqual([
			'cluster'
		]);
		expect(dotsOf([venueAt('甲', 0), venueAt('乙', 12.1)])).toHaveLength(2);
		expect(dotsOf([venueAt('甲', 0), venueAt('乙', 12)])).toHaveLength(2);
	});

	it('畫布不是正方形時，上下距離照畫面上的像素算', () => {
		const tall = { width: 100, height: 200, projection: { k: 1, x0: 0, y0: 100, scale: 1 } };
		const at = (lat: number) => venueAt('乙', 0, lat);
		expect(dotsOf([venueAt('甲', 0), at(40)], null, 1, tall)).toHaveLength(1);
		expect(dotsOf([venueAt('甲', 0), at(36)], null, 1, tall)).toHaveLength(2);
	});

	it('三個館連成一串就合成一顆，位置是平均，名稱照輸入順序', () => {
		const dots = dotsOf([venueAt('甲', 0), venueAt('丙', 20), venueAt('乙', 10)]);
		expect(dots).toHaveLength(1);
		expect(dots[0].kind).toBe('cluster');
		expect(dots[0].x).toBeCloseTo(0.1);
		expect(dots[0].y).toBeCloseTo(0.5);
		expect(dots[0].venueNames).toEqual(['甲', '丙', '乙']);
		expect(dots[0].key).toBe('甲|丙|乙');
		expect(dots[0].ariaLabel).toBe('3 個場館：甲、丙、乙');
	});

	it('被選的館不跟鄰居合併，帶短名稱，鄰居淡化', () => {
		const dots = dotsOf([venueAt('甲', 0), venueAt('乙', 1)], ['甲', '不存在']);
		expect(dots).toMatchObject([
			{ kind: 'venue', venueNames: ['甲'], state: 'selected', label: '甲短', ariaLabel: '甲' },
			{ kind: 'venue', venueNames: ['乙'], state: 'dimmed', label: null }
		]);
	});

	it('一串中間的館被選時，兩端各自一顆', () => {
		const dots = dotsOf([venueAt('甲', 0), venueAt('乙', 10), venueAt('丙', 20)], ['乙']);
		expect(dots.map((d) => d.venueNames)).toEqual([['甲'], ['乙'], ['丙']]);
	});

	it('拉近兩倍後，原本合併的兩個館分開', () => {
		const venues = [venueAt('甲', 0), venueAt('乙', 8)];
		expect(dotsOf(venues)).toHaveLength(1);
		expect(dotsOf(venues, null, 2)).toHaveLength(2);
	});

	it('選整季時全部是一般狀態且沒有標籤', () => {
		const dots = dotsOf([venueAt('甲', 0), venueAt('乙', 50)]);
		expect(dots.map((d) => [d.state, d.label])).toEqual([
			['normal', null],
			['normal', null]
		]);
	});

	it('所選週沒有畫得出的館時全部淡化', () => {
		const dots = dotsOf([venueAt('甲', 0), venueAt('乙', 50)], []);
		expect(dots.map((d) => d.state)).toEqual(['dimmed', 'dimmed']);
	});

	it('輸出順序不隨選取改變', () => {
		const venues = [venueAt('甲', 0), venueAt('乙', 30), venueAt('丙', 60)];
		expect(dotsOf(venues, ['丙']).map((d) => d.key)).toEqual(['甲', '乙', '丙']);
		expect(dotsOf([], ['丙'])).toEqual([]);
	});

	it('真的投影參數把臺北天母放在地圖右上方', () => {
		const [dot] = buildMapDots({
			venues: [venueAt('天母', 121.535083, 25.116)],
			frame: outline,
			selectedNames: null,
			zoom: 1
		});
		expect(dot.x).toBeGreaterThan(0.5);
		expect(dot.x).toBeLessThan(1);
		expect(dot.y).toBeGreaterThan(0);
		expect(dot.y).toBeLessThan(0.15);
	});
});

describe('地圖鏡頭', () => {
	const cameraOf = (venues: VenueEntry[], selectedNames: string[] | null) =>
		buildMapCamera({ venues, frame: FRAME, selectedNames });

	it('選整季時看整座島', () => {
		expect(cameraOf([venueAt('甲', 20, 70)], null)).toEqual({ x: 0.5, y: 0.5, zoom: 1 });
	});

	it('單一個館時以它為中心拉到上限', () => {
		const camera = cameraOf([venueAt('甲', 20, 70), venueAt('乙', 80, 10)], ['甲']);
		expect(camera.x).toBeCloseTo(0.2);
		expect(camera.y).toBeCloseTo(0.3);
		expect(camera.zoom).toBe(1.7);
	});

	it('所選的館畫不出來時留在整座島', () => {
		const venues = [venueAt('甲', 20, 70)];
		expect(cameraOf(venues, [])).toEqual({ x: 0.5, y: 0.5, zoom: 1 });
		expect(cameraOf(venues, ['沒登錄的館'])).toEqual({ x: 0.5, y: 0.5, zoom: 1 });
	});

	it('同一週兩個館時對著它們中間，兩個都落在畫面中央 65% 以內', () => {
		const venues = [venueAt('甲', 20, 70), venueAt('乙', 80, 10), venueAt('丙', 50, 50)];
		const camera = cameraOf(venues, ['甲', '乙']);
		expect(camera.x).toBeCloseTo(0.5);
		expect(camera.y).toBeCloseTo(0.6);
		expect(camera.zoom).toBeCloseTo(1.0833, 3);
		for (const [x, y] of [
			[0.2, 0.3],
			[0.8, 0.9]
		]) {
			const onScreen = [(x - camera.x) * camera.zoom + 0.5, (y - camera.y) * camera.zoom + 0.5];
			for (const position of onScreen) {
				expect(position).toBeGreaterThanOrEqual(0.175 - 1e-9);
				expect(position).toBeLessThanOrEqual(0.825 + 1e-9);
			}
		}
	});

	it('兩個館只在一個方向離得遠時，照那個方向決定倍率', () => {
		const eastWest = cameraOf([venueAt('甲', 20, 50), venueAt('乙', 80, 55)], ['甲', '乙']);
		const northSouth = cameraOf([venueAt('甲', 50, 80), venueAt('乙', 55, 20)], ['甲', '乙']);
		expect(eastWest.zoom).toBeCloseTo(1.0833, 3);
		expect(northSouth.zoom).toBeCloseTo(1.0833, 3);
	});

	it('兩個館很近時拉到上限，離得太遠時不縮得比整座島小', () => {
		const near = cameraOf([venueAt('甲', 40, 50), venueAt('乙', 50, 60)], ['甲', '乙']);
		expect(near.x).toBeCloseTo(0.45);
		expect(near.y).toBeCloseTo(0.45);
		expect(near.zoom).toBe(1.7);
		expect(cameraOf([venueAt('甲', 5, 50), venueAt('乙', 95, 50)], ['甲', '乙']).zoom).toBe(1);
	});
});

describe('場館週次的圓點', () => {
	const matches = [
		makeMatch({ date: '2026-01-03', week: 1, venue: TAIPEI.name }),
		makeMatch({ date: '2026-01-10', week: 2, venue: TAICHUNG.name }),
		makeMatch({ date: '2026-01-17', week: 3, venue: '沒登錄的館' })
	];
	const build = (extra: object = {}) =>
		buildVenueWeeks({ matches, venues: ALL_VENUES, today: '2026-01-10', frame: outline, ...extra });
	const states = (extra: object = {}) =>
		build(extra).dots.map((d) => [d.venueNames.join(), d.state]);

	it('沒給輪廓參數時沒有圓點', () => {
		expect(build({ frame: undefined }).dots).toEqual([]);
		expect(build({ frame: null }).dots).toEqual([]);
	});

	it('選某一週時那一週的館是選取、其餘淡化', () => {
		expect(states({ selected: 2 })).toEqual([
			[TAIPEI.name, 'dimmed'],
			[TAICHUNG.name, 'selected']
		]);
	});

	it('選整季時圓點沒有任何選取', () => {
		expect(states({ selected: 'all' })).toEqual([
			[TAIPEI.name, 'normal'],
			[TAICHUNG.name, 'normal']
		]);
	});

	it('所選週的寫法對不到場館表時沒有選取、圓點照常淡化', () => {
		expect(states({ selected: 3 })).toEqual([
			[TAIPEI.name, 'dimmed'],
			[TAICHUNG.name, 'dimmed']
		]);
	});

	it('圓點只有這一季用到的館', () => {
		expect(build().dots.flatMap((d) => d.venueNames)).toEqual([TAIPEI.name, TAICHUNG.name]);
	});

	it('圓點照沒有拉近的樣子合併', () => {
		const near = [venueAt('甲', 10), venueAt('乙', 18)];
		const view = buildVenueWeeks({
			matches: [
				makeMatch({ date: '2026-01-03', week: 1, venue: '甲' }),
				makeMatch({ date: '2026-01-10', week: 2, venue: '乙' })
			],
			venues: near,
			today: '2026-02-01',
			frame: FRAME
		});
		expect(view.dots.map((d) => d.venueNames)).toEqual([['甲', '乙']]);
		expect(dotsOf(near, null, 2).map((d) => d.venueNames)).toEqual([['甲'], ['乙']]);
	});

	it('選了某一週時，其餘的館照拉近後的距離合併', () => {
		const venues = [venueAt('甲', 10), venueAt('乙', 18), venueAt('丙', 80)];
		const names = (selected: WeekSelection) =>
			buildVenueWeeks({
				matches: [
					makeMatch({ date: '2026-01-03', week: 1, venue: '甲' }),
					makeMatch({ date: '2026-01-10', week: 2, venue: '乙' }),
					makeMatch({ date: '2026-01-17', week: 3, venue: '丙' })
				],
				venues,
				today: '2026-02-01',
				frame: FRAME,
				selected
			}).dots.map((d) => d.venueNames);
		expect(names('all')).toEqual([['甲', '乙'], ['丙']]);
		expect(names(3)).toEqual([['甲'], ['乙'], ['丙']]);
	});

	it('鏡頭：整季與畫不出來的週看整座島，選了某一週拉近到那個館', () => {
		const whole = { x: 0.5, y: 0.5, zoom: 1 };
		expect(build({ selected: 'all' }).camera).toEqual(whole);
		expect(build({ selected: 3 }).camera).toEqual(whole);
		expect(build({ selected: 2, frame: null }).camera).toEqual(whole);
		expect(build({ selected: 2 }).camera.zoom).toBe(1.7);
		expect(build({ selected: 2 }).camera).not.toEqual(build({ selected: 1 }).camera);
	});

	it('連續兩週在同一個館時鏡頭相同', () => {
		const sameVenue = [
			makeMatch({ date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ date: '2026-01-10', week: 2, venue: TAIPEI.name })
		];
		const cameraOf = (selected: WeekSelection) =>
			buildVenueWeeks({
				matches: sameVenue,
				venues: ALL_VENUES,
				today: '2026-01-03',
				frame: outline,
				selected
			}).camera;
		expect(cameraOf(1).zoom).toBe(1.7);
		expect(cameraOf(2)).toEqual(cameraOf(1));
	});

	it('點合併圓點時資訊區塊照輸入順序列各館，優先於單一館', () => {
		const pickedCluster = [TAICHUNG.name, TAIPEI.name];
		for (const pickedVenue of [null, TAIPEI.name]) {
			const { detail } = build({ pickedCluster, pickedVenue });
			expect(detail.kind === 'cluster' && detail.venues.map((g) => g.venue.name)).toEqual(
				pickedCluster
			);
		}
	});

	it('合併圓點裡不認得的名字丟掉', () => {
		const { detail } = build({ pickedCluster: ['不存在', TAIPEI.name] });
		expect(detail.kind === 'cluster' && detail.venues.map((g) => g.venue.name)).toEqual([
			TAIPEI.name
		]);
	});

	it('合併圓點的名字全都不認得時照原本的判斷', () => {
		expect(build({ pickedCluster: ['不存在'], pickedVenue: TAIPEI.name }).detail.kind).toBe(
			'picked'
		);
		expect(build({ pickedCluster: [], selected: 'all' }).detail.kind).toBe('prompt');
	});
});
