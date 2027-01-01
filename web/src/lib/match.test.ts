import { describe, expect, it } from 'vitest';
import {
	dayAnchors,
	foldedMatches,
	groupByMonth,
	headToHead,
	headToHeadText,
	isPlayed,
	latestMatchDay,
	nextMatch,
	setsWon,
	unplayedMatches,
	winnerSide,
	winProbPercent,
	WIN_PROB_NOTE
} from './match.js';

const sets: [number, number][] = [
	[25, 20],
	[23, 25],
	[25, 18],
	[25, 27],
	[15, 11]
];

describe('isPlayed', () => {
	it('沒有任何局比分算未開打', () => {
		expect(isPlayed({ sets: [] })).toBe(false);
	});
	it('有局比分算已開打', () => {
		expect(isPlayed({ sets: [[25, 20]] })).toBe(true);
	});
});

describe('setsWon', () => {
	it('數每一局贏家', () => {
		expect(setsWon(sets)).toEqual([3, 2]);
	});
	it('沒有局數回 0:0', () => {
		expect(setsWon([])).toEqual([0, 0]);
	});
});

describe('winnerSide', () => {
	it('贏三局的一方是勝方', () => {
		expect(winnerSide(sets)).toBe('home');
		expect(
			winnerSide([
				[20, 25],
				[18, 25],
				[25, 23],
				[22, 25]
			])
		).toBe('away');
	});
	it('未開打沒有勝方', () => {
		expect(winnerSide([])).toBeNull();
	});
});

describe('groupByMonth', () => {
	const at = (date: string) => ({ date });
	it('依月份分段並保留順序，標籤含年月', () => {
		const months = groupByMonth([at('2025-11-01'), at('2025-11-08'), at('2026-01-10')]);
		expect(months.map((m) => [m.key, m.label, m.short, m.matches.length])).toEqual([
			['2025-11', '2025 年 11 月', '11月', 2],
			['2026-01', '2026 年 1 月', '1月', 1]
		]);
	});
	it('沒有賽事回空陣列', () => {
		expect(groupByMonth([])).toEqual([]);
	});
});

describe('dayAnchors', () => {
	it('每個比賽日只有第一場帶 d-YYYY-MM-DD', () => {
		const a = { date: '2025-11-01' };
		const b = { date: '2025-11-01' };
		const c = { date: '2025-11-08' };
		const anchors = dayAnchors([a, b, c]);
		expect(anchors.get(a)).toBe('d-2025-11-01');
		expect(anchors.get(b)).toBeUndefined();
		expect(anchors.get(c)).toBe('d-2025-11-08');
	});
	it('同一天的場次不相鄰時仍只出現一次', () => {
		const a = { date: '2025-11-01' };
		const b = { date: '2025-11-08' };
		const c = { date: '2025-11-01' };
		expect([...dayAnchors([a, b, c]).values()]).toEqual(['d-2025-11-01', 'd-2025-11-08']);
	});
});

describe('latestMatchDay', () => {
	const played = (date: string, id: number) => ({ date, id, sets: [[25, 20]] });
	const pending = (date: string, id: number) => ({ date, id, sets: [] });
	it('取最晚比賽日並含該日全部場次', () => {
		const result = latestMatchDay([played('2026-03-01', 1), played('2026-03-22', 2), played('2026-03-22', 3)]);
		expect(result?.date).toBe('2026-03-22');
		expect(result?.matches.map((m) => m.id)).toEqual([2, 3]);
	});
	it('忽略未開打場次', () => {
		const result = latestMatchDay([played('2026-03-01', 1), pending('2026-04-01', 2)]);
		expect(result?.date).toBe('2026-03-01');
		expect(result?.matches.map((m) => m.id)).toEqual([1]);
	});
	it('沒有已完賽場次回 null', () => {
		expect(latestMatchDay([])).toBeNull();
		expect(latestMatchDay([pending('2026-04-01', 1)])).toBeNull();
	});
	it('輸入未排序也正確並保持原順序', () => {
		const result = latestMatchDay([played('2026-03-22', 1), played('2026-03-01', 2), played('2026-03-22', 3)]);
		expect(result?.matches.map((m) => m.id)).toEqual([1, 3]);
	});
});

describe('nextMatch', () => {
	it('回日期最早的未開打，不依賴輸入順序', () => {
		const list = [
			{ date: '2026-03-01', id: 1, sets: [[25, 20]] },
			{ date: '2026-04-08', id: 3, sets: [] },
			{ date: '2026-04-01', id: 2, sets: [] }
		];
		expect(nextMatch(list)?.id).toBe(2);
	});
	it('同日依開賽時間，已知時間優先於 null，且只回一場', () => {
		const list = [
			{ date: '2026-04-01', id: 1, start_time: null, sets: [] },
			{ date: '2026-04-01', id: 2, start_time: '19:00', sets: [] },
			{ date: '2026-04-01', id: 3, start_time: '14:00', sets: [] }
		];
		expect(nextMatch(list)?.id).toBe(3);
		expect(nextMatch(list.filter((m) => m.id !== 3))?.id).toBe(2);
		expect(nextMatch(list.filter((m) => m.id === 1))?.id).toBe(1);
	});
	it('沒有未開打回 null', () => {
		expect(nextMatch([{ date: '2026-03-01', sets: [[25, 20]] }])).toBeNull();
		expect(nextMatch([])).toBeNull();
	});
});

describe('unplayedMatches', () => {
	it('只留未開打，依日期再依開賽時間排，沒有開賽時間的排在同日最後，不改動輸入', () => {
		const list = [
			{ date: '2026-04-08', id: 5, start_time: '14:00', sets: [] },
			{ date: '2026-04-01', id: 1, start_time: null, sets: [] },
			{ date: '2026-03-01', id: 9, start_time: '14:00', sets: [[25, 20]] },
			{ date: '2026-04-01', id: 2, start_time: '19:00', sets: [] },
			{ date: '2026-04-01', id: 3, start_time: '14:00', sets: [] }
		];
		const input = [...list];
		expect(unplayedMatches(list).map((m) => m.id)).toEqual([3, 2, 1, 5]);
		expect(list).toEqual(input);
		expect(unplayedMatches([])).toEqual([]);
	});
});

describe('winProbPercent', () => {
	it('null 與 undefined 回 null', () => {
		expect(winProbPercent(null)).toBeNull();
		expect(winProbPercent(undefined)).toBeNull();
	});
	it('整數百分比且相加為 100', () => {
		expect(winProbPercent(0.62)).toEqual([62, 38]);
		expect(winProbPercent(0.5)).toEqual([50, 50]);
		expect(winProbPercent(0)).toEqual([0, 100]);
		expect(winProbPercent(1)).toEqual([100, 0]);
	});
	it('四捨五入邊界', () => {
		expect(winProbPercent(0.615)).toEqual([62, 38]);
		expect(winProbPercent(0.614)).toEqual([61, 39]);
	});
});

describe('WIN_PROB_NOTE', () => {
	it('註明交叉驗證準確率與僅供參考', () => {
		expect(WIN_PROB_NOTE).toContain('交叉驗證準確率約 0.64');
		expect(WIN_PROB_NOTE).toContain('僅供參考');
	});
});

describe('headToHead', () => {
	const game = (home: number, away: number, s: [number, number][], golden: [number, number] | null = null) => ({
		home: { team_id: home },
		away: { team_id: away },
		sets: s,
		golden_set: golden
	});
	const win: [number, number][] = [
		[25, 20],
		[25, 20],
		[25, 20]
	];
	const lose: [number, number][] = [
		[20, 25],
		[20, 25],
		[20, 25]
	];

	it('不分主客場，算兩隊本季交手各贏幾場', () => {
		const matches = [game(1, 2, win), game(2, 1, win), game(2, 1, lose), game(1, 3, win)];
		expect(headToHead(matches, 1, 2)).toEqual([2, 1]);
		expect(headToHead(matches, 2, 1)).toEqual([1, 2]);
	});

	it('未開打賽事不算', () => {
		expect(headToHead([game(1, 2, []), game(1, 2, win)], 1, 2)).toEqual([1, 0]);
	});

	it('黃金決勝局不計入戰績：勝負只看正規局數', () => {
		expect(headToHead([game(1, 2, win, [10, 15])], 1, 2)).toEqual([1, 0]);
	});
});

describe('headToHeadText', () => {
	it('本季尚未交手', () => {
		expect(headToHeadText([0, 0], '台電', '鳳凰')).toBe('本季尚未交手');
	});
	it('列出交手場數與兩隊各贏幾場', () => {
		expect(headToHeadText([2, 1], '台電', '鳳凰')).toBe('本季交手 3 場：台電 2 勝，鳳凰 1 勝');
	});
});

describe('foldedMatches', () => {
	const played = (id: number) => ({ id, sets: [[25, 20]] });
	const unplayed = (id: number) => ({ id, sets: [] });
	const ids = (list: readonly { id: number }[]) => list.map((m) => m.id);

	it('季中（2 加 2）', () => {
		const list = [played(1), played(2), played(3), played(4), unplayed(5), unplayed(6), unplayed(7)];
		expect(ids(foldedMatches(list))).toEqual([3, 4, 5, 6]);
	});

	it('只剩 1 場未賽（3 加 1）', () => {
		const list = [played(1), played(2), played(3), played(4), unplayed(5)];
		expect(ids(foldedMatches(list))).toEqual([2, 3, 4, 5]);
	});

	it('只打完 1 場（1 加 3）', () => {
		const list = [played(1), unplayed(2), unplayed(3), unplayed(4), unplayed(5)];
		expect(ids(foldedMatches(list))).toEqual([1, 2, 3, 4]);
	});

	it('全部打完（最後 4 場）', () => {
		const list = [played(1), played(2), played(3), played(4), played(5), played(6)];
		expect(ids(foldedMatches(list))).toEqual([3, 4, 5, 6]);
	});

	it('全部未賽（最前面 4 場）', () => {
		const list = [unplayed(1), unplayed(2), unplayed(3), unplayed(4), unplayed(5), unplayed(6)];
		expect(ids(foldedMatches(list))).toEqual([1, 2, 3, 4]);
	});

	it('4 場以下（全部）', () => {
		expect(ids(foldedMatches([]))).toEqual([]);
		const three = [played(1), unplayed(2), unplayed(3)];
		expect(ids(foldedMatches(three))).toEqual([1, 2, 3]);
		const four = [played(1), played(2), unplayed(3), unplayed(4)];
		expect(ids(foldedMatches(four))).toEqual([1, 2, 3, 4]);
	});

	it('延賽場（日期最早但未賽）排在已賽場之前時算「接下來」且回傳順序仍照輸入', () => {
		const list = [unplayed(1), played(2), played(3), played(4), unplayed(5), unplayed(6)];
		expect(ids(foldedMatches(list))).toEqual([1, 3, 4, 5]);
	});
});
