import { describe, expect, it } from 'vitest';
import {
	formatTaipeiDate,
	formatTaipeiHourMinute,
	formatTaipeiMinute,
	formatTaipeiMonthDay,
	taipeiYear
} from './datetime.js';

describe('formatTaipeiMonthDay', () => {
	it('月日不補零', () => {
		expect(formatTaipeiMonthDay('2026-11-09T10:00:00+08:00')).toBe('11/9');
		expect(formatTaipeiMonthDay('2026-03-04T05:06:07+08:00')).toBe('3/4');
	});

	it('跨日：UTC 16:00 以後在台北是隔天', () => {
		expect(formatTaipeiMonthDay('2026-11-08T15:59:00Z')).toBe('11/8');
		expect(formatTaipeiMonthDay('2026-11-08T16:00:00Z')).toBe('11/9');
		expect(formatTaipeiMonthDay('2026-12-31T16:30:00Z')).toBe('1/1');
	});
});

describe('formatTaipeiMinute', () => {
	it('台北偏移的字串照原值顯示到分', () => {
		expect(formatTaipeiMinute('2026-10-28T21:05:33+08:00')).toBe('2026-10-28 21:05');
	});

	it('UTC 字串轉成台北時間', () => {
		expect(formatTaipeiMinute('2026-10-28T13:05:00Z')).toBe('2026-10-28 21:05');
	});

	it('跨日：UTC 深夜對應台北隔日清晨', () => {
		expect(formatTaipeiMinute('2026-12-31T18:30:00-05:00')).toBe('2027-01-01 07:30');
	});

	it('個位數月日時分補零', () => {
		expect(formatTaipeiMinute('2026-03-04T05:06:07+08:00')).toBe('2026-03-04 05:06');
	});
});

describe('formatTaipeiDate', () => {
	it('支援 Date 與 ISO 字串並正確處理 UTC 跨日', () => {
		expect(formatTaipeiDate(new Date('2026-12-11T23:30:00Z'))).toBe('2026-12-12');
		expect(formatTaipeiDate('2026-12-12T15:59:59Z')).toBe('2026-12-12');
		expect(formatTaipeiDate('2026-12-12T16:00:00Z')).toBe('2026-12-13');
	});

	it('月日個位數補零', () => {
		expect(formatTaipeiDate('2026-03-04T05:06:07+08:00')).toBe('2026-03-04');
	});
});

describe('formatTaipeiHourMinute', () => {
	it('以 24 小時制顯示台北 HH:MM', () => {
		expect(formatTaipeiHourMinute('2026-12-12T07:05:00Z')).toBe('15:05');
		expect(formatTaipeiHourMinute(new Date('2026-12-12T16:09:00Z'))).toBe('00:09');
	});
});

describe('taipeiYear', () => {
	it('一般年份與 Date 物件皆回傳台北時間年份', () => {
		expect(taipeiYear('2026-06-15T12:00:00+08:00')).toBe(2026);
		expect(taipeiYear(new Date('2028-05-01T00:00:00+08:00'))).toBe(2028);
	});

	it('跨年：UTC 16:00 起在台北已進入隔年', () => {
		expect(taipeiYear('2026-12-31T15:59:59Z')).toBe(2026);
		expect(taipeiYear('2026-12-31T16:00:00Z')).toBe(2027);
	});
});
