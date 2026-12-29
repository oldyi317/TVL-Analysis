import { describe, expect, it } from 'vitest';
import { COPYRIGHT_NOTICE, copyrightNotice } from './legal.js';

describe('copyrightNotice', () => {
	it('2026 年只顯示起始年份', () => {
		expect(copyrightNotice('2026-06-15T12:00:00+08:00')).toBe('© 2026 VStat 企排');
		expect(copyrightNotice('2026-12-31T15:59:59Z')).toBe('© 2026 VStat 企排');
	});

	it('2027 年顯示 2026–2027 年份區間', () => {
		expect(copyrightNotice('2026-12-31T16:00:00Z')).toBe('© 2026–2027 VStat 企排');
		expect(copyrightNotice('2027-01-01T00:00:00+08:00')).toBe('© 2026–2027 VStat 企排');
	});

	it('2028 年支援 Date 並顯示年份區間', () => {
		expect(copyrightNotice(new Date('2028-05-01T00:00:00+08:00'))).toBe('© 2026–2028 VStat 企排');
	});
});

describe('COPYRIGHT_NOTICE', () => {
	it('符合建置期版權聲明格式', () => {
		expect(COPYRIGHT_NOTICE).toMatch(/^© 2026(–\d{4})? VStat 企排$/);
	});
});
