import { describe, expect, it } from 'vitest';
import { shouldLoadAnalytics } from './analytics.js';

describe('shouldLoadAnalytics', () => {
	it('正式站載入', () => {
		expect(shouldLoadAnalytics('vstat.tw')).toBe(true);
	});

	it.each([
		'www.vstat.tw',
		'preview.vstat.tw',
		'tommyyi0317.github.io',
		'localhost',
		'notvstat.tw',
		'vstat.tw.example.com',
		''
	])('%s 不載入', (hostname) => {
		expect(shouldLoadAnalytics(hostname)).toBe(false);
	});
});
