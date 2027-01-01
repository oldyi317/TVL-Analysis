import { readdirSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const directSkips = (source: string) => source.match(/\btest\s*\.\s*(?:describe\s*\.\s*)?(?:skip|fixme)\s*\(/g) ?? [];

const seasonLockedSkips = (source: string) =>
	source.match(/\bskipIf\s*\(\s*currentSeason\s*[!=]==?\s*['"`][^'"`]*['"`]/g) ?? [];

describe('directSkips', () => {
	it('抓出測試與測試群組直接使用的 skip 或 fixme', () => {
		for (const call of ['test.skip(', 'test.describe.skip(', 'test.fixme(', 'test.describe.fixme(']) {
			expect(directSkips(call)).toEqual([call]);
		}
	});

	it('允許分類跳過、慢速測試與一般測試群組', () => {
		expect(directSkips("skipIf(true, '季節', '尚未開季'); test.slow(); test.describe('手機', fn);")).toEqual([]);
	});
});

describe('seasonLockedSkips', () => {
	it('抓出拿現行賽季跟寫死的賽季比的跳過', () => {
		for (const call of ["skipIf(currentSeason !== '2026-27'", 'skipIf(currentSeason === "2025-26"']) {
			expect(seasonLockedSkips(`${call}, '季節', '原因');`)).toEqual([call]);
		}
	});

	it('允許看資料有沒有的跳過', () => {
		expect(
			seasonLockedSkips("skipIf(!match, '季節', '尚未開季'); skipIf(weeks.length < 4, '稀有樣本', '不滿四週');")
		).toEqual([]);
	});
});

it('e2e spec 的跳過一律經過 skipIf', () => {
	const dir = new URL('.', import.meta.url);
	const offenders = readdirSync(dir, { recursive: true, encoding: 'utf8' })
		.filter((file) => file.endsWith('.e2e.ts'))
		.flatMap((file) => directSkips(readFileSync(new URL(file, dir), 'utf8')).map((call) => `${file}：${call}`));
	expect(offenders, '請從 ./helpers.js 匯入 skipIf，傳入條件、類別與原因').toEqual([]);
});

it('e2e spec 不拿現行賽季跟寫死的賽季比來跳過', () => {
	const dir = new URL('.', import.meta.url);
	const offenders = readdirSync(dir, { recursive: true, encoding: 'utf8' })
		.filter((file) => file.endsWith('.e2e.ts'))
		.flatMap((file) => seasonLockedSkips(readFileSync(new URL(file, dir), 'utf8')).map((call) => `${file}：${call}`));
	expect(offenders, '換季後這條會永遠跳過：網址寫死那一季（打完的賽季最穩），不要 skipIf').toEqual([]);
});
