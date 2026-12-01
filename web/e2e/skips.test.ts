import { readdirSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const directSkips = (source: string) =>
	source.match(/\btest\s*\.\s*(?:describe\s*\.\s*)?(?:skip|fixme)\s*\(/g) ?? [];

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

it('e2e spec 的跳過一律經過 skipIf', () => {
	const dir = new URL('.', import.meta.url);
	const offenders = readdirSync(dir, { recursive: true, encoding: 'utf8' })
		.filter((file) => file.endsWith('.e2e.ts'))
		.flatMap((file) => directSkips(readFileSync(new URL(file, dir), 'utf8')).map((call) => `${file}：${call}`));
	expect(offenders, '請從 ./helpers.js 匯入 skipIf，傳入條件、類別與原因').toEqual([]);
});
