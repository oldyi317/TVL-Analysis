import { readdirSync, readFileSync } from 'node:fs';
import { expect, it } from 'vitest';

// TypeScript 會替一般匯入的 JSON 推斷整份字面型別，陣列元素兩兩比對，
// 型別檢查的時間隨列數平方成長（#351）。這三份只能經 #lib/server/data.js 以 ?raw 讀。
const TYPED_IMPORT = /(from|import\()\s*['"][^'"]*data\/(box_scores|player_advanced|player_opponents)\.json['"]/;

const sources = (dir: string) =>
	readdirSync(dir, { recursive: true, encoding: 'utf8' })
		.filter((f) => /\.(ts|svelte)$/.test(f))
		.map((f) => `${dir}/${f}`);

it('box_scores、player_advanced、player_opponents 三份 JSON 不以一般 JSON 匯入', () => {
	const offenders = [...sources('src'), ...sources('e2e')].filter((f) => TYPED_IMPORT.test(readFileSync(f, 'utf8')));
	expect(offenders).toEqual([]);
});
