import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { matchPageText, parseMatchPage } from '../src/matchPage.ts';

const fixtures = new URL('../../tests/fixtures/', import.meta.url);
const samples = JSON.parse(readFileSync(new URL('match_page_samples.json', fixtures)));
for (const { file, expected } of samples) {
	test(file, () => {
		assert.deepEqual(parseMatchPage(readFileSync(new URL(file, fixtures), 'utf8')), expected);
	});
}

for (const { file, expected } of samples) {
	test(file + '（從位元組讀）', () => {
		assert.deepEqual(parseMatchPage(matchPageText(readFileSync(new URL(file, fixtures)))), expected);
	});
}

test('真實頁面只解碼比分表所在的尾段', () => {
	const bytes = readFileSync(new URL('match_pages/wgame_293_set1_17_24.html', fixtures));
	const text = matchPageText(bytes);
	assert.ok(text.length < bytes.length / 4, String(text.length));
});

test('區塊標題落在尾段之前時改讀整份頁面', () => {
	const { file, expected } = samples.find(sample => sample.file.endsWith('wgame_280_golden_finished.html'));
	const html = readFileSync(new URL(file, fixtures), 'utf8').slice(100_000);
	const table = html.indexOf('<table', html.indexOf('game_header'));
	const moved = html.slice(0, table) + ' '.repeat(100_000) + html.slice(table);
	assert.deepEqual(parseMatchPage(matchPageText(new TextEncoder().encode(moved))), expected);
});
