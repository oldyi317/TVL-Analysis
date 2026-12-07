import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { parseMatchPage } from '../src/matchPage.ts';

const fixtures = new URL('../../tests/fixtures/', import.meta.url);
const samples = JSON.parse(readFileSync(new URL('match_page_samples.json', fixtures)));
for (const { file, expected } of samples) {
	test(file, () => {
		assert.deepEqual(parseMatchPage(readFileSync(new URL(file, fixtures), 'utf8')), expected);
	});
}
