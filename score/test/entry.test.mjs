import assert from 'node:assert/strict';
import test from 'node:test';
import * as entry from '../src/index.ts';

// workerd 對入口的其他 export 會在啟動時失敗（Incorrect type for map entry），單元測試本身抓不到
test('入口只 export default', () => {
	assert.deepEqual(Object.keys(entry), ['default']);
});

// workerd 的 fetch 被當成別的物件的方法呼叫時會丟 Illegal invocation；Node 不會，所以在這裡擋
test('入口呼叫 fetch 時不帶別的 this', async t => {
	const original = globalThis.fetch;
	const receivers = [];
	globalThis.fetch = function () {
		receivers.push(this);
		return Promise.resolve(new Response(null, { status: 503 }));
	};
	globalThis.caches = { default: { match: async () => undefined, put: async () => {} } };
	t.after(() => {
		globalThis.fetch = original;
		delete globalThis.caches;
	});
	await entry.default.fetch(
		new Request('https://score.vstat.tw/scores', { headers: { Origin: 'https://vstat.tw' } }),
		{ SCORES_ORIGINS: 'https://vstat.tw', SCORES_ENABLED: true, SCORES_READ_SECONDS: 15, FEED_URL: 'https://vstat.tw/push/matches.json' },
		{ waitUntil() {} }
	);
	assert.deepEqual(receivers, [undefined]);
});
