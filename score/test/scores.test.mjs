import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Validator } from '@cfworker/json-schema';
import schema from '../../web/schema/current_scores.schema.json' with { type: 'json' };
import entry from '../src/index.ts';
import config from '../wrangler.json' with { type: 'json' };
import { handleRead } from '../src/scores.ts';

const validator = new Validator(schema, '2020-12');
const origin = 'https://vstat.tw';
const preview = 'https://tommyyi0317.github.io';
const feedUrl = origin + '/push/matches.json';
const official = 'https://tvl.ctvba.org.tw';
const first = '2026-12-11T23:30:00Z';
const env = {
	SCORES_ORIGINS: [origin, preview].join(','), SCORES_ENABLED: true,
	SCORES_FETCH_SECONDS: 15, SCORES_READ_SECONDS: 15, SCORES_WINDOW_HOURS: 5, FEED_URL: feedUrl
};
function req(source = origin, path = '/scores', method = 'GET') {
	return new Request('https://score.vstat.tw' + path, { method, headers: source ? { Origin: source } : {} });
}

test('來源不符、缺來源、路徑或方法不符皆回空的 404', async () => {
	for (const request of [req('https://other.invalid'), req(null), req(origin, '/'), req(origin, '/scores', 'POST')]) {
		const res = await handleRead(request, env, {});
		assert.equal(res.status, 404);
		assert.equal(await res.text(), '');
		assert.equal(res.headers.get('Access-Control-Allow-Origin'), null);
		assert.equal(res.headers.get('Vary'), null);
	}
});

async function body(response, source = origin) {
	assert.equal(response.status, 200);
	assert.equal(response.headers.get('Access-Control-Allow-Origin'), source);
	assert.equal(response.headers.get('Vary'), 'Origin');
	assert.equal(response.headers.get('Cache-Control'), 'no-store');
	assert.equal(response.headers.get('Content-Type'), 'application/json; charset=utf-8');
	const value = await response.json();
	const result = validator.validate(value);
	assert.equal(result.valid, true, JSON.stringify(result.errors));
	return value;
}

test('開關關著不讀站上、官網或快取，兩個來源均可讀', async () => {
	for (const source of [origin, preview]) {
		const res = await handleRead(req(source), { ...env, SCORES_ENABLED: false }, {
			now: new Date(first), waitUntil: () => assert.fail('開關關閉時沒有官網請求要等')
		});
		const value = await body(res, source);
		assert.deepEqual(value.matches, []);
		assert.equal(value.next_read_seconds, null);
		assert.equal(Date.parse(value.generated_at), Date.parse(first));
	}
});

const page = name => readFileSync(new URL('../../tests/fixtures/' + name, import.meta.url), 'utf8');
const ongoing = page('match_pages/derived_set3_3_4.html');
const finished = page('match_game_sample.html');
const empty = page('match_game_unplayed_sample.html');
const match = { group: 'men', game_id: 351, date: '2026-12-12', start_time: '07:30',
	home: '主', away: '客', home_sets_won: null, away_sets_won: null, home_win_prob: null };

function setup(vars = {}) {
	const stored = new Map();
	const calls = [], logs = [], writes = [];
	let now;
	const state = {
		matches: [match], page: () => new Response(ongoing),
		feed: () => Response.json({ version: 1, cup_id: 22, generated_at: '2026-12-12T00:00:00+08:00',
			links: { men: '/men/', women: '/women/', both: '/matches/' }, matches: state.matches }),
		calls, logs, writes,
		async read(seconds = 0, colo, waitUntil = () => {}) {
			now = Date.parse(first) + seconds * 1000;
			const request = req();
			if (colo) request.cf = { colo };
			return body(await handleRead(request, { ...env, ...vars }, {
				now: new Date(now), waitUntil, log: line => logs.push(JSON.parse(line)),
				request: async (url, init) => {
					calls.push(url);
					return url === feedUrl ? state.feed(init) : state.page(url, init);
				},
				cache: {
					async match(key) {
						const item = stored.get(key);
						if (item && now < item.expires) return item.response.clone();
					},
					async put(key, response) {
						const ttl = Number(/^max-age=(\d+)$/.exec(response.headers.get('Cache-Control'))[1]);
						writes.push(ttl);
						stored.set(key, { response, expires: now + ttl * 1000 });
					}
				}
			}));
		}
	};
	return state;
}

for (const [label, feed] of [
	['連線失敗', () => { throw Error('offline'); }],
	['非 200', () => new Response(null, { status: 503 })],
	['非 JSON', () => new Response('<html>')],
	['格式錯誤', () => Response.json({ matches: [match] })]
]) {
	test('推播賽事檔' + label + '回空清單並安排再讀', async () => {
		const s = setup({ SCORES_READ_SECONDS: 33 });
		s.feed = feed;
		const value = await s.read();
		assert.deepEqual(value.matches, []);
		assert.equal(value.next_read_seconds, 33);
		assert.deepEqual(s.calls, [feedUrl]);
		assert.deepEqual(s.writes, []);
	});
}

test('依台北日期與五小時界線抓兩組賽事，只回有比分的場次', async () => {
	const s = setup();
	s.matches = [match, { ...match, group: 'women', start_time: '02:30' },
		...[{ start_time: '02:29' }, { start_time: null }, { start_time: '07:31' },
			{ date: '2026-12-11' }, { date: '2026-12-13' }, { home_sets_won: 0, away_sets_won: 3 }]
			.map((fields, i) => ({ ...match, ...fields, game_id: i + 1 }))];
	const value = await s.read();
	assert.deepEqual(s.calls, [feedUrl, official + '/game/351', official + '/wgame/351']);
	assert.deepEqual(value.matches.map(m => [m.group, m.game_id]), [['men', 351], ['women', 351]]);
	assert.deepEqual(value.matches[0].sets, [[25, 20], [20, 25], [3, 4]]);
	assert.deepEqual(value.matches.map(m => [m.status, m.home_sets_won, m.away_sets_won, m.golden_set]),
		[['ongoing', 1, 1, false], ['ongoing', 1, 1, false]]);
	assert.equal(Date.parse(value.matches[0].fetched_at), Date.parse(first));
	assert.equal(value.next_read_seconds, 15);
	assert.deepEqual(s.writes, [60, 59400, 59400]);
});

test('只有台北明天的賽事時，不抓官網也不安排再讀', async () => {
	const s = setup();
	s.matches = [{ ...match, date: '2026-12-13' }];
	const value = await s.read();
	assert.deepEqual(s.calls, [feedUrl]);
	assert.deepEqual(value.matches, []);
	assert.equal(value.next_read_seconds, null);
});

test('台北午夜後不再抓昨天晚場，即使開賽未滿五小時', async () => {
	const s = setup();
	s.matches = [{ ...match, date: '2026-12-11', start_time: '22:00' }];
	const seconds = (Date.parse('2026-12-12T00:30:00+08:00') - Date.parse(first)) / 1000;
	const value = await s.read(seconds);
	assert.deepEqual(s.calls, [feedUrl]);
	assert.deepEqual(value.matches, []);
	assert.equal(value.next_read_seconds, null);
});

test('設定的時窗與尚未開賽的下一次讀取', async () => {
	const s = setup({ SCORES_WINDOW_HOURS: 1 });
	s.matches = [{ ...match, start_time: '06:29' }, { ...match, game_id: 352, start_time: '18:00' }];
	assert.equal((await s.read()).next_read_seconds, 15);
	assert.deepEqual(s.calls, [feedUrl]);
	s.matches = [{ ...match, start_time: '06:29' }];
	assert.equal((await s.read(60)).next_read_seconds, null);
});

for (const seconds of [2, 23]) {
	test('抓取與讀取間隔設定 ' + seconds + ' 秒，至少十五秒', async () => {
		const s = setup({ SCORES_FETCH_SECONDS: seconds, SCORES_READ_SECONDS: seconds });
		const interval = Math.max(15, seconds);
		const a = await s.read();
		assert.equal(a.next_read_seconds, interval);
		assert.deepEqual((await s.read(interval - 1)).matches, a.matches);
		assert.deepEqual(s.calls, [feedUrl, official + '/game/351']);
		const b = await s.read(interval);
		assert.deepEqual(s.calls, [feedUrl, official + '/game/351', official + '/game/351']);
		assert.equal(Date.parse(b.matches[0].fetched_at), Date.parse(first) + interval * 1000);
	});
}

test('官網打完後保留最後比分，推播賽事檔已有賽果或超過時窗仍可讀', async () => {
	const s = setup();
	s.page = () => new Response(finished);
	const result = await s.read();
	assert.equal(result.matches[0].status, 'finished');
	assert.equal(result.next_read_seconds, null);
	assert.deepEqual(s.logs, [{ match: 'game/351', status: 200, parsed: true, state: 'finished',
		sets: [[25, 20], [25, 20], [25, 20]], colo: null, duration_ms: s.logs[0].duration_ms }]);
	assert.deepEqual((await s.read(15)).matches, result.matches);
	s.matches = [{ ...match, home_sets_won: 3, away_sets_won: 0 }];
	assert.deepEqual((await s.read(60)).matches, result.matches);
	assert.deepEqual((await s.read(6 * 3600)).matches, result.matches);
	assert.deepEqual(s.calls, [feedUrl, official + '/game/351', feedUrl, feedUrl]);
});

test('首局零比零時回傳進行中的賽事', async () => {
	const s = setup();
	s.page = () => new Response(page('match_pages/game_351_set1_0_0.html'));
	const { matches } = await s.read();
	assert.deepEqual(matches.map(m => [m.game_id, m.status, m.sets, m.home_sets_won, m.away_sets_won]),
		[[351, 'ongoing', [[0, 0]], 0, 0]]);
});

test('官網向下更正比分後回傳更正的局分', async () => {
	const s = setup();
	s.page = () => new Response(ongoing.replace('<td>3</td>', '<td>8</td>'));
	assert.deepEqual((await s.read()).matches[0].sets, [[25, 20], [20, 25], [8, 4]]);
	s.page = () => new Response(ongoing.replace('<td>3</td>', '<td>7</td>'));
	assert.deepEqual((await s.read(16)).matches[0].sets, [[25, 20], [20, 25], [7, 4]]);
});

for (const [label, reply, status, parsed, state = null, sets = null] of [
	['403', () => new Response(null, { status: 403 }), 403, false],
	['500', () => new Response(null, { status: 500 }), 500, false],
	...[403, 500].map(status => [status + ' 帶正常賽事頁', () => new Response(finished, { status }), status, false]),
	['封鎖頁', () => new Response('<title>Access denied</title>'), 200, false],
	['無比分表', () => new Response('<div class="game_header">Game 351</div>'), 200, false],
	['逾時', () => { throw new DOMException('逾時', 'TimeoutError'); }, null, false],
	['比分空白', () => new Response(empty), 200, true, 'unplayed', []]
]) {
	test('官網' + label + '保留舊比分與時間，間隔內不重抓並記錄結果', async () => {
		const s = setup();
		const a = await s.read();
		s.page = reply;
		assert.deepEqual((await s.read(15, 'TPE')).matches, a.matches);
		assert.deepEqual((await s.read(29)).matches, a.matches);
		assert.deepEqual(s.calls, [feedUrl, official + '/game/351', official + '/game/351']);
		assert.equal(s.logs.length, 2);
		const line = s.logs[1];
		assert.ok(Number.isFinite(line.duration_ms) && line.duration_ms >= 0);
		assert.deepEqual(line, { match: 'game/351', status, parsed, state, sets, colo: 'TPE', duration_ms: line.duration_ms });
		assert.deepEqual(s.logs[0], { match: 'game/351', status: 200, parsed: true, state: 'ongoing',
			sets: [[25, 20], [20, 25], [3, 4]], colo: null, duration_ms: s.logs[0].duration_ms });
	});
	test('第一次讀到' + label + '沒有比分且間隔內不重抓', async () => {
		const s = setup();
		s.page = reply;
		const result = await s.read();
		assert.deepEqual(result.matches, []);
		assert.equal(result.next_read_seconds, 15);
		assert.equal(s.logs[0].parsed, parsed);
		assert.deepEqual((await s.read(14)).matches, []);
		assert.deepEqual(s.calls, [feedUrl, official + '/game/351']);
	});
}

test('站上已有賽果便停止抓取，保留先前的局分', async () => {
	const s = setup();
	const result = await s.read();
	s.matches = [{ ...match, home_sets_won: 1, away_sets_won: 3 }];
	const after = await s.read(60);
	assert.deepEqual(after.matches, result.matches);
	assert.equal(after.next_read_seconds, null);
	assert.deepEqual(s.calls, [feedUrl, official + '/game/351', feedUrl]);
});

test('同時兩次讀取只向官網要一次，結束後可以再抓', async () => {
	const s = setup();
	const gate = Promise.withResolvers();
	const started = Promise.withResolvers();
	s.page = async () => {
		started.resolve();
		await gate.promise;
		return new Response(ongoing);
	};
	const tasks = [];
	const owner = s.read(0, 'TPE', promise => tasks.push(promise));
	await started.promise;
	const waiting = s.read(0, 'TPE', () => assert.fail('共用結果的讀取不應呼叫 waitUntil'));
	const both = Promise.all([owner, waiting]);
	setImmediate(gate.resolve);
	const [a, b] = await both;
	assert.deepEqual(a, b);
	assert.equal(tasks.length, 1);
	assert.ok(tasks[0] instanceof Promise);
	await tasks[0];
	await s.read(14, 'TPE', () => assert.fail('間隔內不應呼叫 waitUntil'));
	assert.equal(s.calls.filter(url => url.startsWith(official)).length, 1);
	assert.equal(s.logs.length, 1);
	await s.read(15);
	assert.equal(s.logs.length, 2);
});

test('設定檔的開關是布林值，寫成字串會打不開', () => {
	assert.equal(typeof config.vars.SCORES_ENABLED, 'boolean');
});

test('開關關著時正式入口回空清單', async () => {
	const value = await body(await entry.fetch(req(), { ...config.vars, SCORES_ENABLED: false }));
	assert.deepEqual(value.matches, []);
	assert.equal(value.next_read_seconds, null);
});

test('官網請求帶每日更新使用的瀏覽器標頭', async () => {
	const s = setup();
	let sent, signal;
	s.page = (url, init) => {
		sent = new Headers(init.headers);
		signal = init.signal;
		return new Response(ongoing);
	};
	await s.read();
	assert.ok(signal instanceof AbortSignal);
	assert.equal(sent.get('User-Agent'), 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36');
});

for (const setting of [undefined, 'abc']) {
	test('抓取間隔 ' + setting + ' 時，第十五秒再抓', async () => {
		const s = setup({ SCORES_FETCH_SECONDS: setting });
		await s.read();
		await s.read(14);
		assert.deepEqual(s.calls, [feedUrl, official + '/game/351']);
		await s.read(15);
		assert.deepEqual(s.calls, [feedUrl, official + '/game/351', official + '/game/351']);
	});
}

for (const [setting, expected] of [[15.5, 15], [undefined, 15], [23.9, 23]]) {
	test('讀取間隔 ' + setting + ' 時回傳 ' + expected + ' 秒', async () => {
		const s = setup({ SCORES_READ_SECONDS: setting });
		assert.equal((await s.read()).next_read_seconds, expected);
	});
}

test('推播賽事檔請求帶逾時訊號，逾時回空清單並安排再讀', async () => {
	const s = setup({ SCORES_READ_SECONDS: 25 });
	let signal;
	s.feed = init => {
		signal = init?.signal;
		throw new DOMException('逾時', 'TimeoutError');
	};
	const value = await s.read();
	assert.ok(signal instanceof AbortSignal);
	assert.deepEqual(value.matches, []);
	assert.equal(value.next_read_seconds, 25);
	assert.deepEqual(s.calls, [feedUrl]);
});

test('讀取當日全部賽事', async () => {
	const s = setup();
	s.matches = Array.from({ length: 16 }, (_, i) => ({ ...match, game_id: i + 1 }));
	assert.deepEqual((await s.read()).matches.map(m => m.game_id), s.matches.map(m => m.game_id));
});
