import { parseFeed } from '../../push/src/feed.ts';
import type { Feed, FeedMatch } from '../../push/src/types.ts';
import { taipeiTime } from '../../push/src/time.ts';
import { matchPageText, parseMatchPage } from './matchPage.ts';
import type { Env } from './schedule.ts';

interface Deps {
	now: Date;
	request: typeof fetch;
	cache: Pick<Cache, 'match' | 'put'>;
	log: (line: string) => void;
	waitUntil: (promise: Promise<unknown>) => void;
}

function timestamp(now: Date) {
	return new Date(now.getTime() + 8 * 3600_000).toISOString().replace('Z', '+08:00');
}

const MIN_INTERVAL_SECONDS = 15;
// 對外請求沒有預設逾時，waitUntil 在斷線後最多延長 30 秒。
const REQUEST_TIMEOUT_MS = 10_000;

function intervalSeconds(value: number): number {
	return Number.isFinite(value) ? Math.max(MIN_INTERVAL_SECONDS, Math.floor(value)) : MIN_INTERVAL_SECONDS;
}

async function cached<T>(deps: Deps, key: string): Promise<T | null> {
	try {
		const hit = await deps.cache.match(key);
		return hit ? await hit.json<T>() : null;
	} catch {
		return null;
	}
}

async function store(deps: Deps, key: string, data: unknown, seconds: number) {
	try {
		await deps.cache.put(key, Response.json(data, { headers: { 'Cache-Control': 'max-age=' + seconds } }));
	} catch {
		// 快取可能寫不進去，這次讀到的比分仍可回給頁面。
	}
}

async function readFeed(env: Env, deps: Deps, key: string) {
	const hit = await cached<Feed>(deps, key);
	if (hit) return hit;
	try {
		const res = await deps.request(env.FEED_URL, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
		if (res.status !== 200) return null;
		// 用 schema 驗整份賽事檔在 Cloudflare 上一次要 10–24 毫秒，超過每次 10 毫秒的 CPU 時間（#398），改用發送服務手寫的檢查。
		const feed = parseFeed(await res.json());
		if (feed) await store(deps, key, feed, 60);
		return feed;
	} catch {
		return null;
	}
}

// 出處為 src/utils/constants.py 的 EXT_HEADERS，官網讀取標頭兩邊要一起改。
const headers = {
	'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
};

type Score = NonNullable<ReturnType<typeof parseMatchPage>> & Pick<FeedMatch, 'game_id' | 'group'> & { fetched_at: string };
interface RecordOfMatch {
	attempt: number;
	score: Score | null;
}

interface MatchCache {
	key: string;
	ttl: number;
	colo: string | null;
}

const pending = new Map<string, Promise<RecordOfMatch>>();

async function refresh(match: FeedMatch, deps: Deps, previous: Score | null, cache: MatchCache) {
	const path = (match.group === 'men' ? 'game/' : 'wgame/') + match.game_id;
	let score = previous;
	const started = Date.now();
	let status: number | null = null;
	let parsed: ReturnType<typeof parseMatchPage> = null;
	try {
		const response = await deps.request('https://tvl.ctvba.org.tw/' + path, {
			headers, signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS)
		});
		status = response.status;
		if (status === 200) parsed = parseMatchPage(matchPageText(new Uint8Array(await response.arrayBuffer())));
		if (parsed && parsed.status !== 'unplayed') {
			score = { ...parsed, group: match.group, game_id: match.game_id, fetched_at: timestamp(deps.now) };
		}
	} catch {
		// 即使這次讀不到頁面，也要記下嘗試時間，免得每個讀取都再打官網。
	}
	deps.log(JSON.stringify({
		match: path, status, duration_ms: Date.now() - started, parsed: parsed !== null,
		state: parsed?.status ?? null, sets: parsed?.sets ?? null, colo: cache.colo
	}));
	const record = { attempt: deps.now.getTime(), score };
	await store(deps, cache.key, record, cache.ttl);
	return record;
}

function startTime(match: FeedMatch): number {
	return Date.parse(match.date + 'T' + match.start_time + ':00+08:00');
}

function shouldReadAgain(match: FeedMatch, record: RecordOfMatch | null, now: number, env: Env): boolean {
	return match.start_time !== null && match.home_sets_won === null && match.away_sets_won === null
		&& record?.score?.status !== 'finished' && now <= startTime(match) + env.SCORES_WINDOW_HOURS * 3600_000;
}

function shouldFetch(match: FeedMatch, record: RecordOfMatch | null, now: number, env: Env): boolean {
	return shouldReadAgain(match, record, now, env) && now >= startTime(match)
		&& (!record || now - record.attempt >= intervalSeconds(env.SCORES_FETCH_SECONDS) * 1000);
}

function refreshOnce(match: FeedMatch, deps: Deps, previous: Score | null, cache: MatchCache) {
	const existing = pending.get(cache.key);
	if (existing) return existing;
	const reading = refresh(match, deps, previous, cache).finally(() => pending.delete(cache.key));
	// 發起讀取的用戶端斷線時，延長這次工作，讓官網回應或逾時後的 finally 清掉共用項目。
	pending.set(cache.key, reading);
	deps.waitUntil(reading);
	return reading;
}

async function readToday(request: Request, env: Env, deps: Deps) {
	const base = new URL(request.url).origin + '/scores/cache/';
	const interval = intervalSeconds(env.SCORES_READ_SECONDS);
	const feed = await readFeed(env, deps, base + 'feed');
	if (!feed) return { matches: [], next_read_seconds: interval };
	const { date } = taipeiTime(deps.now);
	const now = deps.now.getTime();
	const ttl = Math.max(1, Math.ceil((Date.parse(date + 'T00:00:00+08:00') + 86400_000 - now) / 1000));
	const matches: Score[] = [];
	let next: number | null = null;
	const colo = typeof request.cf?.colo === 'string' ? request.cf.colo : null;
	const today = feed.matches.filter(match => match.date === date);
	for (const match of today) {
		const key = base + date + '/' + match.group + '/' + match.game_id;
		let record = await cached<RecordOfMatch>(deps, key);
		if (shouldFetch(match, record, now, env)) {
			record = await refreshOnce(match, deps, record?.score ?? null, { key, ttl, colo });
		}
		if (record?.score) matches.push(record.score);
		if (shouldReadAgain(match, record, now, env)) next = interval;
	}
	return { matches, next_read_seconds: next };
}

export async function handleRead(request: Request, env: Env, deps: Deps) {
	const origin = request.headers.get('Origin');
	if (request.method !== 'GET' || new URL(request.url).pathname !== '/scores' ||
		!origin || !env.SCORES_ORIGINS.split(',').includes(origin)) {
		return new Response(null, { status: 404 });
	}
	const result = env.SCORES_ENABLED === true ? await readToday(request, env, deps) : { matches: [], next_read_seconds: null };
	return Response.json({ version: 1, generated_at: timestamp(deps.now), ...result }, { headers: {
		'Access-Control-Allow-Origin': origin, 'Vary': 'Origin', 'Cache-Control': 'no-store',
		'Content-Type': 'application/json; charset=utf-8'
	} });
}
