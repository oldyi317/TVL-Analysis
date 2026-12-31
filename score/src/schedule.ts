import { Validator, type Schema } from '@cfworker/json-schema';
import schema from '../../web/schema/push_matches.schema.json' with { type: 'json' };
import { taipeiTime } from '../../push/src/time.ts';

export const feedSchema = new Validator(schema as Schema, '2020-12');

export interface Env {
	SCORES_ENABLED: boolean;
	SCORES_ORIGINS: string;
	SCORES_FETCH_SECONDS: number;
	SCORES_READ_SECONDS: number;
	SCORES_WINDOW_HOURS: number;
	FULL_TIME: string;
	SLIM_TIMES: string;
	FEED_URL: string;
	GITHUB_REPO: string;
	GITHUB_WORKFLOW: string;
	DRY_RUN: boolean;
	TRACE_TIME: string;
	TRACE_WORKFLOW: string;
	GITHUB_TOKEN: string;
}

async function hasMatches(date: string, url: string, request: typeof fetch): Promise<boolean> {
	try {
		const response = await request(url);
		if (!response.ok) return true;
		const feed = await response.json<{ matches: { date: string }[] }>();
		return !feedSchema.validate(feed).valid || feed.matches.some(match => match.date === date);
	} catch {
		return true;
	}
}

async function dispatch(workflow: string, inputs: object | undefined, env: Env, request: typeof fetch): Promise<void> {
	const url = `https://api.github.com/repos/${env.GITHUB_REPO}/actions/workflows/${workflow}/dispatches`;
	const options = {
		method: 'POST',
		headers: {
			Authorization: `Bearer ${env.GITHUB_TOKEN}`,
			Accept: 'application/vnd.github+json',
			'Content-Type': 'application/json',
			'User-Agent': 'tvl-score',
			'X-GitHub-Api-Version': '2026-03-10'
		},
		body: JSON.stringify({ ref: 'main', inputs })
	};
	for (let attempt = 1; attempt <= 3; attempt++) {
		const response = await request(url, options);
		if (response.ok) return;
		if (attempt === 3) throw new Error(`GitHub workflow dispatch 回應 ${response.status}`);
	}
}

export async function runMinute(now: Date, env: Env, request = fetch): Promise<void> {
	const { date, minutes } = taipeiTime(now);
	const hhmm = [Math.floor(minutes / 60), minutes % 60].map(n => String(n).padStart(2, '0')).join(':');
	const full = hhmm === env.FULL_TIME;
	const slim = !full && env.SLIM_TIMES.split(',').includes(hhmm);
	const trace = hhmm === env.TRACE_TIME;
	if (!full && !slim && !trace) return;
	// 整包每天啟動，不看賽事；精簡版與比分紀錄只在比賽日
	const matchDay = (slim || trace) && await hasMatches(date, env.FEED_URL, request);

	const starts: [string, object | undefined][] = [];
	if (full || (slim && matchDay)) {
		starts.push([env.GITHUB_WORKFLOW, { mode: full ? 'full' : 'slim', ...(env.DRY_RUN && { dry_run: true }) }]);
	}
	if (trace && matchDay) starts.push([env.TRACE_WORKFLOW, env.DRY_RUN ? { dry_run: true } : undefined]);

	// 一支啟動失敗不能擋住另一支，都試過才拋錯
	const errors: unknown[] = [];
	for (const [workflow, inputs] of starts) {
		try {
			await dispatch(workflow, inputs, env, request);
		} catch (error) {
			errors.push(error);
		}
	}
	if (errors.length) throw errors[0];
}
