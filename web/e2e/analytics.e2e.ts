import { readFileSync } from 'node:fs';
import { type Page } from '@playwright/test';
import { BASE, currentSeason, expect, switchGroup, test as base } from './helpers.js';
import { startSite, type Site } from './site-server.js';

const { version } = JSON.parse(readFileSync('build/_app/version.json', 'utf8'));
const ANALYTICS = /^https:\/\/([^/]+\.)?cloudflareinsights\.com\//;
const BEACON = 'script[data-cf-beacon]';
const BEACON_URL = 'https://static.cloudflareinsights.com/beacon.min.js';

const test = base.extend<{ site: Site }>({
	site: async ({}, use) => {
		const site = await startSite(BASE, version);
		await use(site);
		await site.close();
	}
});

// 讓瀏覽器把 vstat.tw 解析到本機的測試伺服器，頁面看到的 hostname 就是正式站；localhost 不受影響
test.use({ launchOptions: { args: ['--host-resolver-rules=MAP vstat.tw 127.0.0.1'] } });
const productionOrigin = (site: Site) => site.origin.replace('localhost', 'vstat.tw');

const stubAnalytics = async (page: Page) => {
	const requests: string[] = [];
	// 統計請求不放出去：測試不該讓正式站的數字多算
	await page.context().route(ANALYTICS, (route) => {
		requests.push(route.request().url());
		return route.fulfill({ contentType: 'text/javascript', body: '' });
	});
	return requests;
};

test('本機不送流量統計：開首頁再站內換頁，沒有對 cloudflareinsights.com 發出請求', async ({ page }) => {
	const requests: string[] = [];
	page.context().on('request', (request) => {
		if (ANALYTICS.test(request.url())) requests.push(request.url());
	});
	await page.goto(`${BASE}/`);
	await expect(page).toHaveURL(`${BASE}/${currentSeason}/men/`);
	await switchGroup(page, '女子', `${BASE}/${currentSeason}/women/`);
	await expect(page.locator(BEACON)).toHaveCount(0);
	expect(requests).toEqual([]);
});

test('hostname 是正式站：載入統計 script 並帶站台 token，站內換頁不重複載入', async ({ page, site }) => {
	const requests = await stubAnalytics(page);
	const origin = productionOrigin(site);
	await page.goto(`${origin}${BASE}/${currentSeason}/men/`);
	const beacon = page.locator(BEACON);
	await expect(beacon).toHaveAttribute('data-cf-beacon', '{"token":"0f61c0793292414da311bb4aa3bea43e"}');
	await expect(beacon).toHaveAttribute('type', 'module');
	await switchGroup(page, '女子', `${origin}${BASE}/${currentSeason}/women/`);
	await expect(beacon).toHaveCount(1);
	await expect.poll(() => requests).toEqual([BEACON_URL]);
});

// 兩個只負責轉址的入口：首頁（主畫面圖示從這裡啟動）與通知點下去開的 /matches/
for (const [entry, landing] of [
	['/', `/${currentSeason}/men/`],
	['/matches/', `/${currentSeason}/men/matches/`]
]) {
	test(`hostname 是正式站：從 ${entry} 進站，轉到分組頁之後才載入統計 script`, async ({ page, site }) => {
		const requests = await stubAnalytics(page);
		// 記下統計 script 被加進頁面當下的網址：還停在轉址頁就加，這一跳會被算成兩次瀏覽
		await page.addInitScript((selector) => {
			const seen: string[] = [];
			(window as unknown as { beaconAddedAt: string[] }).beaconAddedAt = seen;
			new MutationObserver(() => {
				if (seen.length === 0 && document.querySelector(selector)) seen.push(location.pathname);
			}).observe(document, { childList: true, subtree: true });
		}, BEACON);
		const origin = productionOrigin(site);
		await page.goto(`${origin}${BASE}${entry}`);
		await expect(page).toHaveURL(`${origin}${BASE}${landing}`);
		await expect(page.locator(BEACON)).toHaveCount(1);
		expect(await page.evaluate(() => (window as unknown as { beaconAddedAt: string[] }).beaconAddedAt)).toEqual([
			`${BASE}${landing}`
		]);
		await expect.poll(() => requests).toEqual([BEACON_URL]);
	});
}
