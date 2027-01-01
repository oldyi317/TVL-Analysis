import { type Page } from '@playwright/test';
import {
	BASE,
	currentMatches,
	currentSeason as current,
	firstCurrentMensPlayer,
	topBar,
	skipIf,
	expect,
	test
} from './helpers.js';
import { isPlayed } from '../src/lib/match.js';

const menMatches = currentMatches('men', { requireGroup: true });
const game = menMatches.find(isPlayed);
const month = game?.date.slice(0, 7);
const player = firstCurrentMensPlayer();

const group = `${BASE}/${current}/men`;
const gameUrl = `${group}/matches/${game?.game_id}/`;
const teamUrl = `${group}/teams/${game?.home_team_id}/`;
const playerUrl = `${group}/players/${player?.player_id}/`;

test.beforeEach(() => {
	skipIf(!game || !player, '季節', '本季男子組還沒有已完賽場次或報名球員');
});

const backButton = (page: Page) => topBar(page).getByRole('link', { name: '返回' });
const brand = (page: Page) => topBar(page).getByRole('link', { name: 'VStat 企排' });

test.describe('手機頂部列左側', () => {
	for (const [name, url] of [
		['單場頁', gameUrl],
		['球隊頁', teamUrl],
		['球員頁', playerUrl]
	]) {
		test(`${name}是返回鈕，沒有站名，觸控目標至少 44px`, async ({ page }) => {
			await page.goto(url);
			await expect(backButton(page)).toBeVisible();
			await expect(brand(page)).toHaveCount(0);
			const box = (await backButton(page).boundingBox())!;
			expect(box.width).toBeGreaterThanOrEqual(44);
			expect(box.height).toBeGreaterThanOrEqual(44);
		});
	}

	for (const [name, url] of [
		['賽季首頁', `${group}/`],
		['賽事列表', `${group}/matches/`],
		['球隊列表', `${group}/teams/`],
		['歷史紀錄', `${BASE}/records/men/`]
	]) {
		test(`${name}是站名，沒有返回鈕`, async ({ page }) => {
			await page.goto(url);
			await expect(brand(page)).toBeVisible();
			await expect(backButton(page)).toHaveCount(0);
		});
	}
});

test.describe('返回鈕去哪裡', () => {
	test('從賽事列表點進單場頁，返回到賽事列表', async ({ page }) => {
		await page.goto(`${group}/matches/`);
		await page.locator(`.card-link[href$="/matches/${game?.game_id}/"]`).click();
		await expect(page).toHaveURL(gameUrl);
		await backButton(page).click();
		await expect(page).toHaveURL(`${group}/matches/`);
	});

	test('從球隊頁點進單場頁，返回到那個球隊頁', async ({ page }) => {
		await page.goto(teamUrl);
		const card = page.locator('.card-link').first();
		const href = await card.getAttribute('href');
		await card.click();
		await expect(page).toHaveURL(href!);
		await backButton(page).click();
		await expect(page).toHaveURL(teamUrl);
	});

	for (const [name, url, target] of [
		['單場頁到賽事列表的該月份', gameUrl, `${group}/matches/#m-${month}`],
		['球隊頁到球隊列表', teamUrl, `${group}/teams/`],
		['球員頁到球員列表', playerUrl, `${group}/players/`]
	]) {
		// 沒有站內上一頁時返回鈕走原生 href
		test(`直接開啟${name}`, async ({ page }) => {
			await page.goto(url);
			await backButton(page).click();
			await expect(page).toHaveURL(target);
		});
	}

	// 展開只改寫這筆瀏覽紀錄的 state，不算站內多走了一頁
	test('直接開啟球隊頁，展開賽事後返回到球隊列表', async ({ page }) => {
		await page.goto(teamUrl);
		await page.getByRole('button', { name: /^展開全部/ }).click();
		await expect(page.getByRole('button', { name: '收合' })).toBeVisible();
		await backButton(page).click();
		await expect(page).toHaveURL(`${group}/teams/`);
	});

	test('直接開啟球隊頁，展開賽事、進單場頁再按瀏覽器上一頁後，返回到球隊列表', async ({ page }) => {
		await page.goto(teamUrl);
		await page.getByRole('button', { name: /^展開全部/ }).click();
		await page.locator('.card-link').first().click();
		await expect(page).toHaveURL(new RegExp(`${group}/matches/\\d+/$`));
		await page.goBack();
		await expect(page.getByRole('button', { name: '收合' })).toBeVisible();
		await backButton(page).click();
		await expect(page).toHaveURL(`${group}/teams/`);
	});

	test('單場頁重新整理後返回到賽事列表的該月份', async ({ page }) => {
		await page.goto(`${group}/matches/`);
		await page.locator(`.card-link[href$="/matches/${game?.game_id}/"]`).click();
		await expect(page).toHaveURL(gameUrl);
		await page.reload();
		await backButton(page).click();
		await expect(page).toHaveURL(`${group}/matches/#m-${month}`);
	});
});

test.describe('內文的列表連結', () => {
	const links: [string, string, string][] = [
		['賽事列表', gameUrl, `${group}/matches/#m-${month}`],
		['球隊列表', teamUrl, `${group}/teams/`],
		['球員列表', playerUrl, `${group}/players/`]
	];

	for (const [name, url] of links) {
		test(`手機看不到「${name}」`, async ({ page }) => {
			await page.goto(url);
			await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
			await expect(page.getByRole('link', { name, exact: true })).toHaveCount(0);
		});
	}

	for (const [name, url, href] of links) {
		test(`1280 寬看得到「${name}」，連到 ${href}`, async ({ page }) => {
			await page.setViewportSize({ width: 1280, height: 900 });
			await page.goto(url);
			const link = page.getByRole('link', { name, exact: true });
			await expect(link).toBeVisible();
			await expect(link).toHaveAttribute('href', href);
		});
	}
});
