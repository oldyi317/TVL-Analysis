import { readdirSync, readFileSync } from 'node:fs';
import type { Page } from '@playwright/test';
import { BASE, expect, test } from './helpers.js';

const NAME = '對各隊數據';
const SEASON = '2025-26';
// 打完的賽季；歷年累計比這一季多出解散或沒再對到的球隊
const PLAYER = `${BASE}/${SEASON}/men/players/72/`;
const OPPONENT = '屏東台電';

const splits = (page: Page) => page.getByRole('table', { name: new RegExp(`^${NAME}`) });
const button = (page: Page, name: string) =>
	page.getByRole('group', { name: `${NAME}的範圍` }).getByRole('button', { name, exact: true });
const splitRow = (page: Page, opponent: string) =>
	splits(page)
		.locator('tbody tr.main')
		.filter({ has: page.getByRole('link', { name: opponent, exact: true }) });
const mainRows = (page: Page) =>
	splits(page)
		.locator('tbody tr.main')
		.evaluateAll((rows) => rows.map((row) => Array.from(row.children, (cell) => cell.textContent!.trim())));

// 整頁與表格卡片各超出幾像素
const overflow = async (page: Page) => ({
	page: await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth),
	card: await splits(page).evaluate((table) => table.parentElement!.scrollWidth - table.parentElement!.clientWidth)
});

async function expectView(page: Page, view: 'season' | 'all') {
	await expect(button(page, SEASON)).toHaveAttribute('aria-pressed', String(view === 'season'));
	await expect(button(page, '歷年累計')).toHaveAttribute('aria-pressed', String(view === 'all'));
}

test('賽季檢視的出賽與得分等於逐場紀錄中那個對手的加總', async ({ page }) => {
	await page.goto(PLAYER);
	const log = page.getByRole('table', { name: '逐場紀錄' }).locator('tbody tr.main');
	await expect(log.first()).toBeVisible();
	const games = await log.evaluateAll((rows) =>
		rows.map((row) => ({
			opponent: row.querySelector('.opponent')!.firstChild!.textContent!.trim(),
			points: Number(row.querySelector('.points')!.textContent)
		}))
	);
	const against = games.filter((game) => game.opponent === OPPONENT);
	expect(against.length).toBeGreaterThan(1);

	const cells = splitRow(page, OPPONENT).locator('th, td');
	await expect(cells.nth(1)).toHaveText(String(against.length));
	await expect(cells.nth(2)).toHaveText(String(against.reduce((sum, game) => sum + game.points, 0)));
});

test('切到歷年累計後內容換掉，切回來恢復；逐場紀錄的展開狀態不受影響', async ({ page }) => {
	await page.goto(PLAYER);
	await expectView(page, 'season');
	const season = await mainRows(page);
	expect(season.length).toBeGreaterThan(0);
	const logToggle = page.getByRole('table', { name: '逐場紀錄' }).getByRole('button').first();
	await logToggle.click();
	await expect(logToggle).toHaveAttribute('aria-expanded', 'true');
	const toggle = splitRow(page, OPPONENT).getByRole('button');
	await toggle.click();
	await expect(toggle).toHaveAttribute('aria-expanded', 'true');

	await button(page, '歷年累計').click();
	await expectView(page, 'all');
	await expect.poll(() => mainRows(page)).not.toEqual(season);
	await expect(toggle).toHaveAttribute('aria-expanded', 'false');

	await button(page, SEASON).click();
	await expectView(page, 'season');
	await expect.poll(() => mainRows(page)).toEqual(season);
	await expect(logToggle).toHaveAttribute('aria-expanded', 'true');
});

test('賽季檢視的隊名連到同一季的球隊頁', async ({ page }) => {
	await page.goto(PLAYER);
	const link = splitRow(page, OPPONENT).getByRole('link');
	await expect(link).toHaveAttribute('href', new RegExp(`/${SEASON}/men/teams/\\d+/$`));
	await link.click();
	await expect(page).toHaveURL(new RegExp(`/${SEASON}/men/teams/\\d+/$`));
	await expect(page.getByRole('heading', { level: 1 })).toContainText(OPPONENT);
});

test('375px 寬的過去賽季球員頁有這張表，兩種檢視都不橫向溢出', async ({ page }) => {
	await page.setViewportSize({ width: 375, height: 812 });
	await page.goto(PLAYER);
	await expect(splits(page)).toBeVisible();
	expect(await overflow(page)).toEqual({ page: 0, card: 0 });
	await button(page, '歷年累計').click();
	await expectView(page, 'all');
	expect(await overflow(page)).toEqual({ page: 0, card: 0 });
});

test('展開一列看得到五項明細與比率，不橫向溢出', async ({ page }) => {
	await page.setViewportSize({ width: 375, height: 812 });
	await page.goto(PLAYER);
	const toggle = splits(page).getByRole('button', { name: `對${OPPONENT}的詳細數據` });
	await toggle.click();
	await expect(toggle).toHaveAttribute('aria-expanded', 'true');
	const detail = splits(page).locator(`[id="${await toggle.getAttribute('aria-controls')}"]`);
	await expect(detail.locator('dt')).toHaveText(['攻擊次數', '發球次數', '接發球', '防守', '舉球']);
	// 舉球 0 次，沒有比率行
	await expect(detail.locator('.rate')).toHaveCount(4);
	await expect(detail.locator('.rate').first()).toHaveText(/^[\d.]+%$/);
	const low = detail.locator('.rate.low-sample');
	await expect(low).toHaveText(/%（次數不到 10 次）$/);
	const color = (locator: typeof low) => locator.evaluate((element) => getComputedStyle(element).color);
	expect(await color(low)).not.toBe(await color(detail.locator('.rate').first()));
	expect(await overflow(page)).toEqual({ page: 0, card: 0 });
});

test('對各隊數據的資料只寫進球員頁，不進任何瀏覽器程式檔', async ({ page }) => {
	const immutable = 'build/_app/immutable';
	const code = readdirSync(immutable, { recursive: true, encoding: 'utf8' }).filter((file) => file.endsWith('.js'));
	// 元件本身就讀 low_sample；資料檔被打包進去時，同一支程式檔還會帶鍵名 all_time
	const sources = code.map((file) => readFileSync(`${immutable}/${file}`, 'utf8'));
	const reading = sources.filter((source) => source.includes('low_sample'));
	expect(reading.length).toBeGreaterThan(0);
	expect(reading.filter((source) => source.includes('all_time'))).toEqual([]);

	const body = async (path: string) => {
		const response = await page.request.get(`${BASE}/${path}`);
		expect(response.ok(), path).toBe(true);
		return response.text();
	};
	expect(await body(`${SEASON}/men/players/72/`)).toContain('low_sample');
	for (const path of [`${SEASON}/men/teams/1/`, '']) expect(await body(path), path).not.toContain('low_sample');
});
