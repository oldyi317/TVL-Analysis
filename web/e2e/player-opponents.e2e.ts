import { readdirSync, readFileSync } from 'node:fs';
import type { Page } from '@playwright/test';
import { BASE, expect, test } from './helpers.js';

const NAME = '對各隊數據';
const SEASON = '2025-26';
// 打完的賽季；歷年累計比這一季多出解散或沒再對到的球隊
const PLAYER = `${BASE}/${SEASON}/men/players/72/`;
const OPPONENT = '屏東台電';

const LABELS = [
	'總得分',
	'攻擊得分',
	'攻擊成功率',
	'攔網得分',
	'發球得分',
	'發球得分率',
	'接發球到位率',
	'防守到位率',
	'舉球到位率'
];

// 窄版是卡片清單、寬版是表；藏起來的那一個不在無障礙樹裡
const cards = (page: Page) => page.getByRole('list', { name: new RegExp(`^${NAME}`) });
const table = (page: Page) => page.getByRole('table', { name: new RegExp(`^${NAME}`) });
const button = (page: Page, name: string) =>
	page.getByRole('group', { name: `${NAME}的範圍` }).getByRole('button', { name, exact: true });
const card = (page: Page, opponent: string) =>
	cards(page)
		.getByRole('listitem')
		.filter({ has: page.getByRole('link', { name: opponent, exact: true }) });
const stat = (page: Page, opponent: string, label: string) =>
	card(page, opponent)
		.locator('dl > div')
		.filter({ has: page.locator('dt').getByText(label, { exact: true }) });
const cardTexts = (page: Page) => cards(page).getByRole('listitem').allInnerTexts();

// 整頁超出幾像素，以及卡片與每一格裡超出最多的那一個
const overflow = async (page: Page) => ({
	page: await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth),
	card: await cards(page).evaluate((list) =>
		Math.max(...Array.from(list.querySelectorAll('li, dt, dd'), (e) => e.scrollWidth - e.clientWidth))
	)
});

async function expectView(page: Page, view: 'season' | 'all') {
	await expect(button(page, SEASON)).toHaveAttribute('aria-pressed', String(view === 'season'));
	await expect(button(page, '歷年累計')).toHaveAttribute('aria-pressed', String(view === 'all'));
}

test('卡片的出賽與得分等於逐場紀錄中那個對手的加總，場均得分是兩者相除', async ({ page }) => {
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
	const points = against.reduce((sum, game) => sum + game.points, 0);

	await expect(card(page, OPPONENT).getByText(`出賽 ${against.length} 場`, { exact: true })).toBeVisible();
	const total = stat(page, OPPONENT, '總得分');
	await expect(total.locator('.value')).toHaveText(String(points));
	const note = total.locator('small');
	await expect(note).toHaveText(/^場均 \d+(\.\d{1,2})?$/);
	const average = Number((await note.innerText()).replace('場均 ', ''));
	// 匯出器的進位方式與 toFixed 在 .5 邊界不同，比容差
	expect(Math.abs(average - points / against.length)).toBeLessThanOrEqual(0.005 + 1e-9);
});

test('375px 每個對手一張卡片，不用點開就看得到九項與附註', async ({ page }) => {
	await page.setViewportSize({ width: 375, height: 812 });
	await page.goto(PLAYER);
	await expect(cards(page).getByRole('listitem').first()).toBeVisible();
	expect(await cards(page).getByRole('listitem').count()).toBeGreaterThan(1);
	await expect(card(page, OPPONENT).locator('dt')).toHaveText(LABELS);
	for (const dd of await card(page, OPPONENT).locator('dd').all()) await expect(dd).toBeVisible();
	for (const label of ['總得分', '攻擊得分', '攔網得分', '發球得分'])
		await expect(stat(page, OPPONENT, label).locator('small')).toHaveText(/^場均 [\d.]+$/);
	await expect(stat(page, OPPONENT, '攻擊成功率').locator('.value')).toHaveText(/^[\d.]+%/);
	await expect(stat(page, OPPONENT, '攻擊成功率').locator('small')).toHaveText(/^\d+／\d+$/);
	// 舉球 0 次：沒有比率也沒有附註
	await expect(stat(page, OPPONENT, '舉球到位率').locator('.value')).toHaveText('—');
	await expect(stat(page, OPPONENT, '舉球到位率').locator('small')).toHaveCount(0);
	await expect(cards(page).getByRole('button')).toHaveCount(0);
	await expect(table(page)).toHaveCount(0);

	const low = cards(page).locator('.value.low-sample').first();
	await expect(low).toHaveText(/%（次數不到 10 次）$/);
	const color = (locator: typeof low) => locator.evaluate((element) => getComputedStyle(element).color);
	expect(await color(low)).not.toBe(await color(stat(page, OPPONENT, '總得分').locator('.value')));
});

test('切到歷年累計後內容換掉，切回來恢復；逐場紀錄的展開狀態不受影響', async ({ page }) => {
	await page.goto(PLAYER);
	await expectView(page, 'season');
	await expect(cards(page).getByRole('listitem').first()).toBeVisible();
	const season = await cardTexts(page);
	const logToggle = page.getByRole('table', { name: '逐場紀錄' }).getByRole('button').first();
	await logToggle.click();
	await expect(logToggle).toHaveAttribute('aria-expanded', 'true');

	await button(page, '歷年累計').click();
	await expectView(page, 'all');
	await expect.poll(() => cardTexts(page)).not.toEqual(season);

	await button(page, SEASON).click();
	await expectView(page, 'season');
	await expect.poll(() => cardTexts(page)).toEqual(season);
	await expect(logToggle).toHaveAttribute('aria-expanded', 'true');
});

test('卡片的隊名連到同一季的球隊頁', async ({ page }) => {
	await page.goto(PLAYER);
	const link = card(page, OPPONENT).getByRole('link');
	await expect(link).toHaveAttribute('href', new RegExp(`/${SEASON}/men/teams/\\d+/$`));
	expect((await link.boundingBox())!.height).toBeGreaterThanOrEqual(44);
	await link.click();
	await expect(page).toHaveURL(new RegExp(`/${SEASON}/men/teams/\\d+/$`));
	await expect(page.getByRole('heading', { level: 1 })).toContainText(OPPONENT);
});

test('375px 寬的過去賽季球員頁，兩種檢視都不橫向溢出', async ({ page }) => {
	await page.setViewportSize({ width: 375, height: 812 });
	await page.goto(PLAYER);
	await expect(cards(page)).toBeVisible();
	expect(await overflow(page)).toEqual({ page: 0, card: 0 });
	await button(page, '歷年累計').click();
	await expectView(page, 'all');
	expect(await overflow(page)).toEqual({ page: 0, card: 0 });
});

test('寬版是一張十一欄的表、沒有卡片，兩種檢視都不橫向溢出', async ({ page }) => {
	await page.setViewportSize({ width: 1280, height: 900 });
	await page.goto(PLAYER);
	await expect(table(page).locator('thead th')).toHaveText(['對手', '出賽', ...LABELS]);
	await expect(table(page).getByRole('link', { name: OPPONENT, exact: true })).toBeVisible();
	await expect(cards(page)).toHaveCount(0);
	const scroll = () => table(page).evaluate((t) => t.parentElement!.scrollWidth - t.parentElement!.clientWidth);
	expect(await scroll()).toBe(0);
	await button(page, '歷年累計').click();
	await expectView(page, 'all');
	expect(await scroll()).toBe(0);
});

test('還沒對過的球隊，卡片只有隊名與「還沒對過」，比對過的卡片矮', async ({ page }) => {
	await page.setViewportSize({ width: 375, height: 812 });
	// 打完的賽季，這名球員有兩隊沒對過
	await page.goto(`${BASE}/2020-21/women/players/435/`);
	const items = cards(page).getByRole('listitem');
	const faced = items.filter({ has: page.locator('dl') }).first();
	await expect(faced.locator('dt')).toHaveText(LABELS);
	const unplayed = items.filter({ hasText: '還沒對過' }).first();
	await expect(unplayed).toHaveText(/^\s*\S+\s*還沒對過\s*$/);
	await expect(unplayed.locator('dl')).toHaveCount(0);
	const link = unplayed.getByRole('link');
	expect((await link.boundingBox())!.height).toBeGreaterThanOrEqual(44);
	expect((await unplayed.boundingBox())!.height).toBeLessThan((await faced.boundingBox())!.height / 2);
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
