import { readFileSync } from 'node:fs';
import {
	BASE,
	currentMatches,
	currentSeason,
	findSeason,
	groupLink,
	openSeasonSheet,
	readJson,
	seasonSheet,
	seasonsData,
	topBar,
	expect,
	test
} from './helpers.js';
import { type APIRequestContext, type Locator, type Page } from '@playwright/test';
import { isPlayed } from '../src/lib/match.js';

// 開季初當季還沒有已完賽場次，退回最近一個有已完賽場次的賽季
const picked = findSeason('played');
const current = picked?.season ?? currentSeason;
const URL = `${BASE}/${current}/men/matches/`;
const menMatches: { date: string; game_id: number; sets: unknown[]; golden_set: number[] | null }[] =
	picked
		? readJson('matches').matches.find(
				(g: { cup_id: number; group: string }) => g.cup_id === picked.cupId && g.group === 'men'
			).matches
		: [];
const noPlayed = '所有賽季的男子組都沒有已完賽場次';
const monthCount = new Set(menMatches.map((m) => m.date.slice(0, 7))).size;

test('列表依月份分段、每張卡是連結、無橫向捲動', async ({ page }) => {
	test.skip(!picked, noPlayed);
	await page.goto(URL);
	await expect(page.getByRole('heading', { level: 1 })).toHaveText(`${current} 男子組 賽事`);
	const months = page.getByRole('navigation', { name: '月份' }).getByRole('link');
	expect(await months.count()).toBe(monthCount);
	const first = menMatches[0];
	await expect(page.getByRole('heading', { level: 2 }).first()).toHaveText(
		`${first.date.slice(0, 4)} 年 ${Number(first.date.slice(5, 7))} 月`
	);
	const cards = page.locator('.card-link');
	expect(await cards.count()).toBe(menMatches.length);
	await expect(cards.first()).toContainText(first.date);

	const overflow = await page.evaluate(
		() => document.documentElement.scrollWidth - document.documentElement.clientWidth
	);
	expect(overflow).toBeLessThanOrEqual(0);
});

test('月份跳轉：點最後一個月，該段標題進入畫面且 chip 標為當前', async ({ page }) => {
	test.skip(!picked, noPlayed);
	await page.goto(URL);
	const nav = page.getByRole('navigation', { name: '月份' });
	const last = nav.getByRole('link').last();
	const key = (await last.getAttribute('href'))!.replace('#m-', '');
	await last.click();
	await expect(page).toHaveURL(new RegExp(`#m-${key}$`));
	await expect(last).toHaveAttribute('aria-current', 'location');
	const heading = page.locator(`#h-${key}`);
	await expect(heading).toBeInViewport();
	const navBottom = (await nav.boundingBox())!.y + (await nav.boundingBox())!.height;
	expect((await heading.boundingBox())!.y).toBeGreaterThanOrEqual(navBottom);
});

test('黃金決勝局在卡片與詳情都標明', async ({ page }) => {
	test.skip(!picked, noPlayed);
	const golden = menMatches.find((m) => m.golden_set);
	test.skip(!golden, '用於比對的賽季男子組沒有黃金決勝局');
	await page.goto(URL);
	const card = page.locator(`.card-link[href$="/matches/${golden!.game_id}/"]`);
	await expect(card).toContainText(`黃金決勝局 ${golden!.golden_set![0]}-${golden!.golden_set![1]}`);
	await card.click();
	await expect(page).toHaveURL(new RegExp(`/matches/${golden!.game_id}/$`));
	await expect(page.getByRole('rowheader', { name: '黃金決勝局' })).toBeVisible();
});

test('點卡片進詳情：逐局比分表、桌面的返回連結', async ({ page }) => {
	test.skip(!picked, noPlayed);
	await page.setViewportSize({ width: 1280, height: 900 });
	const first = menMatches.find(isPlayed)!;
	await page.goto(URL);
	await page.locator(`.card-link[href$="/matches/${first.game_id}/"]`).click();
	await expect(page).toHaveURL(/\/matches\/\d+\/$/);
	await expect(page.getByRole('heading', { level: 1 })).toContainText('對');
	await expect(page.getByRole('rowheader', { name: '第 1 局' })).toBeVisible();
	await expect(page.getByRole('rowheader', { name: '合計' })).toBeVisible();
	expect(await page.getByRole('row').count()).toBeGreaterThanOrEqual(first.sets.length + 2);
	await page.getByRole('link', { name: '賽事列表' }).click();
	await expect(page).toHaveURL(new RegExp(`/matches/#m-${first.date.slice(0, 7)}$`));
});

test('詳情頁的組別與賽季切換退回賽事列表', async ({ page }) => {
	test.skip(!picked, noPlayed);
	const first = menMatches[0];
	await page.goto(`${URL}${first.game_id}/`);
	await expect(groupLink(page, '女子')).toHaveAttribute('href', `${BASE}/${current}/women/matches/`);
	const other = seasonsData.seasons.find((s: { name: string }) => s.name !== current);
	await openSeasonSheet(page);
	await expect(seasonSheet(page).getByRole('link', { name: other.name })).toHaveAttribute(
		'href',
		`${BASE}/${other.name}/men/matches/`
	);
});

test('歷史賽季賽事卡與賽事頁顯示當季隊名', async ({ page }) => {
	await page.goto(`${BASE}/2025-26/men/matches/`);
	const main = page.getByRole('main');
	await expect(main).toContainText('臺北國北獅');
	await expect(main).not.toContainText('臺北鳳凰');
	await page.locator('.card-link').filter({ hasText: '臺北國北獅' }).first().click();
	await expect(page).toHaveURL(/\/2025-26\/men\/matches\/\d+\/$/);
	await expect(page.getByRole('heading', { level: 1 })).toContainText('臺北國北獅');
	await expect(page).toHaveTitle(/臺北國北獅/);
});

type Entry = { game_id: number; home_team_id: number; away_team_id: number; sets: unknown[] };
const PREGAME = '兩隊球隊指標對照';
const seasonName = (cup: number) =>
	seasonsData.seasons.find((s: { cup_id: number }) => s.cup_id === cup).name as string;
const withData = new Set(
	readJson('team_advanced').team_advanced.flatMap((s: { cup_id: number; group: string; teams: { team_id: number; games: number }[] }) =>
		s.teams.filter((t) => t.games > 0).map((t) => `${s.cup_id}-${s.group}-${t.team_id}`)
	)
);
const allGames = readJson('matches').matches.flatMap((g: { cup_id: number; group: string; matches: Entry[] }) =>
	g.matches.map((m) => ({ ...m, cup: g.cup_id, group: g.group }))
) as (Entry & { cup: number; group: string })[];
const bothHaveData = (m: Entry & { cup: number; group: string }) =>
	[m.home_team_id, m.away_team_id].every((id) => withData.has(`${m.cup}-${m.group}-${id}`));
const gameUrl = (m: { cup: number; group: string; game_id: number }) =>
	`${BASE}/${seasonName(m.cup)}/${m.group}/matches/${m.game_id}/`;

test('未開打賽事頁：賽前對戰比較的蝴蝶長條、以表格檢視、本季交手戰績，無橫向捲動', async ({ page }) => {
	const game = allGames.find((m) => !isPlayed(m) && bothHaveData(m));
	test.skip(!game, '沒有兩隊都有單場數據的未開打賽事');
	await page.goto(gameUrl(game!));
	await expect(page.getByRole('heading', { level: 2, name: '賽前對戰比較' })).toBeVisible();
	await expect(page.getByRole('heading', { name: '賽後對戰比較' })).toHaveCount(0);
	await expect(page.getByRole('heading', { name: '單場前三名' })).toHaveCount(0);
	const frame = page.getByRole('region', { name: PREGAME });
	await expect(frame.locator('[role="img"]')).toBeVisible();
	await expect(frame.getByText(/已賽 \d+ 場/)).toBeVisible();
	const toggle = frame.getByRole('button', { name: '以表格檢視' });
	await toggle.click();
	await expect(toggle).toHaveAttribute('aria-expanded', 'true');
	const table = frame.getByRole('table', { name: PREGAME });
	await expect(table.getByRole('row')).toHaveCount(7);
	await expect(page.getByText(/^本季(交手 \d+ 場|尚未交手)/)).toBeVisible();
	const overflow = await page.evaluate(
		() => document.documentElement.scrollWidth - document.documentElement.clientWidth
	);
	expect(overflow).toBeLessThanOrEqual(0);
});

test('已開打賽事頁不出現賽前對戰比較', async ({ page }) => {
	const game = allGames.find((m) => isPlayed(m));
	test.skip(!game, '沒有已開打賽事');
	await page.goto(gameUrl(game!));
	await expect(page.getByRole('heading', { level: 2, name: '逐局比分' })).toBeVisible();
	await expect(page.getByRole('heading', { name: '賽前對戰比較' })).toHaveCount(0);
	await expect(page.getByRole('region', { name: PREGAME })).toHaveCount(0);
});

test('未開打賽事有一隊本季沒有單場數據：顯示空狀態，不畫圖', async ({ page }) => {
	const game = allGames.find((m) => !isPlayed(m) && !bothHaveData(m));
	test.skip(!game, '目前每場未開打賽事的兩隊本季都有單場數據');
	await page.goto(gameUrl(game!));
	const frame = page.getByRole('region', { name: PREGAME });
	await expect(frame.getByText('至少一隊本季尚無單場數據')).toBeVisible();
	await expect(frame.locator('[role="img"]')).toHaveCount(0);
	await expect(page.getByText(/^本季(交手 \d+ 場|尚未交手)/)).toBeVisible();
	const overflow = await page.evaluate(
		() => document.documentElement.scrollWidth - document.documentElement.clientWidth
	);
	expect(overflow).toBeLessThanOrEqual(0);
});

// ---- 比賽日錨點與 /matches/ 轉址（#246） ----

const datesOf = (matches: { date: string }[]) => [...new Set(matches.map((m) => m.date))];
const middleOf = <T>(items: T[]) => items[Math.floor(items.length / 2)];
const noCurrent = '現行賽季這一組還沒有賽事';

// 錨點那張卡片停在月份列（吸頂、在頂部列下方）與頂部列底下約 16px 處，沒被任何一個蓋住
async function expectDayUncovered(page: Page, date: string) {
	const day = page.locator(`#d-${date}`);
	await expect(day).toBeInViewport();
	await expect(day).toContainText(date);
	// 只算橫向與卡片重疊的：桌面寬度的 banner 是側欄，在卡片旁邊不在上面
	const bottomAbove = async (locator: Locator, card: { x: number; width: number }) => {
		const box = await locator.boundingBox();
		if (!box || box.x >= card.x + card.width || box.x + box.width <= card.x) return 0;
		return box.y + box.height;
	};
	const gap = async () => {
		const card = (await day.boundingBox())!;
		const nav = await bottomAbove(page.getByRole('navigation', { name: '月份' }), card);
		return card.y - Math.max(nav, await bottomAbove(topBar(page), card));
	};
	await expect.poll(gap).toBeGreaterThanOrEqual(0);
	expect(await gap()).toBeLessThanOrEqual(24);
	expect(await page.evaluate(() => window.scrollY)).toBeGreaterThan(0);
}

test('每個比賽日的第一張卡片帶 d-YYYY-MM-DD，整頁每個 id 只出現一次', async ({ page }) => {
	test.skip(!picked, noPlayed);
	await page.goto(URL);
	const ids = await page.locator('[id^="d-"]').evaluateAll((els) => els.map((el) => el.id));
	expect(ids).toEqual(datesOf(menMatches).map((d) => `d-${d}`));
});

for (const viewport of [undefined, { width: 1280, height: 900 }]) {
	test(`開 #d-<比賽日> 捲到該比賽日，第一張卡片不被頂部列或月份列蓋住（${viewport ? '桌面' : '手機'}）`, async ({ page }) => {
		test.skip(!picked, noPlayed);
		if (viewport) await page.setViewportSize(viewport);
		const date = middleOf(datesOf(menMatches));
		await page.goto(`${URL}#d-${date}`);
		await expectDayUncovered(page, date);
	});
}

test('/matches/ 沒記過組別時轉到現行賽季男子組賽事頁', async ({ page }) => {
	await page.goto(`${BASE}/matches/`);
	await expect(page).toHaveURL(`${BASE}/${currentSeason}/men/matches/`);
	await expect(page.getByRole('heading', { level: 1 })).toHaveText(`${currentSeason} 男子組 賽事`);
});

test('/matches/#d-… 轉到記住的組別、帶著錨點捲到該比賽日；返回鈕不退回 /matches/', async ({ page }) => {
	const dates = datesOf(currentMatches('women'));
	test.skip(dates.length === 0, noCurrent);
	const date = middleOf(dates);
	const home = `${BASE}/${currentSeason}/women/`;
	await page.goto(home);
	await page.goto(`${BASE}/matches/#d-${date}`);
	await expect(page).toHaveURL(`${BASE}/${currentSeason}/women/matches/#d-${date}`);
	await expectDayUncovered(page, date);
	await page.goBack();
	await expect(page).toHaveURL(home);
});

// 發送服務把通知要開的網址組成「正式網址＋推播賽事檔 links 的路徑＋#d-比賽日」，路徑是匯出器寫的：確認它們在建好的站上有頁面

type PushMatches = {
	links: Record<'men' | 'women' | 'both', string>;
	matches: { group: 'men' | 'women'; date: string }[];
};
const pushMatches: PushMatches = JSON.parse(readFileSync('static/push/matches.json', 'utf8'));

async function expectPublishedLinks(request: APIRequestContext) {
	const published = await request.get(`${BASE}/push/matches.json`);
	expect(published.status()).toBe(200);
	expect((await published.json()).links).toEqual(pushMatches.links);
}

for (const [group, label] of [
	['men', '男子組'],
	['women', '女子組']
] as const) {
	test(`推播賽事檔的連結：${label}頁打得開且有該組第一個比賽日的錨點`, async ({ page, request }) => {
		const date = pushMatches.matches.find((m) => m.group === group)?.date;
		test.skip(!date, noCurrent);
		await expectPublishedLinks(request);
		const path = pushMatches.links[group];
		expect(path).toBe(`/${currentSeason}/${group}/matches/`);
		const response = await page.goto(`${BASE}${path}#d-${date}`);
		expect(response?.status()).toBe(200);
		await expect(page.locator(`#d-${date}`)).toBeAttached();
	});
}

test('推播賽事檔的連結：兩組合併頁打得開並轉到當季賽事頁', async ({ page, request }) => {
	const date = pushMatches.matches.find((m) => m.group === 'men')?.date;
	test.skip(!date, noCurrent);
	await expectPublishedLinks(request);
	const response = await page.goto(`${BASE}${pushMatches.links.both}#d-${date}`);
	expect(response?.status()).toBe(200);
	await expect(page).toHaveURL(new RegExp(`/${currentSeason}/(men|women)/matches/#d-${date}$`));
	await expect(page.locator(`#d-${date}`)).toBeAttached();
});
