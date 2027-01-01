import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { type Locator, type Page } from '@playwright/test';
import {
	BASE,
	currentSeason as current,
	findSeason,
	groupLink,
	OLD_CUP,
	OLD_SEASON,
	openSeasonSheet,
	readJson,
	seasonSheet,
	seasonsData,
	switchGroup,
	topBar,
	expect,
	skipIf,
	test
} from './helpers.js';

type Team = {
	team_id: number;
	group: string;
	name: string;
	short_name: string;
	is_active: boolean;
	cup_ids: number[];
};
const teams: Team[] = readJson('teams').teams;
const matchGroups = readJson('matches').matches;
const rosters = readJson('rosters').rosters;
const currentCup: number = seasonsData.current_cup_id;
// 開季初當季沒有週登錄，退回最近一個有週登錄的賽季
const rosterSeason = findSeason('rosters');

const standings = readJson('standings').standings;

type TeamAdvanced = { team_id: number; games: number; trend: unknown[] };
type GroupTeamAdvanced = { cup_id: number; group: string; teams: TeamAdvanced[] };
const teamAdvanced: GroupTeamAdvanced[] = readJson('team_advanced').team_advanced;
const seasonName = (cup: number): string => seasonsData.seasons.find((s: { cup_id: number }) => s.cup_id === cup).name;
const METRICS_CHART = '球隊指標對照組內各隊';
const SCORING_CHART = '每局與場均得分對照組內各隊';
const SOURCES_CHART = '得分來源組成';
const TREND_CHART = '球隊逐場趨勢';

type Week = { week_label: string; week_start_date: string | null; players: RosterPlayer[] };
type RosterPlayer = { player_id: number; jersey_number: number | null; position: string | null };
type Standing = {
	team_id: number;
	rank: number;
	wins: number;
	losses: number;
	points: number;
	extended_sets_won: number;
	extended_sets_lost: number;
};

const menIn = (cup: number) => teams.filter((t) => t.group === 'men' && t.cup_ids.includes(cup));
const latestWeekOf = (cup: number, group: string, teamId: number): Week | undefined => {
	const roster = rosters.find(
		(r: { cup_id: number; group: string; team_id: number }) =>
			r.cup_id === cup && r.group === group && r.team_id === teamId
	);
	if (!roster || roster.weeks.length === 0) return undefined;
	return roster.weeks.reduce((best: Week, w: Week) =>
		(w.week_start_date ?? '') > (best.week_start_date ?? '') ? w : best
	);
};
const standingOf = (cup: number, group: string, teamId: number): Standing | undefined =>
	standings
		.find((s: { cup_id: number; group: string }) => s.cup_id === cup && s.group === group)
		?.rows.find((r: Standing) => r.team_id === teamId);
const noOverflow = (page: import('@playwright/test').Page) =>
	page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

test('當季男子組列表：現役隊整列可點', async ({ page }) => {
	await page.goto(`${BASE}/${current}/men/teams/`);
	const active = menIn(currentCup).filter((t) => t.is_active);
	await expect(page.getByRole('main').getByRole('listitem').getByRole('link')).toHaveCount(active.length);
	expect(await noOverflow(page)).toBeLessThanOrEqual(0);
});

test('2024-25 男子組列表：非現役隊也整列可點', async ({ page }) => {
	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/`);
	const all = menIn(OLD_CUP);
	expect(all.some((t) => !t.is_active)).toBe(true);
	await expect(page.getByRole('main').getByRole('listitem')).toHaveCount(all.length);
	await expect(page.getByRole('main').getByRole('listitem').getByRole('link')).toHaveCount(all.length);
	expect(await noOverflow(page)).toBeLessThanOrEqual(0);
});

test('2024-25 男子組球隊頁：點進非現役隊，看到名單', async ({ page }) => {
	const team = menIn(OLD_CUP).find((t) => !t.is_active && latestWeekOf(OLD_CUP, 'men', t.team_id) !== undefined);
	assert.ok(team, '2024-25 男子組沒有具週登錄的非現役球隊');
	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/`);
	await page.locator('li a', { hasText: team.name }).click();
	await expect(page).toHaveURL(new RegExp(`/${OLD_SEASON}/men/teams/${team.team_id}/$`));
	await expect(page.getByRole('heading', { level: 1 })).toHaveText(team.name);
	const latest = latestWeekOf(OLD_CUP, 'men', team.team_id)!;
	await expect(page.locator('ul.players li')).toHaveCount(latest.players.length);
	expect(await noOverflow(page)).toBeLessThanOrEqual(0);
});

test('球隊頁：戰績、賽事、週登錄', async ({ page }) => {
	assert.ok(rosterSeason, '所有賽季的男子組都沒有週登錄');
	const { cupId, season } = rosterSeason;
	const team = menIn(cupId).find((t) => t.is_active && latestWeekOf(cupId, 'men', t.team_id));
	assert.ok(team, '用於比對的賽季沒有現役且有週登錄的男子組球隊');
	const teamId = team.team_id;
	await page.goto(`${BASE}/${season}/men/teams/${teamId}/`);
	await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
	for (const name of ['戰績', '賽事', '週登錄']) {
		await expect(page.getByRole('heading', { level: 2, name, exact: true })).toBeVisible();
	}

	const games = matchGroups.find(
		(g: { cup_id: number; group: string }) => g.cup_id === cupId && g.group === 'men'
	).matches;
	const mine = games.filter(
		(m: { home_team_id: number; away_team_id: number }) => m.home_team_id === teamId || m.away_team_id === teamId
	);
	assert.ok(mine.length > 4, '用於比對的球隊整季不到 5 場，驗不到折疊');
	await expect(page.locator('.card-link')).toHaveCount(4);
	const toggle = page.getByRole('button', { name: `展開全部（${mine.length} 場）` });
	await expect(toggle).toHaveAttribute('aria-expanded', 'false');
	await toggle.click();
	await expect(page.locator('.card-link')).toHaveCount(mine.length);
	await expect(page.getByRole('button', { name: '收合' })).toHaveAttribute('aria-expanded', 'true');

	const standing = standingOf(cupId, 'men', teamId);
	assert.ok(standing, '該隊在該季沒有戰績');
	const stats = page.locator('.stats');
	for (const [label, value] of [
		['名次', standing.rank],
		['勝', standing.wins],
		['敗', standing.losses],
		['積分', standing.points]
	] as const) {
		await expect(stats.getByText(label, { exact: true })).toBeVisible();
		await expect(stats.getByText(String(value), { exact: true }).first()).toBeVisible();
	}
	const main = page.getByRole('main');
	await expect(
		main.getByText(`延長局 ${standing.extended_sets_won} 勝 ${standing.extended_sets_lost} 敗`)
	).toBeVisible();
	await expect(main.getByText('延長局：一局打到超過 25 分（第五局超過 15 分）才分出勝負，只計例行賽。')).toBeVisible();

	const latest = latestWeekOf(cupId, 'men', teamId);
	assert.ok(latest, '該隊在該季沒有週登錄');
	await expect(page.locator('.week')).toContainText(latest.week_label);
	await expect(page.locator('ul.players li')).toHaveCount(latest.players.length);
	expect(await noOverflow(page)).toBeLessThanOrEqual(0);

	await page.locator('.card-link').first().click();
	await expect(page).toHaveURL(new RegExp(`/${season}/men/matches/\\d+/$`));
});

test('現役球隊頁頁首有隊徽圖且載入成功', async ({ page }) => {
	const active = menIn(currentCup).filter((t) => t.is_active);
	expect(active.length).toBeGreaterThan(0);
	for (const team of active) {
		await page.goto(`${BASE}/${current}/men/teams/${team.team_id}/`);
		const logo = page.locator('header .badge img');
		await expect(logo).toHaveAttribute('alt', `${team.name}隊徽`);
		expect(await logo.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0);
	}
});

test('不存在的球隊沒有球隊頁', async ({ page }) => {
	const res = await page.goto(`${BASE}/${OLD_SEASON}/men/teams/999/`);
	expect(res?.status()).toBe(404);
});

test('球隊頁的組別與賽季切換', async ({ page }) => {
	const team = menIn(currentCup).find((t) => t.is_active)!;
	await page.goto(`${BASE}/${current}/men/teams/${team.team_id}/`);
	await expect(groupLink(page, '女子')).toHaveAttribute('href', new RegExp(`/${current}/women/teams/$`));
	const expected = team.cup_ids.includes(OLD_CUP)
		? `/${OLD_SEASON}/men/teams/${team.team_id}/`
		: `/${OLD_SEASON}/men/teams/`;
	await openSeasonSheet(page);
	const href = await seasonSheet(page).getByRole('link', { name: OLD_SEASON }).getAttribute('href');
	expect(href!.endsWith(expected)).toBe(true);
	await page.keyboard.press('Escape');
	await switchGroup(page, '女子', `${BASE}/${current}/women/teams/`);
	await expect(page.getByRole('heading', { level: 1 })).toContainText('女子組 球隊');
});

test('改過名的球隊頁標題用現行隊名、下方列曾用名；未改名的沒有這一行', async ({ page }) => {
	await page.goto(`${BASE}/${current}/men/teams/4/`);
	await expect(page.getByRole('heading', { level: 1 })).toHaveText('臺北鳳凰');
	await expect(page.locator('header .former')).toHaveText('曾用名：臺北國北獅（2025-26）');
	await page.goto(`${BASE}/${current}/men/teams/5/`);
	await expect(page.locator('header .former')).toHaveText(
		'曾用名：桃園臺灣產險（2020-21、2021-22、2022-23、2023-24、2024-25、2025-26）'
	);
	await page.goto(`${BASE}/${current}/men/teams/1/`);
	await expect(page.locator('header .former')).toHaveCount(0);
});

test('歷史賽季球隊頁的季內賽事顯示當季隊名', async ({ page }) => {
	await page.goto(`${BASE}/2025-26/men/teams/4/`);
	await expect(page.getByRole('heading', { level: 1 })).toHaveText('臺北鳳凰');
	await page.getByRole('button', { name: /^展開全部（\d+ 場）$/ }).click();
	await expect(page.getByRole('button', { name: '收合' })).toBeVisible();
	const cards = page.locator('.card-link');
	await expect(cards.first()).toContainText('臺北國北獅');
	await expect(cards.filter({ hasText: '臺北鳳凰' })).toHaveCount(0);
});

test('歷史賽季球隊頁標頭顯示當季隊徽，無障礙文字用當季隊名', async ({ page }) => {
	await page.goto(`${BASE}/2025-26/men/teams/4/`);
	const logo = page.locator('header .badge img');
	await expect(logo).toHaveAttribute('src', /men-4-21\.png$/);
	await expect(logo).toHaveAttribute('alt', '臺北國北獅隊徽');
	expect(await logo.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0);
});

test('隊徽載入失敗時落回縮寫文字，隊頁隊徽仍帶名稱', async ({ page }) => {
	await page.route('**/logos/*.png', (route) => route.fulfill({ status: 404 }));
	const team = menIn(currentCup).find((t) => t.is_active);
	assert.ok(team, '當季男子組沒有現役球隊');
	// 縮寫可能拆成兩個 span，去掉空白再比
	const abbreviation = async (badge: Locator) => (await badge.textContent())?.replace(/\s/g, '');

	await page.goto(`${BASE}/${current}/men/teams/${team.team_id}/`);
	const badge = page.locator('header .badge');
	await expect(badge).toHaveAttribute('role', 'img');
	await expect(badge).toHaveAttribute('aria-label', `${team.name}隊徽`);
	expect(await abbreviation(badge)).toBe(team.short_name);
	await expect(page.locator('.badge img')).toHaveCount(0);

	await page.goto(`${BASE}/${current}/men/standings/`);
	// 先等所有 img 都觸發 onerror 被移除，再讀文字（textContent 不會自動等待）
	await expect(page.locator('.badge img')).toHaveCount(0);
	const badges = page.locator('.badge');
	expect(await badges.count()).toBeGreaterThan(0);
	for (const b of await badges.all()) expect(await abbreviation(b)).not.toBe('');
});

for (const [label, cup, group] of [
	['男子組最近有單場數據的賽季', findSeason('teamadvanced')?.cupId, 'men'],
	['女子組最近有單場數據的賽季', findSeason('teamadvanced', 'women')?.cupId, 'women'],
	[`男子組 ${OLD_SEASON}`, OLD_CUP, 'men']
] as const) {
	test(`球隊頁進階數據（${label}）：每局與場均得分對照與以表格檢視`, async ({ page }) => {
		const scope = teamAdvanced.find((s) => s.cup_id === cup && s.group === group);
		assert.ok(cup, '該組沒有用於比對的賽季');
		assert.ok(scope?.teams.length, '該季該組沒有單場數據');
		const team = scope.teams[0];
		await page.goto(`${BASE}/${seasonName(scope.cup_id)}/${group}/teams/${team.team_id}/`);

		const sourcesFrame = page.getByRole('region', { name: SOURCES_CHART });
		const frame = page.getByRole('region', { name: SCORING_CHART });
		const metricsFrame = page.getByRole('region', { name: METRICS_CHART });
		await expect(frame).toBeVisible();
		const [sourcesBox, scoringBox, metricsBox] = await Promise.all([
			sourcesFrame.boundingBox(),
			frame.boundingBox(),
			metricsFrame.boundingBox()
		]);
		assert.ok(sourcesBox && scoringBox && metricsBox, '進階數據區塊缺少 boundingBox');
		expect(scoringBox.y).toBeGreaterThan(sourcesBox.y);
		expect(metricsBox.y).toBeGreaterThan(scoringBox.y);

		const chart = frame.locator('[role="img"]');
		await expect(chart).toBeVisible();
		await expect(frame.getByText(`已賽 ${team.games} 場`)).toBeVisible();
		await expect(frame.getByText('場均會受一場打幾局影響，跨隊比以每局為準')).toBeVisible();

		const perSetBtn = frame.getByRole('button', { name: '每局', exact: true });
		const perGameBtn = frame.getByRole('button', { name: '場均', exact: true });
		await expect(perSetBtn).toHaveAttribute('aria-pressed', 'true');
		await expect(perGameBtn).toHaveAttribute('aria-pressed', 'false');

		const toggle = frame.getByRole('button', { name: '以表格檢視' });
		await expect(toggle).toHaveAttribute('aria-expanded', 'false');
		await toggle.click();
		await expect(toggle).toHaveAttribute('aria-expanded', 'true');

		const table = frame.getByRole('table', { name: SCORING_CHART });
		const perSetHeaders = ['每局得分', '每局攻擊得分', '每局攔網', '每局發球得分', '每局對手失誤得分'];
		for (const header of perSetHeaders) {
			await expect(table.getByRole('columnheader', { name: header, exact: true })).toBeVisible();
		}
		await expect(table.getByRole('row')).toHaveCount(scope.teams.length + 1);
		await expect(table.getByRole('rowheader').first()).toContainText('（本隊）');
		const perSetFirstRowValues = await table.locator('tbody tr').first().locator('td').allInnerTexts();

		const canvas = chart.locator('canvas').first();
		await expect(canvas).toBeVisible();
		const snapshot = () => canvas.evaluate((c: HTMLCanvasElement) => c.toDataURL());
		// 等入場動畫結束再切換，才能穩定比對重畫前後的 canvas
		let before = await snapshot();
		await expect(async () => {
			await page.waitForTimeout(300);
			const prev = before;
			before = await snapshot();
			expect(before).toBe(prev);
		}).toPass({ timeout: 10000 });

		const urlBefore = page.url();
		await perGameBtn.focus();
		await page.keyboard.press('Enter');

		await expect(perGameBtn).toHaveAttribute('aria-pressed', 'true');
		await expect(perSetBtn).toHaveAttribute('aria-pressed', 'false');
		expect(page.url()).toBe(urlBefore);

		const perGameHeaders = ['場均得分', '場均攻擊得分', '場均攔網', '場均發球得分', '場均對手失誤得分'];
		for (const header of perGameHeaders) {
			await expect(table.getByRole('columnheader', { name: header, exact: true })).toBeVisible();
		}
		for (const header of perSetHeaders) {
			await expect(table.getByRole('columnheader', { name: header, exact: true })).toHaveCount(0);
		}
		const perGameFirstRowValues = await table.locator('tbody tr').first().locator('td').allInnerTexts();
		expect(perGameFirstRowValues).not.toEqual(perSetFirstRowValues);

		await expect(async () => {
			expect(await snapshot()).not.toBe(before);
		}).toPass({ timeout: 5000 });

		await perSetBtn.click();
		await expect(perSetBtn).toHaveAttribute('aria-pressed', 'true');
		await expect(perGameBtn).toHaveAttribute('aria-pressed', 'false');
		for (const header of perSetHeaders) {
			await expect(table.getByRole('columnheader', { name: header, exact: true })).toBeVisible();
		}
		expect(await table.locator('tbody tr').first().locator('td').allInnerTexts()).toEqual(perSetFirstRowValues);
		expect(await noOverflow(page)).toBeLessThanOrEqual(0);
	});

	test(`球隊頁進階數據（${label}）：每局與場均得分結論隨切換更新`, async ({ page }) => {
		const scope = teamAdvanced.find((s) => s.cup_id === cup && s.group === group);
		assert.ok(cup, '該組沒有用於比對的賽季');
		assert.ok(scope?.teams.length, '該季該組沒有單場數據');
		const team = scope.teams.reduce((a, b) => (b.games > a.games ? b : a));
		skipIf(team.games < 3, '季節', '球隊還沒有滿三場出賽紀錄');
		await page.goto(`${BASE}/${seasonName(scope.cup_id)}/${group}/teams/${team.team_id}/`);

		const frame = page.getByRole('region', { name: SCORING_CHART });
		const chart = frame.locator('[role="img"]');
		const perSetBtn = frame.getByRole('button', { name: '每局', exact: true });
		const perGameBtn = frame.getByRole('button', { name: '場均', exact: true });
		await expect(frame.locator('p.conclusion')).toHaveText(/^每局得分/);
		await expect(chart).toHaveAttribute('aria-label', new RegExp(`${SCORING_CHART}：每局得分`));

		await perGameBtn.focus();
		await page.keyboard.press('Enter');
		await expect(frame.locator('p.conclusion')).toHaveText(/^場均得分/);
		await expect(chart).toHaveAttribute('aria-label', new RegExp(`${SCORING_CHART}：場均得分`));

		await perSetBtn.click();
		await expect(frame.locator('p.conclusion')).toHaveText(/^每局得分/);
	});

	test(`球隊頁進階數據（${label}）：球隊指標點圖與以表格檢視`, async ({ page }) => {
		const scope = teamAdvanced.find((s) => s.cup_id === cup && s.group === group);
		assert.ok(cup, '該組沒有用於比對的賽季');
		assert.ok(scope?.teams.length, '該季該組沒有單場數據');
		const team = scope.teams[0];
		await page.goto(`${BASE}/${seasonName(scope.cup_id)}/${group}/teams/${team.team_id}/`);
		const frame = page.getByRole('region', { name: METRICS_CHART });
		await expect(frame.locator('[role="img"]')).toBeVisible();
		await expect(frame.getByText(`已賽 ${team.games} 場`)).toBeVisible();
		const toggle = frame.getByRole('button', { name: '以表格檢視' });
		await expect(toggle).toHaveAttribute('aria-expanded', 'false');
		await toggle.click();
		await expect(toggle).toHaveAttribute('aria-expanded', 'true');
		const table = frame.getByRole('table', { name: METRICS_CHART });
		await expect(table.getByRole('columnheader', { name: '攻擊成功率' })).toBeVisible();
		await expect(table.getByRole('row')).toHaveCount(scope.teams.length + 1);
		await expect(table.getByRole('rowheader').first()).toContainText('（本隊）');
		expect(await noOverflow(page)).toBeLessThanOrEqual(0);
	});
}

for (const [label, cup, group] of [
	['男子組最近有單場數據的賽季', findSeason('teamadvanced')?.cupId, 'men'],
	['女子組最近有單場數據的賽季', findSeason('teamadvanced', 'women')?.cupId, 'women']
] as const) {
	test(`球隊頁進階數據（${label}）：得分來源組成與以表格檢視`, async ({ page }) => {
		const scope = teamAdvanced.find((s) => s.cup_id === cup && s.group === group);
		assert.ok(cup, '該組沒有用於比對的賽季');
		assert.ok(scope?.teams.length, '該季該組沒有單場數據');
		const team = scope.teams[0];
		await page.goto(`${BASE}/${seasonName(scope.cup_id)}/${group}/teams/${team.team_id}/`);
		const frame = page.getByRole('region', { name: SOURCES_CHART });
		await expect(frame.locator('[role="img"]')).toBeVisible();
		const toggle = frame.getByRole('button', { name: '以表格檢視' });
		await expect(toggle).toHaveAttribute('aria-expanded', 'false');
		await toggle.click();
		await expect(toggle).toHaveAttribute('aria-expanded', 'true');
		const table = frame.getByRole('table', { name: SOURCES_CHART });
		await expect(table.getByRole('columnheader', { name: '對手失誤得分' })).toBeVisible();
		await expect(table.getByRole('rowheader').first()).toContainText('（本隊）');
		expect(await noOverflow(page)).toBeLessThanOrEqual(0);
	});
}

for (const [label, cup, group] of [
	['男子組最近有單場數據的賽季', findSeason('teamadvanced')?.cupId, 'men'],
	[`男子組 ${OLD_SEASON}`, OLD_CUP, 'men']
] as const) {
	test(`球隊頁進階數據（${label}）：球隊逐場趨勢切換指標與以表格檢視`, async ({ page }) => {
		const scope = teamAdvanced.find((s) => s.cup_id === cup && s.group === group);
		assert.ok(cup, '該組沒有用於比對的賽季');
		assert.ok(scope?.teams.length, '該季該組沒有單場數據');
		const team = scope.teams.reduce((a, b) => (b.games > a.games ? b : a));
		await page.goto(`${BASE}/${seasonName(scope.cup_id)}/${group}/teams/${team.team_id}/`);
		const frame = page.getByRole('region', { name: TREND_CHART });
		await expect(frame.locator('[role="img"]')).toBeVisible();
		await expect(frame.getByText(`已賽 ${team.games} 場`)).toBeVisible();
		const attack = frame.getByRole('button', { name: '攻擊成功率' });
		const blocks = frame.getByRole('button', { name: '每局攔網' });
		await expect(attack).toHaveAttribute('aria-pressed', 'true');
		await blocks.click();
		await expect(blocks).toHaveAttribute('aria-pressed', 'true');
		await expect(attack).toHaveAttribute('aria-pressed', 'false');
		const toggle = frame.getByRole('button', { name: '以表格檢視' });
		await toggle.click();
		await expect(toggle).toHaveAttribute('aria-expanded', 'true');
		const table = frame.getByRole('table', { name: TREND_CHART });
		await expect(table.getByRole('columnheader', { name: '對手' })).toBeVisible();
		await expect(table.getByRole('row')).toHaveCount(team.trend.length + 1);
		expect(await noOverflow(page)).toBeLessThanOrEqual(0);
	});

	test(`球隊頁進階數據（${label}）：近 3 場每局攔網`, async ({ page }) => {
		const scope = teamAdvanced.find((s) => s.cup_id === cup && s.group === group);
		assert.ok(cup, '該組沒有用於比對的賽季');
		assert.ok(scope?.teams.length, '該季該組沒有單場數據');
		const team = scope.teams.reduce((a, b) => (b.games > a.games ? b : a));
		skipIf(team.games <= 3, '季節', '球隊還沒有超過三場出賽紀錄');
		await page.goto(`${BASE}/${seasonName(scope.cup_id)}/${group}/teams/${team.team_id}/`);
		const frame = page.getByRole('region', { name: TREND_CHART });
		await frame.getByRole('button', { name: '每局攔網' }).click();
		await expect(frame.getByText(/^近 3 場每局攔網/)).toBeVisible();
	});
}

type MatchRow = {
	game_id: number;
	date: string;
	start_time: string | null;
	home_team_id: number;
	away_team_id: number;
};

const oldMenTeamMatches = (teamId: number): MatchRow[] => {
	const games: MatchRow[] =
		matchGroups.find((g: { cup_id: number; group: string }) => g.cup_id === OLD_CUP && g.group === 'men')?.matches ??
		[];
	return games
		.filter((m) => m.home_team_id === teamId || m.away_team_id === teamId)
		.sort((a, b) => a.date.localeCompare(b.date) || (a.start_time ?? '').localeCompare(b.start_time ?? ''));
};

const oldFoldableMenTeams = () => menIn(OLD_CUP).filter((team) => oldMenTeamMatches(team.team_id).length > 4);

test('歷史賽季球隊頁預設顯示最後 4 場', async ({ page }) => {
	const [team] = oldFoldableMenTeams();
	assert.ok(team, `${OLD_SEASON} 男子組沒有超過 4 場的球隊`);
	const mine = oldMenTeamMatches(team.team_id);
	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/${team.team_id}/`);

	const cards = page.locator('.card-link');
	await expect(cards).toHaveCount(4);
	const hrefs = await cards.evaluateAll((els) => els.map((el) => el.getAttribute('href')));
	const expected = mine.slice(-4).map((m) => `${BASE}/${OLD_SEASON}/men/matches/${m.game_id}/`);
	expect(hrefs).toEqual(expected);
	await expect(page.getByText('未開打')).toHaveCount(0);
});

// 賽事卡裡還在播的進場動畫數
const running = (page: Page) =>
	page
		.locator('ol.cards > li')
		.evaluateAll((items) => items.flatMap((el) => el.getAnimations()).filter((a) => a.playState === 'running').length);

test('展開賽事時原本的卡片不移位，收合後回到賽事標題', async ({ page }) => {
	const [team] = oldFoldableMenTeams();
	assert.ok(team, `${OLD_SEASON} 男子組沒有超過 4 場的球隊`);
	const mine = oldMenTeamMatches(team.team_id);
	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/${team.team_id}/`);

	// 關掉瀏覽器自己的捲動錨定，驗的才是頁面自己的補償（不是每個瀏覽器都有錨定）
	await page.addStyleTag({ content: '* { overflow-anchor: none !important; }' });
	const toggle = page.getByRole('button', { name: `展開全部（${mine.length} 場）` });
	await toggle.scrollIntoViewIfNeeded();
	await page
		.locator('ol.cards > li')
		.first()
		.evaluate((el) => Promise.all(el.getAnimations().map((a) => a.finished)));

	const firstCard = page.locator('.card-link').first();
	const firstHref = await firstCard.getAttribute('href');
	assert.ok(firstHref, '折疊第一張卡片缺少 href');
	const beforeBox = await firstCard.boundingBox();
	assert.ok(beforeBox, '折疊第一張卡片沒有 boundingBox');

	await toggle.click();
	await expect(page.locator('.card-link')).toHaveCount(mine.length);

	const afterBox = await page.locator(`.card-link[href="${firstHref}"]`).boundingBox();
	assert.ok(afterBox, '展開後找不到原本的第一張卡片');
	expect(Math.abs(afterBox.y - beforeBox.y)).toBeLessThanOrEqual(1);
	expect(await running(page)).toBe(0);

	await page.getByRole('button', { name: '收合' }).click();
	await expect(page.locator('.card-link')).toHaveCount(4);
	expect(await running(page)).toBe(0);
	const heading = page.getByRole('heading', { level: 2, name: '賽事' });
	await expect(heading).toBeInViewport();
	await expect
		.poll(async () => {
			const hBox = await heading.boundingBox();
			const barBox = await topBar(page).boundingBox();
			if (!hBox || !barBox) return -1;
			return hBox.y - (barBox.y + barBox.height);
		})
		.toBeGreaterThanOrEqual(0);
});

test('展開後從單場頁按上一頁仍是展開，重新整理回到折疊', async ({ page }) => {
	const [team] = oldFoldableMenTeams();
	assert.ok(team, `${OLD_SEASON} 男子組沒有超過 4 場的球隊`);
	const mine = oldMenTeamMatches(team.team_id);
	const firstHref = `${BASE}/${OLD_SEASON}/men/matches/${mine[0].game_id}/`;

	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/${team.team_id}/`);
	await expect(page.locator(`.card-link[href="${firstHref}"]`)).toHaveCount(0);

	await page.getByRole('button', { name: `展開全部（${mine.length} 場）` }).click();
	await expect(page.locator('.card-link')).toHaveCount(mine.length);

	const firstSeasonCard = page.locator(`.card-link[href="${firstHref}"]`);
	await firstSeasonCard.click();
	await expect(page).toHaveURL(new RegExp(`/${OLD_SEASON}/men/matches/${mine[0].game_id}/$`));

	await page.goBack();
	await expect(page).toHaveURL(new RegExp(`/${OLD_SEASON}/men/teams/${team.team_id}/$`));
	await expect(page.locator('.card-link')).toHaveCount(mine.length);
	await expect(page.locator(`.card-link[href="${firstHref}"]`)).toBeInViewport();

	await page.reload();
	await expect(page.locator('.card-link')).toHaveCount(4);
});

test('展開後換到別支球隊是折疊', async ({ page }) => {
	const foldable = oldFoldableMenTeams();
	assert.ok(foldable.length >= 2, `${OLD_SEASON} 男子組至少需要兩支超過 4 場的球隊`);
	const [teamA, teamB] = foldable;
	const mineA = oldMenTeamMatches(teamA.team_id);

	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/${teamA.team_id}/`);
	await page.getByRole('button', { name: `展開全部（${mineA.length} 場）` }).click();
	await expect(page.locator('.card-link')).toHaveCount(mineA.length);

	await page.getByRole('navigation', { name: '主要分頁' }).getByRole('link', { name: '球隊' }).click();
	await expect(page).toHaveURL(new RegExp(`/${OLD_SEASON}/men/teams/$`));
	await page.locator('li a', { hasText: teamB.name }).click();
	await expect(page).toHaveURL(new RegExp(`/${OLD_SEASON}/men/teams/${teamB.team_id}/$`));
	await expect(page.locator('.card-link')).toHaveCount(4);
});

// 換賽季會重用同一個球隊頁元件
test('展開後切換賽季到同一支球隊是折疊，卡片照常播進場動畫', async ({ page }) => {
	const team = oldFoldableMenTeams().find((t) => t.cup_ids.includes(currentCup));
	assert.ok(team, `${OLD_SEASON} 男子組沒有本季也在、且超過 4 場的球隊`);
	await page.goto(`${BASE}/${current}/men/teams/${team.team_id}/`);
	await page.getByRole('button', { name: /^展開全部/ }).click();
	await expect(page.getByRole('button', { name: '收合' })).toBeVisible();

	await openSeasonSheet(page);
	await seasonSheet(page).getByRole('link', { name: OLD_SEASON }).click();
	await expect(page).toHaveURL(`${BASE}/${OLD_SEASON}/men/teams/${team.team_id}/`);
	await expect(page.locator('.card-link')).toHaveCount(4);
	await expect(page.locator('ol.cards > li.rise')).toHaveCount(4);
	const toggle = page.getByRole('button', { name: `展開全部（${oldMenTeamMatches(team.team_id).length} 場）` });
	await expect(toggle).toHaveAttribute('aria-expanded', 'false');
	await expect(page.locator(`#${await toggle.getAttribute('aria-controls')}`)).toHaveCount(1);
});

type Split = {
	opponent: { team_id: number; short_name: string; cup_id: number };
	games: number;
	wins: number | null;
	losses: number | null;
	sets_won: number | null;
	sets_lost: number | null;
	points_for: number | null;
	points_against: number | null;
};
const splitTeams: {
	team_id: number;
	group: string;
	seasons: { cup_id: number; rows: Split[] }[];
	all_time: Split[];
}[] = readJson('team_opponents').teams;
const splitsOf = (teamId: number) => splitTeams.find((t) => t.group === 'men' && t.team_id === teamId)!;
const cellsOf = (rows: Split[]) =>
	rows.map((r) => {
		const pair = (a: number | null, b: number | null) => (a === null || b === null ? '—' : `${a}–${b}`);
		return [
			r.opponent.short_name,
			r.games ? String(r.games) : '—',
			pair(r.wins, r.losses),
			pair(r.sets_won, r.sets_lost),
			pair(r.points_for, r.points_against)
		];
	});

const VERSUS = '對各隊戰績';
const versusTable = (page: Page) => page.getByRole('table', { name: new RegExp(`^${VERSUS}`) });
const versusButton = (page: Page, name: string) =>
	page.getByRole('group', { name: `${VERSUS}的範圍` }).getByRole('button', { name, exact: true });
const tableCells = (page: Page) =>
	versusTable(page)
		.locator('tbody tr')
		.evaluateAll((rows) => rows.map((row) => Array.from(row.children, (cell) => cell.textContent!.trim())));

async function expectView(page: Page, season: string, view: 'season' | 'all') {
	await expect(versusButton(page, season)).toHaveAttribute('aria-pressed', String(view === 'season'));
	await expect(versusButton(page, '歷年累計')).toHaveAttribute('aria-pressed', String(view === 'all'));
}

// 打完的賽季加上一個之後解散的對手
const PAST_SEASON = '2025-26';
const PAST_CUP = 21;
function teamWithGoneOpponent() {
	for (const team of menIn(PAST_CUP)) {
		const gone = splitsOf(team.team_id).all_time.find((r) => r.opponent.cup_id < currentCup);
		if (gone) return { team, gone };
	}
	assert.fail(`${PAST_SEASON} 男子組沒有跟已不在當季的球隊交手過的球隊`);
}

test('當季球隊頁的對各隊戰績在戰績與賽事之間，各列勝敗加總等於戰績', async ({ page }) => {
	const [team] = menIn(currentCup);
	await page.goto(`${BASE}/${current}/men/teams/${team.team_id}/`);
	const headings = await page.getByRole('main').getByRole('heading', { level: 2 }).allTextContents();
	expect(headings.slice(0, 3)).toEqual(['戰績', VERSUS, '賽事']);
	await expect(versusTable(page).locator('tbody tr')).toHaveCount(menIn(currentCup).length - 1);

	const standing = standingOf(currentCup, 'men', team.team_id);
	skipIf(!standing, '季節', `${current} 還沒有戰績`);
	const records = (await tableCells(page)).map((cells) =>
		cells[2] === '—' ? [0, 0] : cells[2].split('–').map(Number)
	);
	expect(records.reduce((sum, [w]) => sum + w, 0)).toBe(standing!.wins);
	expect(records.reduce((sum, [, l]) => sum + l, 0)).toBe(standing!.losses);
});

test('對各隊戰績切到歷年累計會換掉內容，切回來恢復', async ({ page }) => {
	const { team } = teamWithGoneOpponent();
	const splits = splitsOf(team.team_id);
	const season = splits.seasons.find((s) => s.cup_id === PAST_CUP)!.rows;
	await page.goto(`${BASE}/${PAST_SEASON}/men/teams/${team.team_id}/`);
	await expectView(page, PAST_SEASON, 'season');
	expect(await tableCells(page)).toEqual(cellsOf(season));

	await versusButton(page, '歷年累計').click();
	await expectView(page, PAST_SEASON, 'all');
	await expect.poll(() => tableCells(page)).toEqual(cellsOf(splits.all_time));

	await versusButton(page, PAST_SEASON).click();
	await expectView(page, PAST_SEASON, 'season');
	await expect.poll(() => tableCells(page)).toEqual(cellsOf(season));
});

test('只用鍵盤就能切換對各隊戰績', async ({ page }) => {
	const { team } = teamWithGoneOpponent();
	await page.goto(`${BASE}/${PAST_SEASON}/men/teams/${team.team_id}/`);
	const allTime = versusButton(page, '歷年累計');
	for (let i = 0; i < 40 && !(await allTime.evaluate((el) => el === document.activeElement)); i++) {
		await page.keyboard.press('Tab');
	}
	await expect(allTime).toBeFocused();
	await page.keyboard.press('Enter');
	await expectView(page, PAST_SEASON, 'all');
	await page.keyboard.press('Shift+Tab');
	await expect(versusButton(page, PAST_SEASON)).toBeFocused();
	await page.keyboard.press('Space');
	await expectView(page, PAST_SEASON, 'season');
});

test('對各隊戰績的隊名：賽季檢視連同一季，歷年累計連對手最後出賽那一季且回到預設檢視', async ({ page }) => {
	const { team, gone } = teamWithGoneOpponent();
	const first = splitsOf(team.team_id).seasons.find((s) => s.cup_id === PAST_CUP)!.rows[0].opponent;
	await page.goto(`${BASE}/${PAST_SEASON}/men/teams/${team.team_id}/`);
	await expect(versusTable(page).getByRole('link', { name: first.short_name, exact: true })).toHaveAttribute(
		'href',
		`${BASE}/${PAST_SEASON}/men/teams/${first.team_id}/`
	);

	await versusButton(page, '歷年累計').click();
	await versusTable(page).getByRole('link', { name: gone.opponent.short_name, exact: true }).click();
	const lastSeason = seasonName(gone.opponent.cup_id);
	await expect(page).toHaveURL(`${BASE}/${lastSeason}/men/teams/${gone.opponent.team_id}/`);
	await expectView(page, lastSeason, 'season');
	const rows = splitsOf(gone.opponent.team_id).seasons.find((s) => s.cup_id === gone.opponent.cup_id)!.rows;
	await expect.poll(() => tableCells(page)).toEqual(cellsOf(rows));
});

// 表裡每個隊名或欄名在畫面上各行的文字
const textLines = (page: Page, selector: 'tbody a' | 'thead th') =>
	versusTable(page)
		.locator(selector)
		.evaluateAll((links) =>
			links.map((link) => {
				const text = [...link.childNodes].find((n) => n.nodeType === Node.TEXT_NODE && n.textContent!.trim())!;
				const lines = new Map<number, string>();
				const range = document.createRange();
				for (let i = 0; i < text.textContent!.length; i++) {
					range.setStart(text, i);
					range.setEnd(text, i + 1);
					const top = Math.round(range.getBoundingClientRect().top);
					lines.set(top, (lines.get(top) ?? '') + text.textContent![i]);
				}
				return [...lines.values()].map((line) => line.trim()).filter(Boolean);
			})
		);

async function expectReadableNames(page: Page) {
	const texts = [...(await textLines(page, 'thead th')), ...(await textLines(page, 'tbody a'))];
	expect(texts.filter((lines) => lines.length > 2 || (lines.length > 1 && lines.some((l) => l.length < 2)))).toEqual(
		[]
	);
}

test('375px 寬的過去賽季球隊頁有對各隊戰績，兩種檢視都不橫向溢出', async ({ page }) => {
	await page.setViewportSize({ width: 375, height: 812 });
	const [team] = menIn(OLD_CUP);
	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/${team.team_id}/`);
	await expect(versusTable(page)).toBeVisible();
	expect(await noOverflow(page)).toBeLessThanOrEqual(0);
	await versusButton(page, '歷年累計').click();
	await expectView(page, OLD_SEASON, 'all');
	expect(await noOverflow(page)).toBeLessThanOrEqual(0);
	const cardOverflow = await versusTable(page).evaluate(
		(t) => t.parentElement!.scrollWidth - t.parentElement!.clientWidth
	);
	expect(cardOverflow).toBeLessThanOrEqual(0);
	await expectReadableNames(page);
});

test('只有球隊頁載入放對各隊戰績資料的程式檔', async ({ page }) => {
	const nodes = 'build/_app/immutable/nodes';
	const chunks = readdirSync(nodes).filter((f) => {
		const code = readFileSync(`${nodes}/${f}`, 'utf8');
		return code.includes('all_time') && code.includes('points_against');
	});
	expect(chunks).toHaveLength(1);
	const [chunk] = chunks;

	const requested: string[] = [];
	page.on('request', (request) => requested.push(request.url()));
	const [team] = menIn(OLD_CUP);
	await page.goto(`${BASE}/${OLD_SEASON}/men/teams/${team.team_id}/`);
	await page.waitForLoadState('networkidle');
	expect(readFileSync(`build/${OLD_SEASON}/men/teams/${team.team_id}/index.html`, 'utf8')).toContain(chunk);
	expect(requested.filter((url) => url.endsWith(chunk))).not.toEqual([]);

	const players = `build/${OLD_SEASON}/men/players`;
	const player = readdirSync(players, { withFileTypes: true }).find((entry) => entry.isDirectory())!.name;
	for (const path of ['men', 'men/standings', `men/players/${player}`]) {
		requested.length = 0;
		await page.goto(`${BASE}/${OLD_SEASON}/${path}/`);
		await page.waitForLoadState('networkidle');
		expect(readFileSync(`build/${OLD_SEASON}/${path}/index.html`, 'utf8'), path).not.toContain(chunk);
		expect(
			requested.filter((url) => url.endsWith(chunk)),
			path
		).toEqual([]);
	}
});
