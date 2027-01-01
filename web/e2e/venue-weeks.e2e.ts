import { type Locator, type Page } from '@playwright/test';
import type { MatchEntry, VenueEntry, VenuesData } from '../src/lib/data/types.js';
import { formatTaipeiDate } from '../src/lib/datetime.js';
import { isPlayed } from '../src/lib/match.js';
import {
	BASE,
	OLD_SEASON,
	currentMatches,
	currentSeason,
	expect,
	readJson,
	skipIf,
	switchGroup,
	test
} from './helpers.js';

type WeekSummary = {
	week: number;
	earliestDate: string;
	matchedVenues: VenueEntry[];
};

const venues = (readJson('venues') as VenuesData).venues;
const venueByName = new Map(venues.map((v) => [v.name, v]));
const menMatches = currentMatches('men') as MatchEntry[];

function compareRawMatches(a: MatchEntry, b: MatchEntry): number {
	if (a.date !== b.date) return a.date < b.date ? -1 : 1;
	const ta = a.start_time ?? '';
	const tb = b.start_time ?? '';
	if (ta !== tb) return ta < tb ? -1 : 1;
	return a.game_id - b.game_id;
}

function focusWeekFor(matches: readonly MatchEntry[], today: string): number | null {
	let bestDate: string | null = null;
	let bestWeek: number | null = null;
	for (const m of matches) {
		if (m.week === null || m.date < today) continue;
		if (bestDate === null || m.date < bestDate || (m.date === bestDate && m.week < bestWeek!)) {
			bestDate = m.date;
			bestWeek = m.week;
		}
	}
	return bestWeek;
}

function summarizeWeeks(matches: readonly MatchEntry[]): WeekSummary[] {
	const sorted = [...matches].sort(compareRawMatches);
	const byWeek = new Map<number, MatchEntry[]>();
	for (const m of sorted) {
		if (m.week === null) continue;
		const list = byWeek.get(m.week);
		if (list) list.push(m);
		else byWeek.set(m.week, [m]);
	}
	return [...byWeek.keys()]
		.sort((a, b) => a - b)
		.map((week) => {
			const list = byWeek.get(week)!;
			const matchedVenues: VenueEntry[] = [];
			const seen = new Set<string>();
			for (const m of list) {
				if (!m.venue) continue;
				const entry = venueByName.get(m.venue);
				if (entry && !seen.has(entry.name)) {
					seen.add(entry.name);
					matchedVenues.push(entry);
				}
			}
			return {
				week,
				earliestDate: list[0].date,
				matchedVenues
			};
		});
}

function visibleWindowFor(weeks: readonly WeekSummary[], focusWeek: number): WeekSummary[] {
	if (weeks.length < 4) return [...weeks];
	const idx = weeks.findIndex((w) => w.week === focusWeek);
	const start = idx === -1 ? 0 : Math.max(0, Math.min(idx - 1, weeks.length - 3));
	return weeks.slice(start, start + 3);
}

const menWeeks = summarizeWeeks(menMatches);
const totalWeeks = menWeeks.length;
const hasUpcoming = menMatches.some((m) => !isPlayed(m));

const venueWeekCount = new Map<string, number>();
const seasonMatchedVenues = new Set<string>();
for (const w of menWeeks) {
	for (const v of w.matchedVenues) {
		seasonMatchedVenues.add(v.name);
		venueWeekCount.set(v.name, (venueWeekCount.get(v.name) ?? 0) + 1);
	}
}

const realToday = formatTaipeiDate(new Date());
const realFocusWeek = focusWeekFor(menMatches, realToday);

const selectableWeeks = menWeeks.filter(
	(w) => focusWeekFor(menMatches, w.earliestDate) === w.week
);
const primaryCase =
	selectableWeeks.find(
		(w) =>
			w.week !== realFocusWeek &&
			w.matchedVenues.some((v) => (venueWeekCount.get(v.name) ?? 0) >= 2)
	) ??
	selectableWeeks.find((w) => w.week !== realFocusWeek && w.matchedVenues.length > 0) ??
	selectableWeeks.find((w) => w.matchedVenues.length > 0) ??
	null;

const secondaryCase = primaryCase
	? (selectableWeeks.find((w) => w.week !== primaryCase.week && w.matchedVenues.length > 0) ??
		selectableWeeks.find((w) => w.week !== primaryCase.week) ??
		null)
	: null;

const adjacentCase = primaryCase
	? (visibleWindowFor(menWeeks, primaryCase.week).find((w) => w.week !== primaryCase.week) ?? null)
	: null;

async function openWithClock(page: Page, url: string, matchDate?: string) {
	if (matchDate) {
		// 避免假時鐘與離線探測的 5 秒逾時互相干擾
		await page.route('**/_app/version.json', (route) =>
			route.fulfill({ path: 'build/_app/version.json' })
		);
		await page.route('https://score.vstat.tw/**', (route) => route.abort());
		await page.clock.install({ time: Date.parse(`${matchDate}T12:00:00+08:00`) });
	}
	await page.goto(url);
}

function venuesRegion(page: Page): Locator {
	return page.getByRole('region', { name: '各週比賽場館' });
}

function weekButton(weekGroup: Locator, week: number): Locator {
	return weekGroup.getByRole('button', { name: new RegExp(`第 ${week} 週`) });
}

async function expectNoInnerVerticalScroll(section: Locator) {
	const scrollable = await section.evaluate((root) => {
		const els = [root, ...root.querySelectorAll('*')];
		return els
			.filter((el) => {
				const oy = getComputedStyle(el).overflowY;
				return (oy === 'auto' || oy === 'scroll') && el.scrollHeight > el.clientHeight + 1;
			})
			.map((el) => `${el.tagName}.${el.className}`);
	});
	expect(scrollable).toEqual([]);
}

test('比賽日假時鐘預設停在焦點週、切換與回到焦點週、展開與收回無內層垂直捲動', async ({ page }) => {
	skipIf(!primaryCase || !adjacentCase || totalWeeks < 4, '季節', '現行賽季男子組週數不足 4 週或無可選焦點週');
	const focus = primaryCase!;
	const other = adjacentCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	await expect(section).toBeVisible();

	const weekGroup = section.getByRole('group', { name: '比賽週清單' });
	const allButtons = weekGroup.getByRole('button');
	const numberedRows = weekGroup.locator('button.week-row:not(.all-row)');
	await expect(allButtons).toHaveCount(4);
	await expect(numberedRows).toHaveCount(3);

	const focusBtn = weekButton(weekGroup, focus.week);
	const otherBtn = weekButton(weekGroup, other.week);
	const returnBtn = section.getByRole('button', { name: '回到焦點週' });
	const detailPanel = section.locator('.detail-panel');

	await expect(focusBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(focusBtn).toContainText('焦點週');
	await expect(section).not.toContainText('本週');
	await expect(returnBtn).toHaveCount(0);
	await expect(
		detailPanel.locator('details.week-details[open] summary', { hasText: `第 ${focus.week} 週` }).first()
	).toBeVisible();
	await expectNoInnerVerticalScroll(section);

	await otherBtn.click();
	await expect(otherBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(focusBtn).toHaveAttribute('aria-pressed', 'false');
	await expect(returnBtn).toBeVisible();
	await expect(
		detailPanel.locator('details.week-details[open] summary', { hasText: `第 ${other.week} 週` }).first()
	).toBeVisible();

	await returnBtn.click();
	await expect(focusBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(otherBtn).toHaveAttribute('aria-pressed', 'false');
	await expect(returnBtn).toHaveCount(0);
	await expect(
		detailPanel.locator('details.week-details[open] summary', { hasText: `第 ${focus.week} 週` }).first()
	).toBeVisible();

	const expandBtn = section.getByRole('button', { name: `全部 ${totalWeeks} 週` });
	await expandBtn.click();
	await expect(numberedRows).toHaveCount(totalWeeks);
	await expect(allButtons).toHaveCount(totalWeeks + 1);
	const collapseBtn = section.getByRole('button', { name: '只看前後週' });
	await expect(collapseBtn).toBeVisible();
	await expect(collapseBtn).toHaveAttribute('aria-expanded', 'true');
	await expectNoInnerVerticalScroll(section);

	await collapseBtn.click();
	await expect(numberedRows).toHaveCount(3);
	await expect(section.getByRole('button', { name: `全部 ${totalWeeks} 週` })).toHaveAttribute(
		'aria-expanded',
		'false'
	);
});

test('歷史賽季預設停在整季，沒有焦點週標記與回到焦點週按鈕', async ({ page }) => {
	await page.goto(`${BASE}/${OLD_SEASON}/men/`);
	const section = venuesRegion(page);
	await expect(section).toBeVisible();

	const allBtn = section.getByRole('button', { name: '整季', exact: true });
	await expect(allBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(section.getByRole('button', { name: '回到焦點週' })).toHaveCount(0);
	await expect(section).not.toContainText('焦點週');
});

for (const [label, targetCase] of [
	['第一組日期', primaryCase],
	['第二組日期', secondaryCase]
] as const) {
	test(`假時鐘切換到不同於建置日的比賽日（${label}）時頁面接手並對準該日焦點週`, async ({ page }) => {
		skipIf(!primaryCase || !secondaryCase || !targetCase, '季節', '現行賽季男子組不足兩個不同焦點週');
		const picked = targetCase!;
		if (label === '第一組日期' && realFocusWeek !== null) {
			expect(picked.week).not.toBe(realFocusWeek);
		}

		await openWithClock(page, `${BASE}/${currentSeason}/men/`, picked.earliestDate);
		const section = venuesRegion(page);
		const weekGroup = section.getByRole('group', { name: '比賽週清單' });
		const focusBtn = weekButton(weekGroup, picked.week);
		await expect(focusBtn).toHaveAttribute('aria-pressed', 'true');
		await expect(focusBtn).toContainText('焦點週');
		await expect(section.getByRole('button', { name: '回到焦點週' })).toHaveCount(0);
	});
}

test('手動切換週次不記住：重新載入或切換組別後回到預設焦點週', async ({ page }) => {
	skipIf(!primaryCase || totalWeeks < 2, '季節', '現行賽季男子組不足兩週');
	const focus = primaryCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });
	const allBtn = weekGroup.getByRole('button', { name: '整季', exact: true });
	const focusBtn = weekButton(weekGroup, focus.week);
	const returnBtn = section.getByRole('button', { name: '回到焦點週' });

	await allBtn.click();
	await expect(allBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(returnBtn).toBeVisible();

	await page.reload();
	await expect(focusBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(returnBtn).toHaveCount(0);

	await allBtn.click();
	await expect(allBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(returnBtn).toBeVisible();

	await switchGroup(page, '女子', `${BASE}/${currentSeason}/women/`);
	await switchGroup(page, '男子', `${BASE}/${currentSeason}/men/`);
	await expect(focusBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(returnBtn).toHaveCount(0);
});

test('資訊區塊提供地圖連結與各週賽事連結，點選可連到單場頁', async ({ page }) => {
	skipIf(!primaryCase || primaryCase.matchedVenues.length === 0, '季節', '現行賽季男子組無含場館焦點週');
	const focus = primaryCase!;
	const venue = focus.matchedVenues[0];

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const detailPanel = venuesRegion(page).locator('.detail-panel');

	const mapLink = detailPanel.getByRole('link', { name: '在地圖 App 開啟' }).first();
	await expect(mapLink).toHaveAttribute(
		'href',
		`https://www.google.com/maps/search/?api=1&query=${venue.lat},${venue.lon}`
	);
	await expect(mapLink).toHaveAttribute('target', '_blank');
	await expect(mapLink).toHaveAttribute('rel', /\bnoopener\b/);

	const allDetails = detailPanel.locator('details.week-details');
	const detailsCount = await allDetails.count();
	let targetDetails = allDetails.first();
	for (let i = 0; i < detailsCount; i++) {
		const candidate = allDetails.nth(i);
		if ((await candidate.getAttribute('open')) === null) {
			targetDetails = candidate;
			break;
		}
	}
	if ((await targetDetails.getAttribute('open')) === null) {
		await targetDetails.locator('> summary').click();
		await expect(targetDetails).toHaveAttribute('open', '');
	} else {
		await targetDetails.locator('> summary').click();
		await expect(targetDetails).not.toHaveAttribute('open', '');
		await targetDetails.locator('> summary').click();
		await expect(targetDetails).toHaveAttribute('open', '');
	}

	const matchLink = targetDetails.locator('a[href*="/matches/"]').first();
	const href = await matchLink.getAttribute('href');
	expect(href).toMatch(new RegExp(`^${BASE}/${currentSeason}/men/matches/\\d+/$`));
	await matchLink.click();
	await expect(page).toHaveURL(new RegExp(`${BASE}/${currentSeason}/men/matches/\\d+/$`));
	await expect(page.locator('article.card')).toBeVisible();
});

test('從場館與賽事清單點選場館、清除選取與切換週次自動清掉選取', async ({ page }) => {
	skipIf(!primaryCase || seasonMatchedVenues.size === 0, '季節', '現行賽季男子組無可選場館');
	const focus = primaryCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const detailPanel = section.locator('.detail-panel');
	const textList = section.locator('details.text-list');

	await textList.locator('> summary').click();
	await expect(textList).toHaveAttribute('open', '');

	const focusVenueNames = new Set(focus.matchedVenues.map((v) => v.name));
	const pickButtons = textList.locator('button.dir-pick');
	const allPickNames = await pickButtons.allInnerTexts();
	const targetName =
		allPickNames.find((name) => !focusVenueNames.has(name.trim()))?.trim() ??
		allPickNames[0].trim();
	const pickBtn = pickButtons.filter({ hasText: targetName }).first();

	await pickBtn.click();
	await expect(pickBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(detailPanel.getByRole('heading', { level: 3, name: targetName })).toBeVisible();
	const clearBtn = detailPanel.getByRole('button', { name: '清除選取' });
	await expect(clearBtn).toBeVisible();

	await clearBtn.click();
	await expect(clearBtn).toHaveCount(0);
	await expect(pickBtn).toHaveAttribute('aria-pressed', 'false');
	if (focus.matchedVenues[0]) {
		await expect(
			detailPanel.getByRole('heading', { level: 3, name: focus.matchedVenues[0].name })
		).toBeVisible();
	}

	await pickBtn.click();
	await expect(clearBtn).toBeVisible();
	await section.getByRole('group', { name: '比賽週清單' }).getByRole('button', { name: '整季', exact: true }).click();
	await expect(clearBtn).toHaveCount(0);
	await expect(pickBtn).toHaveAttribute('aria-pressed', 'false');
});

test('鍵盤操作、44px 觸控高度、aria-pressed、aria-live 與切換週次保留焦點', async ({ page }) => {
	skipIf(!primaryCase || !adjacentCase || totalWeeks < 4, '季節', '現行賽季男子組週數不足 4 週');
	const focus = primaryCase!;
	const other = adjacentCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });
	const detailPanel = section.locator('.detail-panel');
	await expect(detailPanel).toHaveAttribute('aria-live', 'polite');

	const weekButtons = weekGroup.getByRole('button');
	await expect(weekGroup.locator('button[aria-pressed="true"]')).toHaveCount(1);
	await expect(weekGroup.locator('button[aria-pressed="false"]')).toHaveCount(3);
	for (const btn of await weekButtons.all()) {
		expect((await btn.boundingBox())!.height).toBeGreaterThanOrEqual(44);
	}

	const otherBtn = weekButton(weekGroup, other.week);
	await otherBtn.focus();
	await otherBtn.evaluate((el) => {
		(window as unknown as { __focusedWeekBtn?: Element }).__focusedWeekBtn = el;
	});
	await page.keyboard.press('Enter');
	await expect(otherBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(weekGroup.locator('button[aria-pressed="true"]')).toHaveCount(1);
	const sameFocusAfterEnter = await page.evaluate(
		() => document.activeElement === (window as unknown as { __focusedWeekBtn?: Element }).__focusedWeekBtn
	);
	expect(sameFocusAfterEnter).toBe(true);

	const allBtn = weekGroup.getByRole('button', { name: '整季', exact: true });
	await allBtn.focus();
	await page.keyboard.press('Space');
	await expect(allBtn).toHaveAttribute('aria-pressed', 'true');
	await expect(allBtn).toBeFocused();

	const returnBtn = section.getByRole('button', { name: '回到焦點週' });
	await returnBtn.focus();
	await page.keyboard.press('Enter');
	await expect(weekButton(weekGroup, focus.week)).toHaveAttribute('aria-pressed', 'true');
	await expect(returnBtn).toHaveCount(0);

	const expandBtn = section.getByRole('button', { name: `全部 ${totalWeeks} 週` });
	await expandBtn.focus();
	await page.keyboard.press('Space');
	await expect(weekButtons).toHaveCount(totalWeeks + 1);
	for (const btn of await weekButtons.all()) {
		expect((await btn.boundingBox())!.height).toBeGreaterThanOrEqual(44);
	}
	await section.getByRole('button', { name: '只看前後週' }).focus();
	await page.keyboard.press('Enter');
	await expect(weekButtons).toHaveCount(4);

	const textList = section.locator('details.text-list');
	const textListSummary = textList.locator('> summary');
	await textListSummary.focus();
	await page.keyboard.press('Enter');
	await expect(textList).toHaveAttribute('open', '');

	await page.keyboard.press('Tab');
	const firstPick = textList.locator('button.dir-pick').first();
	await expect(firstPick).toBeFocused();
	await page.keyboard.press('Space');
	await expect(firstPick).toHaveAttribute('aria-pressed', 'true');
	await expect(detailPanel.getByRole('button', { name: '清除選取' })).toBeVisible();

	const openMatchLinks = detailPanel.locator('details.week-details[open] a[href*="/matches/"]');
	if ((await openMatchLinks.count()) === 0) {
		const firstSummary = detailPanel.locator('details.week-details > summary').first();
		await firstSummary.focus();
		await page.keyboard.press('Enter');
		await expect(detailPanel.locator('details.week-details').first()).toHaveAttribute('open', '');
	}
	const firstMatchLink = openMatchLinks.first();
	await firstMatchLink.focus();
	await expect(firstMatchLink).toBeFocused();
	await page.keyboard.press('Enter');
	await expect(page).toHaveURL(new RegExp(`${BASE}/${currentSeason}/men/matches/\\d+/$`));
});

test('當季桌機版面（1280x800）：區塊位於下一場之後且對齊左欄', async ({ page }) => {
	skipIf(!primaryCase || !hasUpcoming, '季節', '現行賽季男子組沒有未開打賽事');
	await page.setViewportSize({ width: 1280, height: 800 });
	await openWithClock(page, `${BASE}/${currentSeason}/men/`, primaryCase!.earliestDate);

	const isFollowing = await page.evaluate(() => {
		const nextEl = document.querySelector('section.next');
		const venuesEl = document.querySelector('section.venues');
		if (!nextEl || !venuesEl) return false;
		return Boolean(nextEl.compareDocumentPosition(venuesEl) & Node.DOCUMENT_POSITION_FOLLOWING);
	});
	expect(isFollowing).toBe(true);

	const latestBox = (await page.locator('section.latest').boundingBox())!;
	const nextBox = (await page.locator('section.next').boundingBox())!;
	const standingsBox = (await page.locator('section.standings').boundingBox())!;
	const venuesBox = (await page.locator('section.venues').boundingBox())!;

	expect(Math.abs(venuesBox.x - latestBox.x)).toBeLessThanOrEqual(2);
	expect(venuesBox.y).toBeGreaterThanOrEqual(nextBox.y + nextBox.height - 1);
	expect(venuesBox.x + venuesBox.width).toBeLessThanOrEqual(standingsBox.x + 1);
});

test('歷史賽季桌機版面（1280x800）：無下一場時仍停在左欄最後、非全寬', async ({ page }) => {
	await page.setViewportSize({ width: 1280, height: 800 });
	await page.goto(`${BASE}/${OLD_SEASON}/men/`);

	await expect(page.locator('section.next')).toHaveCount(0);
	const latestBox = (await page.locator('section.latest').boundingBox())!;
	const standingsBox = (await page.locator('section.standings').boundingBox())!;
	const venuesBox = (await page.locator('section.venues').boundingBox())!;

	expect(Math.abs(venuesBox.x - latestBox.x)).toBeLessThanOrEqual(2);
	expect(Math.abs(venuesBox.width - latestBox.width)).toBeLessThanOrEqual(2);
	expect(venuesBox.y).toBeGreaterThanOrEqual(latestBox.y + latestBox.height - 1);
	expect(venuesBox.x + venuesBox.width).toBeLessThanOrEqual(standingsBox.x + 1);
});

test('手機寬度 390x844 展開前後無橫向溢位，且淺色與深色模式卡片底色與文字清楚對比', async ({ page }) => {
	skipIf(!primaryCase || totalWeeks < 4, '季節', '現行賽季男子組週數不足 4 週');
	await page.setViewportSize({ width: 390, height: 844 });
	await openWithClock(page, `${BASE}/${currentSeason}/men/`, primaryCase!.earliestDate);

	const section = venuesRegion(page);
	await expect(section).toBeVisible();

	const overflowBefore = await page.evaluate(
		() => document.documentElement.scrollWidth - document.documentElement.clientWidth
	);
	expect(overflowBefore).toBeLessThanOrEqual(0);

	await section.getByRole('button', { name: `全部 ${totalWeeks} 週` }).click();
	await section.locator('details.text-list > summary').click();

	const overflowAfter = await page.evaluate(
		() => document.documentElement.scrollWidth - document.documentElement.clientWidth
	);
	expect(overflowAfter).toBeLessThanOrEqual(0);

	const card = section.locator('.venue-card');
	await page.emulateMedia({ colorScheme: 'light' });
	const light = await card.evaluate((el) => {
		const style = getComputedStyle(el);
		return { bg: style.backgroundColor, color: style.color };
	});
	expect(light.bg).not.toBe(light.color);

	await page.emulateMedia({ colorScheme: 'dark' });
	const dark = await card.evaluate((el) => {
		const style = getComputedStyle(el);
		return { bg: style.backgroundColor, color: style.color };
	});
	expect(dark.bg).not.toBe(dark.color);
	expect(dark.bg).not.toBe(light.bg);
	expect(dark.color).not.toBe(light.color);
});
