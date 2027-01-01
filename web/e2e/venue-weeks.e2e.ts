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
	test,
	topBar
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

const otherVenueWeekCase = primaryCase
	? (visibleWindowFor(menWeeks, primaryCase.week).find(
			(w) =>
				w.week !== primaryCase.week &&
				w.matchedVenues.length > 0 &&
				w.matchedVenues[0].name !== primaryCase.matchedVenues[0]?.name
		) ??
		menWeeks.find(
			(w) =>
				w.week !== primaryCase.week &&
				w.matchedVenues.length > 0 &&
				w.matchedVenues[0].name !== primaryCase.matchedVenues[0]?.name
		) ??
		null)
	: null;

const sameVenuePairCase = (() => {
	for (let i = 1; i < menWeeks.length; i++) {
		const prev = menWeeks[i - 1];
		const curr = menWeeks[i];
		if (
			prev.matchedVenues.length > 0 &&
			prev.matchedVenues.length === curr.matchedVenues.length &&
			prev.matchedVenues.every((v, idx) => v.name === curr.matchedVenues[idx].name)
		) {
			return { prev, curr };
		}
	}
	return null;
})();

function listenMapTransformRuns() {
	const w = window as unknown as { __mapTxRuns?: number };
	w.__mapTxRuns = 0;
	document.addEventListener('transitionrun', (ev) => {
		const target = ev.target as Element | null;
		if (target?.closest('.venue-map') && ev.propertyName === 'transform') {
			w.__mapTxRuns = (w.__mapTxRuns ?? 0) + 1;
		}
	});
}

function readMapTransformRuns(page: Page): Promise<number> {
	return page.evaluate(() => (window as unknown as { __mapTxRuns?: number }).__mapTxRuns ?? 0);
}

async function watchWorldTransformEnd(world: Locator) {
	await world.evaluate((el: HTMLElement) => {
		const w = window as unknown as { __worldTxEnds?: number[] };
		w.__worldTxEnds = [];
		el.addEventListener('transitionend', (ev) => {
			if (ev.target === el && ev.propertyName === 'transform') {
				w.__worldTxEnds!.push(ev.elapsedTime);
			}
		});
	});
}

async function waitForMapSettled(map: Locator) {
	await map.evaluate((el) =>
		Promise.all(
			[...el.querySelectorAll('.world, .borders')].flatMap((node) =>
				node.getAnimations().map((a) => a.finished)
			)
		)
	);
}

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

test('小地圖隨焦點週、切換週次與選取整季更新圓點狀態與短名稱', async ({ page }) => {
	skipIf(
		!primaryCase ||
			!otherVenueWeekCase ||
			primaryCase.matchedVenues.length === 0 ||
			otherVenueWeekCase.matchedVenues.length === 0,
		'季節',
		'現行賽季男子組無可切換的不同場館週次'
	);
	const focus = primaryCase!;
	const other = otherVenueWeekCase!;
	const focusVenue = focus.matchedVenues[0];
	const otherVenue = other.matchedVenues[0];
	expect(focusVenue.name).not.toBe(otherVenue.name);

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const map = section.getByRole('group', { name: '場館地圖' });
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });

	await expect(map.getByRole('button', { name: focusVenue.name, exact: true })).toHaveAttribute(
		'data-state',
		'selected'
	);
	await expect(map.locator('.dot-label')).toHaveText([focusVenue.short_name]);

	await weekButton(weekGroup, other.week).click();
	await expect(map.locator('button.dot[data-state="selected"]')).toHaveCount(1);
	await expect(map.getByRole('button', { name: otherVenue.name, exact: true })).toHaveAttribute(
		'data-state',
		'selected'
	);
	await expect(map.locator('.dot-label')).toHaveText([otherVenue.short_name]);

	await weekGroup.getByRole('button', { name: '整季', exact: true }).click();
	await expect(map.locator('.dot-label')).toHaveCount(0);
	await expect(map.locator('button.dot[data-state="selected"]')).toHaveCount(0);
	await expect(map.locator('button.dot[data-state="dimmed"]')).toHaveCount(0);
	expect(await map.locator('button.dot[data-state="normal"]').count()).toBeGreaterThan(0);
});

test('點一般圓點與合併圓點更新資訊區塊，鍵盤選合併清單後焦點移到清除選取，切換週次後清掉選取', async ({
	page
}) => {
	skipIf(!primaryCase, '季節', '現行賽季男子組無可選焦點週');
	const focus = primaryCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const map = section.getByRole('group', { name: '場館地圖' });
	const detailPanel = section.locator('.detail-panel');

	const singleDots = map.locator(
		'button.dot[data-kind="venue"][data-state="dimmed"]:not([tabindex="-1"])'
	);
	const clusterDots = map.locator('button.dot[data-kind="cluster"]');
	expect(await singleDots.count()).toBeGreaterThan(0);
	expect(await clusterDots.count()).toBeGreaterThan(0);

	const singleName = (await singleDots.first().getAttribute('aria-label'))!;
	await singleDots.first().click();
	await expect(detailPanel.getByRole('heading', { level: 3, name: singleName })).toBeVisible();
	await expect(detailPanel.getByRole('button', { name: '清除選取' })).toBeVisible();

	// 切到整季讓全台所有合併圓點都在舞台裁切範圍內，再測合併圓點點擊與切週清除
	await section
		.getByRole('group', { name: '比賽週清單' })
		.getByRole('button', { name: '整季', exact: true })
		.click();
	await waitForMapSettled(map);
	expect(await clusterDots.count()).toBeGreaterThan(0);

	const clusterLabel = (await clusterDots.first().getAttribute('aria-label'))!;
	const memberNames = clusterLabel.replace(/^\d+ 個場館：/, '').split('、');
	expect(memberNames.length).toBeGreaterThan(1);

	await clusterDots.first().click();
	await expect(detailPanel).toContainText(`這裡有 ${memberNames.length} 個場館，選一個：`);
	await expect(detailPanel.getByRole('button', { name: '清除選取' })).toHaveCount(0);
	for (const name of memberNames) {
		await expect(detailPanel.getByRole('button', { name })).toBeVisible();
	}

	const firstChoice = detailPanel.getByRole('button', { name: memberNames[0] });
	await firstChoice.focus();
	await page.keyboard.press('Enter');
	await expect(detailPanel.getByRole('heading', { level: 3, name: memberNames[0] })).toBeVisible();
	const clearBtn = detailPanel.getByRole('button', { name: '清除選取' });
	await expect(clearBtn).toBeVisible();
	await expect(clearBtn).toBeFocused();

	await weekButton(section.getByRole('group', { name: '比賽週清單' }), focus.week).click();
	await expect(detailPanel.getByRole('button', { name: '清除選取' })).toHaveCount(0);
});

test('手機（390x844）與桌機（1280x800）在整季與選週時圓點 aria-label 集合完全相同', async ({
	page
}) => {
	skipIf(!primaryCase, '季節', '現行賽季男子組無可選焦點週');
	const focus = primaryCase!;

	const collectLabels = async (width: number, height: number) => {
		await page.setViewportSize({ width, height });
		await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
		const section = venuesRegion(page);
		const map = section.getByRole('group', { name: '場館地圖' });
		const dots = map.locator('button.dot');
		const weekLabels = await dots.evaluateAll((els) => els.map((e) => e.getAttribute('aria-label')));
		await section
			.getByRole('group', { name: '比賽週清單' })
			.getByRole('button', { name: '整季', exact: true })
			.click();
		const allLabels = await dots.evaluateAll((els) => els.map((e) => e.getAttribute('aria-label')));
		return { weekLabels, allLabels };
	};

	const mobile = await collectLabels(390, 844);
	const desktop = await collectLabels(1280, 800);

	expect(mobile.weekLabels.length).toBeGreaterThan(0);
	expect(mobile.allLabels.length).toBeGreaterThan(0);
	expect(mobile.weekLabels).toEqual(desktop.weekLabels);
	expect(mobile.allLabels).toEqual(desktop.allLabels);
});

test('現行賽季（2026-27）男子組整季地圖有高雄鳳山與屏東合併圓點', async ({ page }) => {
	skipIf(currentSeason !== '2026-27', '季節', '現行賽季非 2026-27，無該季固定場館組合');
	await page.goto(`${BASE}/${currentSeason}/men/`);
	const section = venuesRegion(page);
	await section
		.getByRole('group', { name: '比賽週清單' })
		.getByRole('button', { name: '整季', exact: true })
		.click();
	await expect(
		section
			.getByRole('group', { name: '場館地圖' })
			.getByRole('button', { name: '2 個場館：高雄市鳳山體育館、屏東縣立體育館', exact: true })
	).toBeVisible();
});

test('圓點可用鍵盤 Tab 聚焦與 Enter 選取、非選中與選中圓點皆有焦點框且無障礙名稱正確', async ({
	page
}) => {
	skipIf(!primaryCase, '季節', '現行賽季男子組無可選焦點週');
	const focus = primaryCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const map = section.getByRole('group', { name: '場館地圖' });
	const detailPanel = section.locator('.detail-panel');

	const singleDots = map.locator('button.dot[data-kind="venue"][data-state="dimmed"]');
	const clusterDots = map.locator('button.dot[data-kind="cluster"]');
	expect(await singleDots.count()).toBeGreaterThan(0);
	expect(await clusterDots.count()).toBeGreaterThan(0);
	expect(await map.locator('button.dot[data-state="selected"]').count()).toBe(1);

	const singleName = (await singleDots.first().getAttribute('aria-label'))!;
	const clusterLabel = (await clusterDots.first().getAttribute('aria-label'))!;
	await expect(map.getByRole('button', { name: singleName, exact: true })).toBeVisible();
	expect(clusterLabel).toMatch(/^\d+ 個場館：/);
	await expect(map.getByRole('button', { name: clusterLabel, exact: true })).toBeVisible();

	const expandBtn = section.locator('button.expand-btn');
	if ((await expandBtn.count()) > 0) {
		await expandBtn.focus();
	} else {
		await section.locator('.week-list button').last().focus();
	}

	const dotCount = await map.locator('button.dot:not([tabindex="-1"])').count();
	expect(dotCount).toBeGreaterThan(0);
	let checkedNonSelected = false;
	let checkedSelected = false;

	for (let i = 0; i < dotCount; i++) {
		await page.keyboard.press('Tab');
		const focusedDot = map.locator('button.dot:focus');
		await expect(focusedDot).toHaveCount(1);

		const info = await focusedDot.evaluate((btn) => {
			const mark = btn.querySelector('.mark')!;
			const markCss = getComputedStyle(mark);
			const other = btn.parentElement!.querySelector('button.dot:not(:focus) .mark');
			return {
				state: btn.getAttribute('data-state'),
				outlineStyle: markCss.outlineStyle,
				outlineWidth: markCss.outlineWidth,
				otherOutlineStyle: other ? getComputedStyle(other).outlineStyle : null
			};
		});

		if (info.state !== 'selected' && !checkedNonSelected) {
			expect(info.outlineStyle).toBe('solid');
			expect(info.outlineWidth).toBe('2px');
			expect(info.otherOutlineStyle).toBe('none');
			checkedNonSelected = true;
		} else if (info.state === 'selected' && !checkedSelected) {
			expect(info.outlineStyle).toBe('solid');
			expect(info.outlineWidth).toBe('2px');
			checkedSelected = true;
		}
		if (checkedNonSelected && checkedSelected) break;
	}

	expect(checkedNonSelected).toBe(true);
	expect(checkedSelected).toBe(true);

	const beforeDetailText = await detailPanel.innerText();
	await page.keyboard.press('Enter');
	await expect.poll(() => detailPanel.innerText()).not.toBe(beforeDetailText);
});

test('手機寬度 390x844 下每一顆圓點的觸控範圍寬高皆不小於 44px（整季與拉近狀態）', async ({
	page
}) => {
	skipIf(!primaryCase, '季節', '現行賽季男子組無可選焦點週');
	await page.setViewportSize({ width: 390, height: 844 });
	await openWithClock(page, `${BASE}/${currentSeason}/men/`, primaryCase!.earliestDate);

	const section = venuesRegion(page);
	const dots = section.locator('.venue-map button.dot');
	const checkBoxes = async () => {
		const count = await dots.count();
		expect(count).toBeGreaterThan(0);
		for (let i = 0; i < count; i++) {
			const box = (await dots.nth(i).boundingBox())!;
			expect(box.width).toBeGreaterThanOrEqual(44);
			expect(box.height).toBeGreaterThanOrEqual(44);
		}
	};

	await checkBoxes();
	await section
		.getByRole('group', { name: '比賽週清單' })
		.getByRole('button', { name: '整季', exact: true })
		.click();
	await expect(section.locator('.venue-map .dot-label')).toHaveCount(0);
	await checkBoxes();
});

test('手機寬度展開全部週次往下捲時地圖黏在頂部列下方且完整在視窗內，收回後回到卡片上緣', async ({
	page
}) => {
	skipIf(!primaryCase || totalWeeks < 4, '季節', '現行賽季男子組週數不足 4 週');
	await page.setViewportSize({ width: 390, height: 844 });
	await openWithClock(page, `${BASE}/${currentSeason}/men/`, primaryCase!.earliestDate);

	const section = venuesRegion(page);
	const card = section.locator('.venue-card');
	const map = section.locator('.venue-map');
	const weekCol = section.locator('.week-col');

	const beforeOffset = await Promise.all([map.boundingBox(), weekCol.boundingBox()]).then(
		([m, w]) => m!.y - w!.y
	);

	await section.getByRole('button', { name: `全部 ${totalWeeks} 週` }).click();
	const midWeek = section.locator('button.week-row:not(.all-row)').nth(Math.floor(totalWeeks / 2));
	await midWeek.evaluate((el) => el.scrollIntoView({ block: 'center' }));

	const topBarBox = (await topBar(page).boundingBox())!;
	const mapDuring = (await map.boundingBox())!;
	const cardDuring = (await card.boundingBox())!;

	expect(cardDuring.y).toBeLessThan(topBarBox.y + topBarBox.height);
	expect(mapDuring.y).toBeGreaterThanOrEqual(topBarBox.y + topBarBox.height - 1);
	expect(mapDuring.y).toBeGreaterThanOrEqual(0);
	expect(mapDuring.y + mapDuring.height).toBeLessThanOrEqual(844);
	expect(mapDuring.x).toBeGreaterThanOrEqual(0);
	expect(mapDuring.x + mapDuring.width).toBeLessThanOrEqual(390);

	await section.getByRole('button', { name: '只看前後週' }).click();
	await card.evaluate((el) => {
		const top = el.getBoundingClientRect().top + window.scrollY;
		window.scrollTo(0, Math.max(0, top - 120));
	});
	const afterOffset = await Promise.all([map.boundingBox(), weekCol.boundingBox()]).then(
		([m, w]) => m!.y - w!.y
	);
	expect(Math.abs(afterOffset - beforeOffset)).toBeLessThanOrEqual(1);
});

test('縣市界線在整座島為 1.275px、拉近為 0.75px 且 stroke 等於 --line，側面 fill 等於 --text-muted、stroke 為 none', async ({
	page
}) => {
	skipIf(!primaryCase, '季節', '現行賽季男子組無可選焦點週');
	await openWithClock(page, `${BASE}/${currentSeason}/men/`, primaryCase!.earliestDate);

	const section = venuesRegion(page);
	const map = section.locator('.venue-map');
	const readStyles = () =>
		map.evaluate((el) => {
			const probe = (token: string) => {
				const span = document.createElement('span');
				span.style.color = `var(${token})`;
				el.appendChild(span);
				const color = getComputedStyle(span).color;
				span.remove();
				return color;
			};
			const borders = el.querySelector('path.borders')!;
			const land = el.querySelector('use.land')!;
			const sides = [...el.querySelectorAll('use.side')];
			const bs = getComputedStyle(borders);
			const landFill = getComputedStyle(land).fill;
			const expectedTextMuted = probe('--text-muted');
			return {
				strokeWidth: bs.strokeWidth,
				stroke: bs.stroke,
				expectedLine: probe('--line'),
				landFill,
				expectedTextMuted,
				sides: [0, 5].map((idx) => {
					const s = getComputedStyle(sides[idx]);
					return { stroke: s.stroke, fill: s.fill };
				})
			};
		});

	await page.emulateMedia({ colorScheme: 'light' });
	const zoomedLight = await readStyles();
	expect(zoomedLight.strokeWidth).toBe('0.75px');
	expect(zoomedLight.stroke).toBe(zoomedLight.expectedLine);
	for (const layer of zoomedLight.sides) {
		expect(layer.stroke).toBe('none');
		expect(layer.fill).not.toBe(zoomedLight.landFill);
		expect(layer.fill).toBe(zoomedLight.expectedTextMuted);
	}

	await page.emulateMedia({ colorScheme: 'dark' });
	const zoomedDark = await readStyles();
	expect(zoomedDark.strokeWidth).toBe('0.75px');
	expect(zoomedDark.stroke).toBe(zoomedDark.expectedLine);
	expect(zoomedDark.stroke).not.toBe(zoomedLight.stroke);
	for (const layer of zoomedDark.sides) {
		expect(layer.stroke).toBe('none');
		expect(layer.fill).not.toBe(zoomedDark.landFill);
		expect(layer.fill).toBe(zoomedDark.expectedTextMuted);
	}

	await section
		.getByRole('group', { name: '比賽週清單' })
		.getByRole('button', { name: '整季', exact: true })
		.click();
	await waitForMapSettled(map);

	await page.emulateMedia({ colorScheme: 'light' });
	const allLight = await readStyles();
	expect(allLight.strokeWidth).toBe('1.275px');
	expect(allLight.stroke).toBe(allLight.expectedLine);

	await page.emulateMedia({ colorScheme: 'dark' });
	const allDark = await readStyles();
	expect(allDark.strokeWidth).toBe('1.275px');
	expect(allDark.stroke).toBe(allDark.expectedLine);
});

test('停用 JavaScript 打開首頁時頁面內已有 .land 路徑與至少一顆 .dot 按鈕', async ({
	browser
}) => {
	const context = await browser.newContext({ javaScriptEnabled: false });
	const noJsPage = await context.newPage();
	try {
		await noJsPage.goto(`${BASE}/${currentSeason}/men/`);
		const map = noJsPage.locator('section.venues .venue-map');
		await expect(map).toBeVisible();
		const land = map.locator('use.land');
		await expect(land).toHaveCount(1);
		const href = await land.getAttribute('href');
		expect(href).toMatch(/^#.+/);
		const defPath = map.locator(`defs path[id="${href!.slice(1)}"]`);
		await expect(defPath).toHaveCount(1);
		expect(await defPath.getAttribute('d')).toBeTruthy();
		expect(await map.locator('button.dot').count()).toBeGreaterThanOrEqual(1);
	} finally {
		await context.close();
	}
});

for (const [width, height] of [
	[390, 844],
	[320, 700]
] as const) {
	test(`手機寬度 ${width}x${height} 逐週切換與選整季皆無橫向溢位，且館名不超出地圖或不相交週次清單`, async ({
		page
	}) => {
		skipIf(!primaryCase, '季節', '現行賽季男子組無可選焦點週');
		await page.setViewportSize({ width, height });
		await openWithClock(page, `${BASE}/${currentSeason}/men/`, primaryCase!.earliestDate);

		const section = venuesRegion(page);
		const map = section.locator('.venue-map');
		const weekCol = section.locator('.week-col');
		const expandBtn = section.locator('button.expand-btn');
		if ((await expandBtn.count()) > 0) {
			await expandBtn.click();
		}

		const weekRows = section.locator('button.week-row:not(.all-row)');
		const rowCount = await weekRows.count();
		expect(rowCount).toBeGreaterThan(0);

		let sawLabel = false;
		for (let i = 0; i < rowCount; i++) {
			await weekRows.nth(i).click();
			await waitForMapSettled(map);

			const overflowWeek = await page.evaluate(
				() => document.documentElement.scrollWidth - document.documentElement.clientWidth
			);
			expect(overflowWeek).toBeLessThanOrEqual(0);

			const labelLoc = map.locator('.dot-label');
			const labelCount = await labelLoc.count();
			if (labelCount > 0) {
				sawLabel = true;
				const mapBox = (await map.boundingBox())!;
				const weekBox = (await weekCol.boundingBox())!;
				for (let j = 0; j < labelCount; j++) {
					const lb = (await labelLoc.nth(j).boundingBox())!;
					expect(lb.x).toBeGreaterThanOrEqual(mapBox.x - 1);
					expect(lb.x + lb.width).toBeLessThanOrEqual(mapBox.x + mapBox.width + 1);
					const disjoint =
						lb.x + lb.width <= weekBox.x ||
						weekBox.x + weekBox.width <= lb.x ||
						lb.y + lb.height <= weekBox.y ||
						weekBox.y + weekBox.height <= lb.y;
					expect(disjoint).toBe(true);
				}
			}
		}
		expect(sawLabel).toBe(true);

		await section
			.getByRole('group', { name: '比賽週清單' })
			.getByRole('button', { name: '整季', exact: true })
			.click();
		await expect(map.locator('.dot-label')).toHaveCount(0);
		const overflowAll = await page.evaluate(
			() => document.documentElement.scrollWidth - document.documentElement.clientWidth
		);
		expect(overflowAll).toBeLessThanOrEqual(0);
	});
}

test('切週時有約 800ms 的 transform 過渡', async ({ page }) => {
	skipIf(!primaryCase || !otherVenueWeekCase, '季節', '現行賽季男子組無可切換的不同場館週次');
	const focus = primaryCase!;
	const other = otherVenueWeekCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const world = section.locator('.venue-map .world');
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });

	await watchWorldTransformEnd(world);

	const expandBtn = section.locator('button.expand-btn');
	if ((await expandBtn.count()) > 0) {
		const targetBtn = weekButton(weekGroup, other.week);
		if ((await targetBtn.count()) === 0) await expandBtn.click();
	}
	await weekButton(weekGroup, other.week).click();

	await expect
		.poll(() =>
			page.evaluate(() => (window as unknown as { __worldTxEnds?: number[] }).__worldTxEnds?.length ?? 0)
		)
		.toBeGreaterThanOrEqual(1);
	const elapsed = await page.evaluate(
		() => (window as unknown as { __worldTxEnds: number[] }).__worldTxEnds[0]
	);
	expect(elapsed).toBeGreaterThanOrEqual(0.75);
	expect(elapsed).toBeLessThanOrEqual(0.85);
});

test('減少動態效果下島照樣斜放，切換週次立即到位且無 transform 過渡', async ({ page }) => {
	skipIf(!primaryCase || !otherVenueWeekCase, '季節', '現行賽季男子組無可切換的不同場館週次');
	const focus = primaryCase!;
	const other = otherVenueWeekCase!;

	await page.emulateMedia({ reducedMotion: 'reduce' });
	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const world = section.locator('.venue-map .world');
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });

	await page.evaluate(listenMapTransformRuns);

	const before = await world.evaluate((el) => {
		const s = getComputedStyle(el);
		return { transform: s.transform, duration: s.transitionDuration };
	});
	expect(before.transform.startsWith('matrix3d(')).toBe(true);

	const expandBtn = section.locator('button.expand-btn');
	if ((await expandBtn.count()) > 0) {
		await expandBtn.click();
	}
	await weekButton(weekGroup, other.week).click();

	const after = await world.evaluate((el) => {
		const s = getComputedStyle(el);
		return {
			transform: s.transform,
			duration: s.transitionDuration
		};
	});
	expect(after.transform.startsWith('matrix3d(')).toBe(true);
	expect(after.transform).not.toBe(before.transform);
	expect(after.duration).toBe('0s');
	expect(await readMapTransformRuns(page)).toBe(0);
});

test('載入與假時鐘接手校正焦點週時不播過渡，手動切週才播', async ({ page }) => {
	skipIf(!primaryCase || !otherVenueWeekCase, '季節', '現行賽季男子組無可切換的不同場館週次');
	const focus = primaryCase!;
	const other = otherVenueWeekCase!;
	if (realFocusWeek !== null) {
		expect(focus.week).not.toBe(realFocusWeek);
	}

	await page.addInitScript(listenMapTransformRuns);

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, focus.earliestDate);
	const section = venuesRegion(page);
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });
	const world = section.locator('.venue-map .world');

	await expect(weekButton(weekGroup, focus.week)).toHaveAttribute('aria-pressed', 'true');
	expect(await readMapTransformRuns(page)).toBe(0);
	const initialTransform = await world.evaluate((el) => getComputedStyle(el).transform);

	const expandBtn = section.locator('button.expand-btn');
	if ((await expandBtn.count()) > 0) {
		await expandBtn.click();
	}
	await weekButton(weekGroup, other.week).click();
	await expect.poll(() => readMapTransformRuns(page)).toBeGreaterThan(0);

	await watchWorldTransformEnd(world);
	await weekButton(weekGroup, focus.week).click();
	await expect
		.poll(() =>
			page.evaluate(() => (window as unknown as { __worldTxEnds?: number[] }).__worldTxEnds?.length ?? 0)
		)
		.toBeGreaterThanOrEqual(1);
	const settledTransform = await world.evaluate((el) => getComputedStyle(el).transform);
	expect(settledTransform).toBe(initialTransform);
});

test('連續兩週在同一個館時切換週次鏡頭不動且無 transform 過渡', async ({ page }) => {
	skipIf(!sameVenuePairCase, '季節', '現行賽季男子組無連續兩週同館');
	const { prev, curr } = sameVenuePairCase!;

	await openWithClock(page, `${BASE}/${currentSeason}/men/`, prev.earliestDate);
	const section = venuesRegion(page);
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });
	const world = section.locator('.venue-map .world');
	const detailPanel = section.locator('.detail-panel');

	await expect(weekButton(weekGroup, prev.week)).toHaveAttribute('aria-pressed', 'true');
	const beforeTransform = await world.evaluate((el) => getComputedStyle(el).transform);

	await page.evaluate(listenMapTransformRuns);

	await weekButton(weekGroup, curr.week).click();
	await expect(weekButton(weekGroup, curr.week)).toHaveAttribute('aria-pressed', 'true');
	await expect(
		detailPanel.locator('details.week-details[open] summary', { hasText: `第 ${curr.week} 週` }).first()
	).toBeVisible();

	const checkStill = () =>
		world.evaluate(
			(el) =>
				new Promise<{ animations: number; transform: string }>((resolve) =>
					requestAnimationFrame(() =>
						requestAnimationFrame(() =>
							resolve({
								animations: el.getAnimations().length,
								transform: getComputedStyle(el).transform
							})
						)
					)
				)
		);

	const firstCheck = await checkStill();
	expect(firstCheck.animations).toBe(0);
	expect(firstCheck.transform).toBe(beforeTransform);
	expect(await readMapTransformRuns(page)).toBe(0);

	// 多等幾個動畫幀再次確認沒有延遲觸發的過渡或變形
	let settledTicks = 0;
	await expect
		.poll(async () => {
			const snap = await checkStill();
			expect(snap.animations).toBe(0);
			expect(snap.transform).toBe(beforeTransform);
			expect(await readMapTransformRuns(page)).toBe(0);
			settledTicks++;
			return settledTicks;
		})
		.toBeGreaterThanOrEqual(2);
});

test('2025-26 男子組拉近後合併圓點由整季 3 顆減為第 2 週 1 顆、第 11 週 0 顆', async ({
	page
}) => {
	await openWithClock(page, `${BASE}/2025-26/men/`, '2025-11-08');
	const section = venuesRegion(page);
	const map = section.getByRole('group', { name: '場館地圖' });
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });
	const clusters = map.locator('button.dot[data-kind="cluster"]');

	await expect(weekButton(weekGroup, 2)).toHaveAttribute('aria-pressed', 'true');
	await expect(clusters).toHaveCount(1);

	await section.locator('button.expand-btn').click();
	await weekButton(weekGroup, 11).click();
	await expect(clusters).toHaveCount(0);

	await weekGroup.getByRole('button', { name: '整季', exact: true }).click();
	await expect(clusters).toHaveCount(3);
});

test('2025-26 男子組手機寬度 390x844 拉近時超出舞台圓點設 tabindex="-1"（仍可讀取與點擊），整季皆無且 Tab 僅走訪地圖內圓點', async ({
	page
}) => {
	await page.setViewportSize({ width: 390, height: 844 });
	await openWithClock(page, `${BASE}/2025-26/men/`, '2025-12-06');

	const section = venuesRegion(page);
	const map = section.getByRole('group', { name: '場館地圖' });
	const weekGroup = section.getByRole('group', { name: '比賽週清單' });

	await expect(weekButton(weekGroup, 6)).toHaveAttribute('aria-pressed', 'true');

	const checkWeek6 = await map.evaluate((m) => {
		const mr = m.getBoundingClientRect();
		const dots = [...m.querySelectorAll('button.dot')];
		return dots.map((b) => {
			const br = b.getBoundingClientRect();
			const cx = br.left + br.width / 2;
			const cy = br.top + br.height / 2;
			const inside = cx >= mr.left && cx <= mr.right && cy >= mr.top && cy <= mr.bottom;
			return {
				label: b.getAttribute('aria-label'),
				tabIndexAttr: b.getAttribute('tabindex'),
				hasInert: b.hasAttribute('inert'),
				ariaHidden: b.getAttribute('aria-hidden'),
				inside
			};
		});
	});
	const offstageDots = checkWeek6.filter((d) => d.tabIndexAttr === '-1');
	const activeDots = checkWeek6.filter((d) => d.tabIndexAttr === null);
	expect(offstageDots).toHaveLength(3);
	expect(activeDots).toHaveLength(7);
	for (const d of activeDots) expect(d.inside).toBe(true);
	for (const d of offstageDots) {
		expect(d.inside).toBe(false);
		expect(d.label).toBeTruthy();
		expect(d.hasInert).toBe(false);
		expect(d.ariaHidden).toBeNull();
	}

	const expandBtn = section.locator('button.expand-btn');
	await expandBtn.focus();

	const mapBox = (await map.boundingBox())!;
	for (let i = 0; i < activeDots.length; i++) {
		await page.keyboard.press('Tab');
		const focusedDot = map.locator('button.dot:focus');
		await expect(focusedDot).toHaveCount(1);
		const box = (await focusedDot.boundingBox())!;
		const cx = box.x + box.width / 2;
		const cy = box.y + box.height / 2;
		expect(cx).toBeGreaterThanOrEqual(mapBox.x);
		expect(cx).toBeLessThanOrEqual(mapBox.x + mapBox.width);
		expect(cy).toBeGreaterThanOrEqual(mapBox.y);
		expect(cy).toBeLessThanOrEqual(mapBox.y + mapBox.height);

		const outline = await focusedDot.evaluate((btn) => {
			const s = getComputedStyle(btn.querySelector('.mark')!);
			return { style: s.outlineStyle, width: s.outlineWidth };
		});
		expect(outline.style).toBe('solid');
		expect(outline.width).toBe('2px');
	}
	await page.keyboard.press('Tab');
	await expect(map.locator('button.dot:focus')).toHaveCount(0);

	await weekGroup.getByRole('button', { name: '整季', exact: true }).click();
	await expect(map.locator('button.dot[tabindex="-1"]')).toHaveCount(0);
});
