import assert from 'node:assert/strict';
import type { Locator } from '@playwright/test';
import { BASE, readJson, seasonsData, skipIf, expect, test } from './helpers.js';

const entries = readJson('leaders').leaders;
const seasonName = (cup: number) => seasonsData.seasons.find((s: { cup_id: number }) => s.cup_id === cup).name;
const entry = entries.find((e: { group: string }) => e.group === 'women');
const url = `${BASE}/${seasonName(entry.cup_id)}/women/leaders/`;

test('七項跳轉、吸頂 chip 與捲動的當前項目', async ({ page }) => {
	await page.goto(url);
	const nav = page.getByRole('navigation', { name: '計數榜項目' });
	await expect(nav.getByRole('link')).toHaveCount(7);
	await page.setViewportSize({ width: 1440, height: 900 });
	for (const index of [0, 1]) {
		const chip = nav.getByRole('link').nth(index);
		await chip.click();
		await expect(chip).toHaveAttribute('aria-current', 'location');
	}
	const last = nav.getByRole('link').last();
	await last.click();
	await expect(last).toHaveAttribute('aria-current', 'location');
	await expect(page.locator('#b-set_excellent h2')).toBeInViewport();
	const bottom = (await nav.boundingBox())!.y + (await nav.boundingBox())!.height;
	expect((await page.locator('#b-set_excellent h2').boundingBox())!.y).toBeGreaterThanOrEqual(bottom);
	await page.evaluate(() => window.scrollTo(0, 0));
	await expect(nav.getByRole('link').first()).toHaveAttribute('aria-current', 'location');
});

// 每個組別與寬度各自一個測試：六次整頁載入擠在同一個測試裡，整套並行時會把 30 秒用完（#257）
for (const group of ['men', 'women']) {
	const data = entries
		.filter((e: { group: string }) => e.group === group)
		.sort((a: { cup_id: number }, b: { cup_id: number }) => b.cup_id - a.cup_id)[0];
	const longest = data.boards[0].rows.reduce((a: { name: string }, b: { name: string }) =>
		a.name.length >= b.name.length ? a : b
	);
	for (const width of [390, 768, 1440]) {
		test(`${group === 'men' ? '男' : '女'}子組寬 ${width}px：長姓名、四王首屏與深淺模式`, async ({ page }) => {
			await page.setViewportSize({ width, height: 900 });
			await page.emulateMedia({ colorScheme: width === 768 ? 'dark' : 'light' });
			await page.goto(`${BASE}/${seasonName(data.cup_id)}/${group}/leaders/`);
			const kings = page.getByRole('region', { name: '本季四王' });
			await expect(kings).toBeInViewport();
			const kingBox = (await kings.boundingBox())!;
			expect(kingBox.y + kingBox.height).toBeLessThanOrEqual(900);
			const first = page.locator('#b-total_points');
			const leaderHeight = (await first.locator('tbody tr').first().boundingBox())!.height;
			expect(leaderHeight).toBeLessThanOrEqual(49);
			const expand = first.getByRole('button');
			if (await expand.count()) {
				await expand.click();
				await expect(expand).toHaveAttribute('aria-expanded', 'true');
			}
			await expect(first.getByRole('link', { name: longest.name, exact: true })).toBeVisible();
			expect(
				await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
			).toBeLessThanOrEqual(0);
			await page.getByRole('button', { name: '比率榜', exact: true }).click();
			await expect(page.getByRole('navigation', { name: '比率榜項目' }).getByRole('link')).toHaveCount(11);
			expect(
				await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
			).toBeLessThanOrEqual(0);
		});

		test(`${group === 'men' ? '男' : '女'}子組寬 ${width}px：比率榜長姓名完整顯示`, async ({ page }) => {
			const rateRows = data.boards.filter(
				(b: { kind: string; rows: unknown[] }) => b.kind === 'rate' && b.rows.length > 0
			);
			skipIf(!rateRows.length, '季節', '該組本季比率榜尚無球員達門檻');
			await page.setViewportSize({ width, height: 900 });
			await page.emulateMedia({ colorScheme: width === 768 ? 'dark' : 'light' });
			await page.goto(`${BASE}/${seasonName(data.cup_id)}/${group}/leaders/`);
			await page.getByRole('button', { name: '比率榜', exact: true }).click();
			const rateBoard = rateRows.at(-1)!;
			const rateLongest = rateBoard.rows.reduce((a: { name: string }, b: { name: string }) =>
				a.name.length >= b.name.length ? a : b
			);
			const rateCard = page.locator(`#b-${rateBoard.key}`);
			const rateExpand = rateCard.getByRole('button');
			if (await rateExpand.count()) {
				await rateExpand.click();
				await expect(rateExpand).toHaveAttribute('aria-expanded', 'true');
			}
			await expect(rateCard.getByRole('link', { name: rateLongest.name, exact: true })).toBeVisible();
			expect(
				await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
			).toBeLessThanOrEqual(0);
		});
	}
}

// 側欄出現後內容欄變窄，1440px 以上才放得下三張卡（#353）
test('各寬度的欄數：側欄出現後到 1440px 之前維持兩欄', async ({ page }) => {
	await page.goto(url);
	for (const [width, expected] of [
		[320, 1],
		[640, 2],
		[1023, 2],
		[1024, 2],
		[1280, 2],
		[1366, 2],
		[1440, 3]
	]) {
		await page.setViewportSize({ width, height: 900 });
		const columns = await page
			.locator('.boards')
			.evaluate((el) => getComputedStyle(el).gridTemplateColumns.split(' ').length);
		expect(columns, `寬 ${width}px 的欄數`).toBe(expected);
	}
});

test('各寬度下稱號榜每一列的姓名完整顯示或至少留五個字寬，稱號標籤不超出球員欄', async ({ page }) => {
	const titled = entry.boards.filter(
		(b: { key: string; rows: { title?: string }[] }) => b.key !== 'total_points' && b.rows[0]?.title
	);
	expect(titled.length).toBeGreaterThan(0);
	await page.goto(url);
	// 1100 是兩欄裡標籤留在姓名那一行、姓名最窄的寬度
	for (const width of [320, 375, 390, 640, 768, 1023, 1024, 1100, 1280, 1366, 1440]) {
		await page.setViewportSize({ width, height: 900 });
		for (const board of titled) {
			const rows = await page.locator(`#b-${board.key} tbody tr`).evaluateAll((trs) =>
				trs.map((tr) => {
					const name = tr.querySelector('.name')!;
					const tag = tr.querySelector('.tag');
					const player = tr.querySelector('a')!.getBoundingClientRect();
					return {
						name: name.textContent,
						shown: name.clientWidth,
						full: name.scrollWidth,
						height: tr.getBoundingClientRect().height,
						tagOverflow: tag ? Math.round(tag.getBoundingClientRect().right - player.right) : 0
					};
				})
			);
			expect(rows[0].name).toBe(board.rows[0].name);
			for (const row of rows) {
				const where = `寬 ${width}px ${board.label}「${row.name}」`;
				expect(row.shown, `${where}的姓名寬`).toBeGreaterThanOrEqual(Math.min(row.full, 80));
				expect(row.height, `${where}的列高`).toBeLessThanOrEqual(49);
				expect(row.tagOverflow, `${where}的標籤超出球員欄的寬度`).toBeLessThanOrEqual(0);
			}
		}
		expect(await page.evaluate(() => document.documentElement.scrollWidth), `寬 ${width}px 的頁寬`).toBe(width);
	}
});

test('鍵盤切分段，切換不重新載入', async ({ page }) => {
	await page.goto(url);
	let navigations = 0;
	page.on('framenavigated', (frame) => {
		if (frame === page.mainFrame()) navigations++;
	});
	const rate = page.getByRole('button', { name: '比率榜', exact: true });
	await rate.focus();
	await page.keyboard.press('Enter');
	await expect(rate).toHaveAttribute('aria-pressed', 'true');
	await expect(page.locator('#b-total_points')).toHaveCount(0);
	const nav = page.getByRole('navigation', { name: '比率榜項目' });
	const rates = entry.boards.filter((b: { kind: string }) => b.kind === 'rate');
	await expect(nav.getByRole('link')).toHaveCount(rates.length);
	for (const board of rates) {
		const card = page.locator(`#b-${board.key}`);
		await expect(card.getByRole('heading', { name: board.label, exact: true })).toBeAttached();
		await expect(card.getByText(board.threshold, { exact: true })).toBeAttached();
		if (board.rows.length) {
			const row = board.rows[0];
			await expect(card.getByText(`${row.numerator}／${row.denominator}`, { exact: true }).first()).toBeAttached();
		} else await expect(card.getByText('尚無球員達門檻')).toBeAttached();
	}
	// 錨點會觸發同文件導航；分段本身應維持相同 document。
	const before = navigations;
	await page.getByRole('button', { name: '計數榜', exact: true }).click();
	await expect(page.locator('#b-total_points')).toBeVisible();
	expect(navigations).toBe(before);
});

test('鍵盤操作比率榜 chip 與展開按鈕', async ({ page }) => {
	const rates = entry.boards.filter((b: { kind: string }) => b.kind === 'rate');
	const expandable = rates.find(
		(b: { rows: { rank: number }[] }) => b.rows.length > 10 && b.rows.at(-1)!.rank > b.rows[9].rank
	);
	skipIf(!expandable, '季節', '沒有能展開更多名次的比率榜');
	await page.goto(url);
	await page.getByRole('button', { name: '比率榜', exact: true }).click();
	const nav = page.getByRole('navigation', { name: '比率榜項目' });
	const chip = nav.getByRole('link', { name: expandable.label, exact: true });
	await chip.focus();
	await page.keyboard.press('Enter');
	await expect(page.locator(`#b-${expandable.key} h2`)).toBeInViewport();
	const button = page.locator(`#b-${expandable.key}`).getByRole('button');
	await button.focus();
	await page.keyboard.press('Enter');
	await expect(button).toHaveAttribute('aria-expanded', 'true');
	await page.keyboard.press('Enter');
	await expect(button).toHaveAttribute('aria-expanded', 'false');
});

test('比率榜錨點進站與歷史返回會選對分段並捲到卡片', async ({ page }) => {
	await page.goto(`${url}#b-serve_point_rate`);
	await expect(page.getByRole('button', { name: '比率榜', exact: true })).toHaveAttribute('aria-pressed', 'true');
	await expect(page.locator('#b-serve_point_rate h2')).toBeInViewport();
	await page.getByRole('button', { name: '計數榜', exact: true }).click();
	await page.getByRole('navigation', { name: '計數榜項目' }).getByRole('link', { name: '總得分', exact: true }).click();
	await page.goBack();
	await expect(page.getByRole('button', { name: '比率榜', exact: true })).toHaveAttribute('aria-pressed', 'true');
	await expect(page.locator('#b-serve_point_rate h2')).toBeInViewport();
});

const perSetKeys = [
	['points_per_set', '每局得分'],
	['attack_points_per_set', '每局攻擊得分'],
	['blocks_per_set', '每局攔網'],
	['serve_points_per_set', '每局發球得分'],
	['receive_excellent_per_set', '每局接發球到位']
] as const;

test('每個賽季都有每局攔網與四個新每局項目榜，項目列可跳轉', async ({ page }) => {
	for (const [key] of perSetKeys) {
		expect(entries.every((e: typeof entry) => e.boards.some((b: { key: string }) => b.key === key))).toBe(true);
	}
	await page.setViewportSize({ width: 390, height: 844 });
	await page.goto(`${url}#b-blocks_per_set`);
	await expect(page.locator('#b-blocks_per_set')).toBeVisible();
	const nav = page.getByRole('navigation', { name: '比率榜項目' });
	await expect(nav.getByRole('link', { name: '每局攔網', exact: true })).toBeVisible();
	for (const [key, label] of perSetKeys.filter(([k]) => k !== 'blocks_per_set')) {
		const chip = nav.getByRole('link', { name: label, exact: true });
		await chip.click();
		await expect(chip).toHaveAttribute('aria-current', 'location');
		const card = page.locator(`#b-${key}`);
		await expect(card.locator('h2')).toBeInViewport();
		const navBox = (await nav.boundingBox())!;
		expect((await card.locator('h2').boundingBox())!.y).toBeGreaterThanOrEqual(navBox.y + navBox.height);
		const board = entry.boards.find((b: { key: string }) => b.key === key);
		await expect(card.getByText(board.threshold, { exact: true })).toBeVisible();
	}
});

for (const [key, label] of perSetKeys.filter(([k]) => k !== 'blocks_per_set')) {
	test(`${label}榜數值不帶百分比符號並顯示分子與分母`, async ({ page }) => {
		const board = entry.boards.find((b: { key: string }) => b.key === key);
		skipIf(!board.rows.length, '季節', `${label}榜沒有球員達門檻`);
		await page.setViewportSize({ width: 390, height: 844 });
		await page.goto(`${url}#b-${key}`);
		const card = page.locator(`#b-${key}`);
		const firstCell = card.locator('tbody td.num').first();
		await expect(firstCell).not.toContainText('%');
		await expect(firstCell).toContainText(`${board.rows[0].numerator}／${board.rows[0].denominator}`);
	});
}

test('比率榜項目列在 390 與 1440 寬度跳到最後一榜與第一榜時，當前項目完整落在項目列可視範圍內', async ({ page }) => {
	const nav = page.getByRole('navigation', { name: '比率榜項目' });
	const firstChip = nav.getByRole('link', { name: '攻擊成功率', exact: true });
	const lastChip = nav.getByRole('link', { name: '每局接發球到位', exact: true });
	const fullyInsideNav = async (chip: Locator) => {
		const navBox = await nav.boundingBox();
		const chipBox = await chip.boundingBox();
		if (!navBox || !chipBox) return false;
		return chipBox.x >= navBox.x - 0.5 && chipBox.x + chipBox.width <= navBox.x + navBox.width + 0.5;
	};
	for (const width of [390, 1440]) {
		await page.setViewportSize({ width, height: 900 });
		await page.goto(url);
		await page.getByRole('button', { name: '比率榜', exact: true }).click();
		await page.evaluate(() => {
			window.location.hash = '#b-receive_excellent_per_set';
		});
		await expect(lastChip).toHaveAttribute('aria-current', 'location');
		await expect.poll(() => fullyInsideNav(lastChip)).toBe(true);
		await page.evaluate(() => {
			window.location.hash = '#b-attack_success_rate';
		});
		await expect(firstChip).toHaveAttribute('aria-current', 'location');
		await expect.poll(() => fullyInsideNav(firstChip)).toBe(true);
	}
});

for (const cup of [20, 21, 22]) {
	test(`第 ${cup} 季排行榜 smoke、觸控與減少動態`, async ({ page }) => {
		await page.emulateMedia({ reducedMotion: 'reduce', colorScheme: cup === 21 ? 'dark' : 'light' });
		await page.goto(`${BASE}/${seasonName(cup)}/men/leaders/`);
		await expect(page.getByRole('heading', { level: 1 })).toHaveText(`${seasonName(cup)} 男子組 排行榜`);
		await expect(page.getByRole('region', { name: '本季四王' })).toBeVisible();
		await expect(page.locator('main')).not.toContainText('排名');
		const rate = page.getByRole('button', { name: '比率榜', exact: true });
		expect((await rate.boundingBox())!.height).toBeGreaterThanOrEqual(44);
		const player = page.locator('#b-total_points tbody a').first();
		expect((await player.boundingBox())!.height).toBeGreaterThanOrEqual(44);
		await rate.focus();
		await page.keyboard.press('Enter');
		await expect(rate).toHaveAttribute('aria-pressed', 'true');
		await expect(page.getByRole('navigation', { name: '比率榜項目' }).getByRole('link')).toHaveCount(11);
		await expect(page.getByRole('region', { name: '本季四王' })).toHaveCSS('animation-name', 'none');
	});
}

test('歷史榜單沿用當季隊名，隊徽載入失敗退回簡稱', async ({ page }) => {
	await page.route('**/logos/**', (route) => route.abort());
	await page.goto(`${BASE}/2024-25/men/leaders/`);
	const card = page.locator('#b-total_points');
	await card.getByRole('button', { name: /展開全部/ }).click();
	// 第 20 季的隊名仍為桃園臺產，第 22 季才改為龍邁建設。
	await expect(card.getByRole('img', { name: '桃園臺產', exact: true }).first()).toBeVisible();
	await expect(card.getByRole('img', { name: '龍邁建設', exact: true })).toHaveCount(0);
	await expect(card.locator('img')).toHaveCount(0);
	await card.getByRole('link').first().click();
	await expect(page).toHaveURL(/\/2024-25\/men\/players\/\d+\//);
});

for (const [cup, group] of [
	[22, 'men'],
	[22, 'women'],
	[20, 'men']
] as const) {
	test(`第 ${cup} 季${group === 'men' ? '男' : '女'}子組量率散點：四個技術分頁與以表格檢視`, async ({ page }) => {
		const scope = entries.find((e: { cup_id: number; group: string }) => e.cup_id === cup && e.group === group);
		assert.ok(scope, '該季該組沒有單場數據');
		await page.goto(`${BASE}/${seasonName(cup)}/${group}/leaders/`);
		const frame = page.getByRole('region', { name: '量率散點' });
		await expect(frame.getByRole('heading', { level: 2, name: '量率散點' })).toBeVisible();
		const tabs = frame.getByRole('group', { name: '選擇量率散點技術' }).getByRole('button');
		await expect(tabs).toHaveText(['攻擊', '接發球', '防守', '舉球']);
		await expect(tabs.first()).toHaveAttribute('aria-pressed', 'true');
		await expect(frame.getByRole('img', { name: '量率散點：攻擊' })).toBeVisible();
		const setting = frame.getByRole('button', { name: '舉球', exact: true });
		await setting.click();
		await expect(setting).toHaveAttribute('aria-pressed', 'true');
		await expect(tabs.first()).toHaveAttribute('aria-pressed', 'false');
		const points = scope.volume_rates.find((v: { key: string }) => v.key === 'set_excellent_rate').points;
		if (points.length === 0) {
			await expect(frame.getByText('尚無球員達門檻')).toBeVisible();
			return;
		}
		await expect(frame.getByRole('img', { name: '量率散點：舉球' })).toBeVisible();
		await frame.getByRole('button', { name: '以表格檢視' }).click();
		const table = frame.getByRole('table', { name: '量率散點：舉球' });
		await expect(table.getByRole('columnheader', { name: '舉球到位率' })).toBeVisible();
		await expect(table.getByRole('row')).toHaveCount(points.length + 1);
		expect(
			await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
		).toBeLessThanOrEqual(0);
	});
}
