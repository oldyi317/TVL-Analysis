import { BASE, readJson, seasonsData, skipIf, switchGroup, expect, test } from './helpers.js';

const entries = readJson('leaders').leaders;
const seasonName = (cup: number) => seasonsData.seasons.find((s: { cup_id: number }) => s.cup_id === cup).name;
const latestMen = entries
	.filter((e: { group: string }) => e.group === 'men')
	.sort((a: { cup_id: number }, b: { cup_id: number }) => b.cup_id - a.cup_id)[0];
const season = seasonName(latestMen.cup_id);
const leadersUrl = `${BASE}/${season}/men/leaders/`;
const standingsUrl = `${BASE}/${season}/men/standings/`;
const boardCount = (kind: string) => latestMen.boards.filter((b: { kind: string }) => b.kind === kind).length;

test('帶參數打開依位置篩選並保留於分段切換', async ({ page }) => {
	await page.goto(`${leadersUrl}?pos=MB`);
	const positions = page.getByRole('group', { name: '位置' });
	const buttons = positions.getByRole('button');
	await expect(buttons).toHaveText(['全部', '主攻', '攔中', '副攻', '舉球', '自由']);
	await expect(positions.getByRole('button', { name: '攔中', exact: true })).toHaveAttribute('aria-pressed', 'true');
	await expect(positions.getByRole('button', { name: '全部', exact: true })).toHaveAttribute('aria-pressed', 'false');

	const mbCount = latestMen.boards
		.find((b: { key: string }) => b.key === 'total_points')
		.rows.filter((r: { position: string | null }) => r.position === 'MB').length;
	const totalCard = page.locator('#b-total_points');
	if (mbCount <= 10) {
		await expect(totalCard.locator('tbody tr')).toHaveCount(mbCount);
	} else {
		await expect(totalCard.getByRole('button', { name: `展開全部（${mbCount} 人）`, exact: true })).toBeVisible();
	}
	await expect(totalCard.locator('tbody tr').first().locator('td.rank')).toHaveText('1');
	await expect(page.locator('#b-set_excellent')).toContainText('這張榜只計舉球（S）');
	await expect(page.getByRole('navigation', { name: '計數榜項目' }).getByRole('link')).toHaveCount(boardCount('count'));

	await page.getByRole('button', { name: '比率榜', exact: true }).click();
	await expect(positions.getByRole('button', { name: '攔中', exact: true })).toHaveAttribute('aria-pressed', 'true');
	await expect(page.locator('#b-receive_excellent_rate')).toContainText('這個位置沒有球員達到門檻');
	await expect(page.locator('#b-set_excellent_rate')).toContainText('這張榜只計舉球（S）');
	await expect(page.getByRole('navigation', { name: '比率榜項目' }).getByRole('link')).toHaveCount(boardCount('rate'));
});

test('點選切換位置改寫網址且不新增瀏覽紀錄', async ({ page }) => {
	await page.goto(standingsUrl);
	await page.goto(leadersUrl);
	const positions = page.getByRole('group', { name: '位置' });
	await expect(positions.getByRole('button', { name: '全部', exact: true })).toHaveAttribute('aria-pressed', 'true');
	expect(new URL(page.url()).searchParams.has('pos')).toBe(false);

	await positions.getByRole('button', { name: '攔中', exact: true }).click();
	await expect(page).toHaveURL(new RegExp(`${season}/men/leaders/\\?pos=MB$`));

	await positions.getByRole('button', { name: '舉球', exact: true }).click();
	await expect(page).toHaveURL(new RegExp(`${season}/men/leaders/\\?pos=S$`));

	await positions.getByRole('button', { name: '全部', exact: true }).click();
	await expect(page).toHaveURL(new RegExp(`${season}/men/leaders/$`));

	await positions.getByRole('button', { name: '攔中', exact: true }).click();
	await expect(page).toHaveURL(new RegExp(`${season}/men/leaders/\\?pos=MB$`));

	await page.goBack();
	await expect(page).toHaveURL(new RegExp(`${season}/men/standings/$`));
});

test('無法辨識的參數顯示全部且不報錯，320px 寬度不橫向溢出', async ({ page }) => {
	const errors: Error[] = [];
	page.on('pageerror', (err) => errors.push(err));
	await page.goto(`${leadersUrl}?pos=xyz`);
	const positions = page.getByRole('group', { name: '位置' });
	await expect(positions.getByRole('button', { name: '全部', exact: true })).toHaveAttribute('aria-pressed', 'true');
	expect(errors).toEqual([]);

	await page.setViewportSize({ width: 320, height: 900 });
	expect(
		await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
	).toBeLessThanOrEqual(0);
});

test('量率散點依所選位置篩選', async ({ page }) => {
	const mbAttackCount = latestMen.volume_rates
		.find((v: { key: string }) => v.key === 'attack_success_rate')
		.points.filter((p: { position: string | null }) => p.position === 'MB').length;
	await page.goto(`${leadersUrl}?pos=MB`);
	const frame = page.getByRole('region', { name: '量率散點' });
	await frame.getByRole('button', { name: '以表格檢視' }).click();
	const table = frame.getByRole('table', { name: '量率散點：攻擊' });
	await expect(table.locator('tbody tr')).toHaveCount(mbAttackCount);
});

test('整張都是 0 的計數榜不列人，篩位置時寫明原因', async ({ page }) => {
	const position = { OH: '主攻', MB: '攔中', OP: '副攻', S: '舉球', L: '自由' } as const;
	const counts = latestMen.boards.filter((b: { kind: string }) => b.kind === 'count');
	const empty = (Object.keys(position) as (keyof typeof position)[]).flatMap((code) =>
		counts
			.filter(
				(b: { key: string; rows: { position: string | null; value: number }[] }) =>
					b.key !== 'set_excellent' && !b.rows.some((r) => r.position === code && r.value > 0)
			)
			.map((b: { key: string }) => ({ code, key: b.key }))
	);
	skipIf(!empty.length, '稀有樣本', '最新一季男子組每個位置在每張計數榜都有大於 0 的球員');
	const { code, key } = empty.find((e) => e.key === 'total_points') ?? empty[0];
	await page.goto(`${leadersUrl}?pos=${code}`);
	const card = page.locator(`#b-${key}`);
	await expect(card).toContainText('這個位置的球員這項都是 0');
	await expect(card.locator('tbody tr')).toHaveCount(0);
});

test('量率散點的說明只在篩位置時寫全部位置的中位數', async ({ page }) => {
	await page.goto(leadersUrl);
	const frame = page.getByRole('region', { name: '量率散點' });
	await expect(frame).toContainText('虛線是兩軸中位數');
	await page.getByRole('group', { name: '位置' }).getByRole('button', { name: '主攻', exact: true }).click();
	await expect(frame).toContainText('虛線是全部位置的兩軸中位數');
});

test('切換組別後位置回到全部', async ({ page }) => {
	await page.goto(`${leadersUrl}?pos=MB`);
	const positions = page.getByRole('group', { name: '位置' });
	await expect(positions.getByRole('button', { name: '攔中', exact: true })).toHaveAttribute('aria-pressed', 'true');
	await switchGroup(page, '女子', `${BASE}/${season}/women/leaders/`);
	await expect(positions.getByRole('button', { name: '全部', exact: true })).toHaveAttribute('aria-pressed', 'true');
	await expect(positions.getByRole('button', { name: '攔中', exact: true })).toHaveAttribute('aria-pressed', 'false');
	expect(new URL(page.url()).searchParams.has('pos')).toBe(false);
});
