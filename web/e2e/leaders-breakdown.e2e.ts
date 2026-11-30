import { BASE, expect, test } from './helpers.js';

test('總得分榜展開後可讀出三項分數，各寬度都看得到完整長姓名', async ({ page }) => {
	await page.goto(`${BASE}/2024-25/women/leaders/`);
	const card = page.getByRole('region', { name: '總得分', exact: true });
	await card.getByRole('button', { name: /展開全部/ }).click();
	const name = 'Jarasporn Bundasak';
	const row = card.getByRole('row').filter({ has: page.getByRole('link', { name, exact: true }) });
	await expect(row.getByRole('cell').last()).toMatchAriaSnapshot('- cell /185\\s*攻擊得分\\s*128\\s*攔網得分\\s*46\\s*發球得分\\s*11/');
	for (const width of [375, 390, 768, 1440]) {
		await page.setViewportSize({ width, height: 900 });
		const fullName = row.getByText(name, { exact: true });
		await expect(fullName).toBeVisible();
		expect(await fullName.evaluate((el) => el.clientWidth > 0 && el.scrollWidth <= el.clientWidth)).toBe(true);
		expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
	}
});
