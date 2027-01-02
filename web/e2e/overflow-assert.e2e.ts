import type { Page } from '@playwright/test';
import { expect, expectNoPageOverflow, test } from './helpers.js';

// 鎖住 expectNoPageOverflow 本身；內容用 setContent 給，不依賴站上資料
async function render(page: Page, body: string) {
	await page.setViewportSize({ width: 320, height: 700 });
	await page.setContent(
		`<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1"><body style="margin:0">${body}`
	);
}
const failureMessage = (page: Page, options?: Parameters<typeof expectNoPageOverflow>[1]) =>
	expectNoPageOverflow(page, options).then(
		() => '',
		(error: Error) => error.message
	);
const scroller = (cell: string) =>
	`<div style="overflow-x:auto"><table style="width:600px"><tr><th style="width:500px">隊伍</th><th>${cell}</th></tr><tr><td>甲</td><td>乙</td></tr></table></div>`;

test('可橫向捲動容器裡的寬表不算整頁溢出', async ({ page }) => {
	await render(page, scroller('詳細'));
	await expectNoPageOverflow(page);
});

test('逸出捲動容器的絕對定位元素：列出它，不列表格與儲存格', async ({ page }) => {
	await render(page, scroller('<span class="escaped" style="position:absolute">詳細</span>'));
	const message = await failureMessage(page);
	expect(message).toMatch(/整頁橫向溢出 \d+px（畫面寬 320px）/);
	expect(message).toMatch(/<span class="escaped">.*右緣.*寬.*詳細/);
	expect(message).not.toMatch(/<(div|table|tbody|tr|th|td)\b/);
});

const tooWide = '<div class="too-wide" style="width:600px">太寬</div>';

test('撐寬整頁的過寬元素：列出它', async ({ page }) => {
	await render(page, tooWide);
	expect(await failureMessage(page)).toMatch(
		/整頁橫向溢出 280px（畫面寬 320px）\n<div class="too-wide"> 右緣 600px、寬 600px：太寬\n/
	);
});

test('只列最內層元素，後面附上同樣超出的祖先', async ({ page }) => {
	await render(page, '<div class="outer box" style="width:600px"><p class="inner" style="margin:0">字</p></div>');
	const message = await failureMessage(page);
	expect(message).toMatch(/^<p class="inner">.*字（在 div\.outer 裡）$/m);
	expect(message).not.toMatch(/^<div/m);
});

test('過寬表格直接撐寬整頁：祖先路徑看得出是哪張表，最多三層', async ({ page }) => {
	await render(
		page,
		'<div class="frame" style="width:600px"><table class="wide" style="width:600px"><tr><td style="width:500px">甲</td><td>乙</td></tr></table></div>'
	);
	expect(await failureMessage(page)).toMatch(/^<td class="">.*乙（在 tr › tbody › table\.wide 裡）$/m);
});

test('position: fixed 的元素超出畫面不列', async ({ page }) => {
	await render(page, `${tooWide}<div class="pinned" style="position:fixed;left:700px;width:50px">釘住</div>`);
	const message = await failureMessage(page);
	expect(message).toContain('too-wide');
	expect(message).not.toContain('pinned');
});

test('overflow-x: hidden 容器裡的過寬內容不算溢出，也不列', async ({ page }) => {
	const hidden = '<div style="overflow-x:hidden"><div class="cut" style="width:900px">裁掉</div></div>';
	await render(page, hidden);
	await expectNoPageOverflow(page);
	await render(page, hidden + tooWide);
	const message = await failureMessage(page);
	expect(message).toContain('too-wide');
	expect(message).not.toContain('"cut"');
});

test('捲動容器裡建立包含區塊的祖先，裁得到它的絕對定位子孫', async ({ page }) => {
	const blocks = [
		'position:relative',
		'transform:translateX(0)',
		'filter:blur(0)',
		'perspective:100px',
		'translate:0',
		'rotate:0deg',
		'scale:1',
		'contain:layout',
		'contain:paint',
		'contain:strict;height:20px',
		'contain:content',
		'will-change:transform',
		'will-change:perspective',
		'will-change:filter'
	];
	const inside = blocks.map(
		(style) =>
			`<div style="overflow-x:auto"><div style="${style}"><span data-block="${style}" style="position:absolute;left:600px">字</span>字</div></div>`
	);
	await render(page, inside.join('') + tooWide);
	const message = await failureMessage(page);
	expect(message).toContain('too-wide');
	expect(message).not.toContain('<span');
});

test('超出畫面不到 0.5px 的元素不列', async ({ page }) => {
	await render(page, `<div class="almost" style="width:320.4px">差一點</div>${tooWide}`);
	const message = await failureMessage(page);
	expect(message).toContain('too-wide');
	expect(message).not.toContain('almost');
});

test('元兇超過 8 個時只列 8 行', async ({ page }) => {
	await render(page, tooWide.repeat(10));
	expect((await failureMessage(page)).match(/^<div /gm)).toHaveLength(8);
});

test('給了 width：版面寬不等時失敗並指出版面寬，相等時通過', async ({ page }) => {
	await render(page, '<p>窄</p>');
	await expectNoPageOverflow(page, { width: 320 });
	expect(await failureMessage(page, { width: 375 })).toContain('版面寬 320px，預期 375px');
});

test('label 印在失敗訊息開頭', async ({ page }) => {
	await render(page, tooWide);
	expect(await failureMessage(page, { label: '第 3 場' })).toMatch(/^第 3 場：整頁橫向溢出/);
	expect(await failureMessage(page, { label: '第 4 場', width: 375 })).toMatch(/^第 4 場：版面寬/);
});
