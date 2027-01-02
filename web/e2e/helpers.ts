import { readFileSync } from 'node:fs';
import { test as base, expect, type Page } from '@playwright/test';
import type { MatchesData, PlayersData } from '../src/lib/data/types.js';
import { KINDS, pickSeason, type Kind } from './pick-season.js';

export { expect };

// 所有 e2e 都從這裡匯入 test：載入新文件的 goto／reload 等到根 layout 留下 hydration 記號才返回，
// 進頁後的第一個互動就不會早於 hydration
export const test = base.extend({
	page: async ({ page }, use) => {
		const waitHydrated =
			<A extends unknown[], R>(navigate: (...args: A) => Promise<R>) =>
			async (...args: A) => {
				const response = await navigate(...args);
				await page.locator('html[data-hydrated]').waitFor({ state: 'attached' });
				return response;
			};
		page.goto = waitHydrated(page.goto.bind(page));
		page.reload = waitHydrated(page.reload.bind(page));
		await use(page);
	}
});

export function skipIf(condition: boolean, category: '季節' | '稀有樣本', reason: string) {
	if (!condition) return;
	test.info().annotations.push({ type: 'skip-category', description: category });
	test.skip(true, reason);
}

// 在瀏覽器裡跑，整段要自給自足：page.evaluate 只序列化這一個函式
function findPageOverflow() {
	const root = document.documentElement;
	const width = root.clientWidth;
	const overflow = root.scrollWidth - width;
	if (overflow <= 0) return { overflow, width, culprits: [] };

	const isContainingBlock = (style: CSSStyleDeclaration) =>
		style.position !== 'static' ||
		[style.transform, style.filter, style.perspective, style.translate, style.rotate, style.scale].some(
			(value) => value !== 'none'
		) ||
		/layout|paint|strict|content/.test(style.contain) ||
		/transform|perspective|filter/.test(style.willChange);
	// 沿包含區塊往上走：absolute 元素和它的包含區塊之間的祖先裁不到它
	const containingBlock = (el: Element) => {
		let parent = el.parentElement;
		if (getComputedStyle(el).position !== 'absolute') return parent;
		while (parent && !isContainingBlock(getComputedStyle(parent))) parent = parent.parentElement;
		return parent;
	};
	const clipped = (el: Element) => {
		for (let node: Element | null = el; node && node !== document.body;) {
			if (getComputedStyle(node).position === 'fixed') return true;
			const block: Element | null = containingBlock(node);
			if (!block || block === document.body || block === root) return false;
			if (getComputedStyle(block).overflowX !== 'visible') return true;
			node = block;
		}
		return false;
	};
	const offenders = Array.from(document.body.querySelectorAll('*')).filter((el) => {
		const rect = el.getBoundingClientRect();
		return rect.width > 0 && rect.right + window.scrollX > width + 0.5 && !clipped(el);
	});
	const offending = new Set(offenders);
	// 只留最內層：外層容器常是被裡面的東西撐寬的
	const culprits = offenders
		.filter((el) => !offenders.some((other) => other !== el && el.contains(other)))
		.slice(0, 8)
		.map((el) => {
			const rect = el.getBoundingClientRect();
			const round = (n: number) => Math.round(n * 10) / 10;
			const name = (el.getAttribute('class') ?? '').slice(0, 60);
			const text = (el.textContent ?? '').replace(/\s+/g, ' ').trim().slice(0, 40);
			const ancestors: string[] = [];
			for (let up = el.parentElement; up && ancestors.length < 3; up = up.parentElement) {
				if (offending.has(up)) {
					ancestors.push([up.localName, ...Array.from(up.classList).slice(0, 1)].join('.'));
				}
			}
			const path = ancestors.length ? `（在 ${ancestors.join(' › ')} 裡）` : '';
			return `<${el.localName} class="${name}"> 右緣 ${round(rect.right + window.scrollX)}px、寬 ${round(rect.width)}px：${text}${path}`;
		});
	return { overflow, width, culprits };
}

// box 讓報告的位置指到呼叫它的那一行
export async function expectNoPageOverflow(page: Page, { label, width }: { label?: string; width?: number } = {}) {
	await test.step(
		'整頁不橫向溢出',
		async () => {
			const found = await page.evaluate(findPageOverflow);
			const prefix = label ? `${label}：` : '';
			if (width !== undefined) {
				const mismatch = `${prefix}版面寬 ${found.width}px，預期 ${width}px（不是溢出，檢查 viewport meta 與 CSS）`;
				expect(found.width, mismatch).toBe(width);
			}
			const message = [
				`${prefix}整頁橫向溢出 ${found.overflow}px（畫面寬 ${found.width}px）`,
				...(found.culprits.length ? found.culprits : ['沒有元素的右緣超出畫面（可能是文字、偽元素或外距撐寬）'])
			].join('\n');
			expect(found.overflow, message).toBeLessThanOrEqual(0);
		},
		{ box: true }
	);
}

export const BASE = '';
export const OLD_CUP = 20;
export const OLD_SEASON = '2024-25';
export const readJson = (name: string) => JSON.parse(readFileSync(`src/lib/data/${name}.json`, 'utf8'));
export const seasonsData = readJson('seasons');
export const currentSeason: string = seasonsData.seasons.find(
	(s: { cup_id: number }) => s.cup_id === seasonsData.current_cup_id
).name;

export function currentMatches(group: string, { requireGroup = false } = {}) {
	const data: MatchesData = readJson('matches');
	const cupId = seasonsData.current_cup_id;
	const row = data.matches.find((g) => g.cup_id === cupId && g.group === group);
	if (!row && requireGroup) throw new Error(`matches.json 沒有現行賽季（cup ${cupId}）組別 ${group} 的賽程`);
	return row?.matches ?? [];
}

export function firstCurrentMensPlayer() {
	const data: PlayersData = readJson('players');
	return data.players.find((p) => p.group === 'men' && p.seasons.some((s) => s.cup_id === seasonsData.current_cup_id));
}

// 讀匯出 JSON 的薄包裝：給 spec 取「最近一個有該資料的賽季」
export const findSeason = (kind: Kind, group = 'men') => {
	const { file, key } = KINDS[kind];
	return pickSeason(kind, group, {
		rows: readJson(file)[key ?? file],
		seasons: seasonsData.seasons,
		currentCupId: seasonsData.current_cup_id
	});
};

// 假裝是以獨立視窗開啟：只改 display-mode: standalone 的查詢，其他照原本；要在載入頁面之前呼叫
export async function asStandalone(page: Page) {
	await page.addInitScript(() => {
		const original = window.matchMedia.bind(window);
		window.matchMedia = (query) => original(query.includes('display-mode: standalone') ? 'all' : query);
	});
}

// 線上載入一頁，等 service worker 預存完、啟用並接手
export async function loadAndWaitControlled(page: Page, url: string) {
	await page.goto(url);
	await page.waitForFunction(() => navigator.serviceWorker.controller !== null);
}

// headless 不會真的變 hidden：覆寫 visibilityState 再送事件
export const setVisibility = (page: Page, value: 'hidden' | 'visible') =>
	page.evaluate((state) => {
		Object.defineProperty(document, 'visibilityState', { value: state, configurable: true });
		document.dispatchEvent(new Event('visibilitychange'));
	}, value);

export async function openMoreSheet(page: Page) {
	await page.getByRole('navigation', { name: '主要分頁' }).getByRole('button', { name: '更多' }).click();
	await expect(page.getByRole('dialog', { name: '更多' })).toBeVisible();
}

// 手機頂部列；banner 在桌面是側欄，所以組別連結的字尾「組」可有可無（手機「女子」、桌面「女子組」）
export const topBar = (page: Page) => page.getByRole('banner');
export const groupLink = (page: Page, label: '男子' | '女子') =>
	topBar(page)
		.getByRole('navigation', { name: '組別' })
		.getByRole('link', { name: new RegExp(`^${label}組?$`) });
export const seasonButton = (page: Page) => topBar(page).getByRole('button', { name: /切換賽季/ });
export const seasonSheet = (page: Page) => page.getByRole('dialog', { name: '賽季' });

export async function openSeasonSheet(page: Page) {
	await seasonButton(page).click();
	await expect(seasonSheet(page)).toBeVisible();
}

// 在頂部列點組別
export async function switchGroup(page: Page, label: '男子' | '女子', url: string) {
	await groupLink(page, label).click();
	await expect(page).toHaveURL(url);
}

// 開賽季面板選賽季；選完面板會關閉
export async function switchSeason(page: Page, season: string, url: string) {
	await openSeasonSheet(page);
	await seasonSheet(page).getByRole('link', { name: season, exact: true }).click();
	await expect(page).toHaveURL(url);
}
