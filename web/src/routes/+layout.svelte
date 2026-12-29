<script lang="ts">
	import '../app.css';
	import { onMount } from 'svelte';
	import { page } from '$app/state';
	import { afterNavigate } from '$app/navigation';
	import { asset, resolve } from '$app/paths';
	import OfflineBar from '#lib/components/OfflineBar.svelte';
	import SiteFooter from '#lib/components/SiteFooter.svelte';
	import SiteHeader from '#lib/components/SiteHeader.svelte';
	import TabBar from '#lib/components/TabBar.svelte';
	import TopBar from '#lib/components/TopBar.svelte';
	import UpdateBar from '#lib/components/UpdateBar.svelte';
	import { startAnalytics } from '#lib/analytics.js';
	import { browserStorage, writeGroup } from '#lib/groupMemory.js';
	import { startInstall } from '#lib/installPrompt.svelte.js';
	import { ABOUT_TITLE } from '#lib/legal.js';
	import { listLinkOf, switchLink } from '#lib/links.js';
	import { detailListOf, NOTIFICATIONS_TITLE, nextDepth } from '#lib/nav.js';
	import { reregisterDaily } from '#lib/push.svelte.js';
	import { parseId, resolveSeasonGroup } from '#lib/route.js';
	import { checkConnection, rememberPage, startServiceWorker } from '#lib/serviceWorker.svelte.js';
	import { currentSeason, findPlayerSeason, findTeam, isGroup } from '#lib/site.js';
	import type { LayoutProps } from './$types';
	import type { PageData as MatchPageData } from './[season]/[group]/matches/[game]/$types';

	let { children }: LayoutProps = $props();

	function switchHref(param: 'season' | 'group', value: string): string | undefined {
		const change = param === 'season' ? { season: value } : isGroup(value) ? { group: value } : undefined;
		if (!change) return undefined;
		// 查詢目標賽季與組別是否有這支球隊或這位球員。
		return switchLink(page.route.id, page.params, change, (place, kind, raw) => {
			const target = resolveSeasonGroup(place);
			const id = parseId(raw);
			if (!target || id === undefined) return false;
			const find = kind === 'teams' ? findTeam : findPlayerSeason;
			return find(target.season.cup_id, target.group, id) !== undefined;
		});
	}

	const group = $derived(page.params.group && isGroup(page.params.group) ? page.params.group : undefined);

	// 歷史紀錄頁不屬於任何賽季：導覽與組別切換沿用現行賽季當連結基準，不顯示賽季切換
	const onRecords = $derived(page.route.id?.startsWith('/records/') ?? false);
	const season = $derived(page.params.season ?? (onRecords ? currentSeason.name : undefined));

	// 不含賽季與組別的功能／說明頁：頂部列只有返回鈕與頁名，桌面側欄只留導覽
	const standaloneTitle = $derived(
		page.route.id === '/notifications' ? NOTIFICATIONS_TITLE : page.route.id === '/about' ? ABOUT_TITLE : undefined
	);

	// 站內瀏覽深度只留在記憶體：進站歸零，重新整理後也歸零
	let depth = $state(0);
	afterNavigate((nav) => {
		// shallow 的 goto 只改寫這筆瀏覽紀錄的 state（球隊頁展開賽事、排行榜選位置），不算多走一頁；
		// 上一頁回到改寫過的那筆時 SvelteKit 也標成 shallow，那是真的換頁，照算
		if (nav.type === 'popstate' || !nav.shallow) depth = nextDepth(depth, nav.type, 'delta' in nav ? nav.delta : 0);
		// 單場頁與球員頁的資料是獨立的資料檔，要存；球隊頁的資料打包在程式檔裡，已預存
		const detail = detailListOf(page.route.id);
		if (detail === 'matches' || detail === 'players') rememberPage(page.url.pathname, nav.type);
		void checkConnection();
		// 首頁與 /matches 只負責轉到分組頁：停在這兩頁時先不載入統計，否則進站的轉址那一跳會被算成兩次瀏覽
		if (page.route.id !== '/' && page.route.id !== '/matches') startAnalytics();
	});

	const back = $derived.by(() => {
		if (standaloneTitle) return { href: resolve('/'), canGoBack: depth > 0 };
		if (!group || !page.params.season) return undefined;
		const date = detailListOf(page.route.id) === 'matches' ? (page.data as MatchPageData).match.date : undefined;
		const href = listLinkOf(page.route.id, page.params, date);
		return href ? { href, canGoBack: depth > 0 } : undefined;
	});

	$effect(() => {
		if (group) writeGroup(browserStorage(), group);
	});

	// e2e 等到這個記號才互動：根 layout 掛載時整頁已 hydrate，SvelteKit 也在同一輪事件迴圈內接手站內連結
	onMount(() => {
		document.documentElement.dataset.hydrated = '';
		startServiceWorker();
		startInstall();
		void reregisterDaily();
	});
</script>

<svelte:head>
	<link rel="icon" type="image/png" href={asset('favicon.png')} />
	<link rel="manifest" href={resolve('/manifest.webmanifest')} />
	<link rel="apple-touch-icon" href={asset('icons/apple-touch-icon.png')} />
</svelte:head>

<TopBar {season} {group} records={onRecords} {back} title={standaloneTitle} hrefFor={switchHref} />
<SiteHeader {season} {group} records={onRecords} navOnly={standaloneTitle !== undefined} hrefFor={switchHref} />

<div class="wrap">
	<main>
		<OfflineBar />
		<UpdateBar />
		{@render children()}
	</main>
	<SiteFooter />
</div>

<TabBar {season} {group} />

<style>
	.wrap {
		display: grid;
		gap: var(--space-7);
		padding: var(--space-4) calc(var(--space-4) + var(--safe-right))
			calc(var(--space-7) + var(--tabbar-h) + var(--safe-bottom)) calc(var(--space-4) + var(--safe-left));
		min-inline-size: 0;
	}

	main {
		min-inline-size: 0;
	}

	@media (min-width: 64rem) {
		:global(body) {
			display: grid;
			grid-template-columns: var(--sidebar) minmax(0, 1fr);
			align-items: start;
		}

		.wrap {
			inline-size: 100%;
			max-inline-size: var(--content-max);
			padding: var(--space-6) var(--space-7);
		}
	}
</style>
