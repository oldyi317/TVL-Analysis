<script lang="ts">
	import siteJson from '#lib/data/site.json';
	import { formatTaipeiMinute } from '#lib/datetime.js';
	import { COPYRIGHT_NOTICE, ISSUES_URL } from '#lib/legal.js';
	import { aboutLink, notificationsLink } from '#lib/links.js';

	const generatedAt = formatTaipeiMinute(siteJson.generated_at);
</script>

<footer>
	<p>
		資料更新時間 <time datetime={siteJson.generated_at}>{generatedAt}</time>
		·
		<span class="version">版本 {__BUILD_VERSION__}</span>
	</p>
	<p>球迷自製非官方網站，數據整理自 TVL 官網，與聯賽及各球隊無關。</p>
	<p>
		{COPYRIGHT_NOTICE}
		·
		<a href={aboutLink}>關於本站</a>
		·
		<a href={notificationsLink}>通知</a>
		·
		<a href="https://tvl.ctvba.org.tw/" target="_blank" rel="noopener">TVL 官網</a>
		·
		<a href={ISSUES_URL} target="_blank" rel="noopener">回報錯誤或許願</a>
	</p>
</footer>

<style>
	footer {
		display: grid;
		gap: var(--space-2);
		padding-block-start: var(--space-4);
		border-block-start: 1px solid var(--line);
		color: var(--text-muted);
		font-size: var(--text-md);
	}

	p {
		margin: 0;
	}

	.version {
		white-space: nowrap;
	}

	a {
		color: inherit;
		text-decoration: underline;
	}
</style>
