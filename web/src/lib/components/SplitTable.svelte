<!--
	「這一頁賽季／歷年累計」兩種檢視的外框：切換、說明、表格卡片與沒有列時的空狀態；表格本身由呼叫端給（plain 時連外框也是）。
	選了哪一個只留在元件裡：呼叫端以 {#key} 包住，換頁面資料時回到預設。
-->
<script lang="ts" generics="Row">
	import type { Snippet } from 'svelte';
	import DataNote from './DataNote.svelte';
	import EmptyState from './EmptyState.svelte';

	let {
		name,
		season,
		seasonRows,
		allTimeRows,
		note,
		table,
		plain = false
	}: {
		name: string;
		season: string;
		seasonRows: readonly Row[];
		allTimeRows: readonly Row[];
		note: string;
		table: Snippet<[readonly Row[], string]>;
		// 呼叫端自己負責外框
		plain?: boolean;
	} = $props();

	let showAllTime = $state(false);

	const rows = $derived(showAllTime ? allTimeRows : seasonRows);
	const label = $derived(`${name}（${showAllTime ? '歷年累計' : season}）`);
</script>

<div class="segments" role="group" aria-label="{name}的範圍">
	<button type="button" aria-pressed={showAllTime ? 'false' : 'true'} onclick={() => (showAllTime = false)}>
		{season}
	</button>
	<button type="button" aria-pressed={showAllTime ? 'true' : 'false'} onclick={() => (showAllTime = true)}>
		歷年累計
	</button>
</div>
{#if rows.length > 0 && plain}
	{@render table(rows, label)}
{:else if rows.length > 0}
	<div class="card">
		<div class="scroll">{@render table(rows, label)}</div>
	</div>
{:else}
	<EmptyState title={showAllTime ? '還沒有交手過的球隊' : '這一季沒有可列的對手'} />
{/if}
<div class="note"><DataNote text={note} /></div>

<style>
	.note {
		margin-block-start: var(--space-3);
	}

	.card {
		padding: var(--space-2) var(--space-1);
	}

	.scroll {
		overflow-x: auto;
	}

	@media (min-width: 40rem) {
		.card {
			padding-inline: var(--space-3);
		}
	}

	@media (min-width: 64rem) {
		.segments {
			max-inline-size: 20rem;
		}
	}
</style>
