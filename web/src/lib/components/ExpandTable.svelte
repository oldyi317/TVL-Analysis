<!--
	擁有展開式明細表的共用骨架：展開狀態、展開鈕與 aria-controls／aria-expanded 接線、展開列與自動計算的 colspan。
	儲存格、展開內容、寬窄門檻與各表外觀留在呼叫端，因為三張表的寬窄門檻各有設計原因（見 web/DESIGN.md「展開式明細表」），且容器查詢條件無法吃 CSS 變數。
-->
<script module lang="ts">
	export type ExpandColumn = {
		label: string;
		class?: string;
		wide?: boolean;
	};
</script>

<script lang="ts" generics="T">
	import type { Snippet } from 'svelte';
	import type { HTMLTableAttributes } from 'svelte/elements';
	import Icon from './Icon.svelte';

	type Props = Omit<HTMLTableAttributes, 'class'> & {
		columns: readonly ExpandColumn[];
		rows: readonly T[];
		key: (row: T) => string | number;
		toggleLabel: (row: T) => string;
		cells: Snippet<[T]>;
		detail: Snippet<[T]>;
	};

	let { columns, rows, key, toggleLabel, cells, detail, ...rest }: Props = $props();

	const uid = $props.id();
	let open = $state<Record<string | number, boolean>>({});

	const colspan = $derived(columns.filter((col) => !col.wide).length + 1);
	const colClass = (col: ExpandColumn) => [col.class, col.wide ? 'wide' : ''].filter(Boolean).join(' ') || undefined;
	const toggle = (k: string | number) => {
		open[k] = !open[k];
	};
</script>

<table class="expand-table" {...rest}>
	<thead>
		<tr>
			{#each columns as col, i (`${i}-${col.label}`)}
				<th scope="col" class={colClass(col)}>{col.label}</th>
			{/each}
			<th scope="col" class="toggle"><span class="sr">詳細</span></th>
		</tr>
	</thead>
	<tbody>
		{#each rows as row (key(row))}
			{@const k = key(row)}
			{@const expanded = Boolean(open[k])}
			{@const id = `${uid}-${k}`}
			<tr class="main" class:expanded>
				{@render cells(row)}
				<td class="toggle">
					<button
						type="button"
						aria-label={toggleLabel(row)}
						aria-controls={id}
						aria-expanded={expanded}
						onclick={() => toggle(k)}
					>
						<Icon name="chevron-down" size={16} />
					</button>
				</td>
			</tr>
			<tr class="detail" class:open={expanded} {id}>
				<td {colspan}>
					{@render detail(row)}
				</td>
			</tr>
		{/each}
	</tbody>
</table>

<style>
	button[aria-expanded='true'] :global(svg) {
		transform: rotate(180deg);
	}
</style>
