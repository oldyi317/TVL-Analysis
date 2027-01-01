<script module lang="ts">
	import type { ExpandColumn } from '../ExpandTable.svelte';

	type SampleRow = {
		id: string;
		name: string;
		score: number;
		extraOne: string;
		extraTwo: string;
	};

	const COLUMNS: ExpandColumn[] = [
		{ label: '項目' },
		{ label: '主值', class: 'num' },
		{ label: '次要一', class: 'num', wide: true },
		{ label: '次要二', wide: true },
		{ label: '備註' }
	];

	const ROWS: SampleRow[] = [
		{ id: 'a', name: '甲', score: 10, extraOne: '甲-次要一', extraTwo: '甲-次要二' },
		{ id: 'b', name: '乙', score: 20, extraOne: '乙-次要一', extraTwo: '乙-次要二' }
	];
</script>

<script lang="ts">
	import ExpandTable from '../ExpandTable.svelte';

	let { twice = false }: { twice?: boolean } = $props();
</script>

{#snippet tableBlock(label: string)}
	<ExpandTable
		columns={COLUMNS}
		rows={ROWS}
		key={(row) => row.id}
		toggleLabel={(row) => `${row.name}詳情`}
		aria-label={label}
	>
		{#snippet cells(row)}
			<th scope="row">{row.name}</th>
			<td class="num">{row.score}</td>
			<td class="num wide">{row.extraOne}</td>
			<td class="wide">{row.extraTwo}</td>
			<td>—</td>
		{/snippet}
		{#snippet detail(row)}
			<!-- dt 與 dd 之間不能多出空白 -->
			<!-- prettier-ignore -->
			<dl>
				<div><dt>次要一</dt><dd>{row.extraOne}</dd></div>
				<div><dt>次要二</dt><dd>{row.extraTwo}</dd></div>
			</dl>
		{/snippet}
	</ExpandTable>
{/snippet}

{@render tableBlock('範例表格一')}
{#if twice}
	{@render tableBlock('範例表格二')}
{/if}
