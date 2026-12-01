<script lang="ts">
	import type { BoxRow } from '#lib/boxScore.js';
	import BoxScoreTable from '../BoxScoreTable.svelte';

	let { home, away }: { home: BoxRow[]; away: BoxRow[] } = $props();
</script>

<BoxScoreTable rows={home} label="主隊 單場數據" />
<BoxScoreTable rows={away} label="客隊 單場數據" />
