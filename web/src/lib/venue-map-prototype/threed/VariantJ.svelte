<script lang="ts">
	import type { VenueModel } from '../model.svelte.js';
	import Shell from './Shell.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();
</script>

<Shell {model} {season} code="J" />
