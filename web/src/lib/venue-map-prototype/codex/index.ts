import type { ProtoEntry } from '../round2.js';
import VariantD from './VariantD.svelte';
import VariantE from './VariantE.svelte';
import VariantF from './VariantF.svelte';

export const variants: Record<'D' | 'E' | 'F', ProtoEntry> = {
	D: { label: '滑動看本週', slot: 'top', component: VariantD },
	E: { label: '沿海岸找館', slot: 'bottom', component: VariantE },
	F: { label: '逐週行程表', slot: 'next', component: VariantF }
};
