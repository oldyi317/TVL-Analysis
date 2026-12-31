import type { ProtoEntry } from '../round2.js';
import VariantG from './VariantG.svelte';
import VariantH from './VariantH.svelte';
import VariantI from './VariantI.svelte';

export const variants: Record<'G' | 'H' | 'I', ProtoEntry> = {
	G: { label: '分區放大卡', slot: 'top', component: VariantG },
	H: { label: '雙子圖抽屜版', slot: 'bottom', component: VariantH },
	I: { label: '週次時間軸', slot: 'next', component: VariantI }
};
