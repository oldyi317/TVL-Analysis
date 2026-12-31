// 拋棄式原型（issue #471）：首頁場館地圖 3D 版 J–M
import { VARIANTS } from '../model.svelte.js';
import type { ProtoEntry } from '../round2.js';
import VariantJ from './VariantJ.svelte';
import VariantK from './VariantK.svelte';
import VariantL from './VariantL.svelte';
import VariantM from './VariantM.svelte';

export const variants: Record<'J' | 'K' | 'L' | 'M', ProtoEntry> = {
	J: { label: '小圖斜視 CSS', slot: 'next', component: VariantJ },
	K: { label: '小圖立體 WebGL', slot: 'next', component: VariantK },
	L: { label: '點開大圖 WebGL', slot: 'next', component: VariantL },
	M: { label: '點開大圖 CSS', slot: 'next', component: VariantM }
};

// model.variant 只認 VARIANTS 裡的代號（否則當成 A）；model.svelte.ts 不在可改範圍，改在這裡補登
Object.assign(VARIANTS, { J: '', K: '', L: '', M: '' });
