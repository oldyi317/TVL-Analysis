import { variants as agy } from './agy/index.js';
import { variants as codex } from './codex/index.js';
import type { ProtoEntry } from './round2.js';
import { variants as threed } from './threed/index.js';

const tag = (author: string, entries: Record<string, ProtoEntry>) =>
	Object.entries(entries).map(([key, entry]) => [key, { ...entry, author }] as const);

export const ROUND2: Record<string, ProtoEntry & { author: string }> = Object.fromEntries([
	...tag('Codex', codex),
	...tag('agy', agy),
	...tag('Claude', threed)
]);
