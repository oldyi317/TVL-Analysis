// 首頁「各週比賽場館」那一格 gzip 後的載入量檢查（npm run check:size）。
// 量的是這一格專用的程式與樣式、輪廓成品、場館資料檔；框架與每頁共用的模組、賽事資料不算。
import { readFileSync } from 'node:fs';
import { relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { build } from 'vite';

const CELL_LIMIT = 14 * 1024;
const OUTLINE_LIMIT = 5 * 1024;

const ENTRY = 'src/lib/components/VenueWeeks.svelte';
const OWN = new Set([
	ENTRY,
	'src/lib/components/VenueMap.svelte',
	'src/lib/venueWeeks.ts',
	'src/lib/taiwanOutline.json'
]);
// svelte 與 svelte/… 另外判斷
const SHARED = new Set([
	'src/lib/components/Icon.svelte',
	'src/lib/links.ts',
	'src/lib/site.ts',
	'src/lib/match.ts'
]);

const root = fileURLToPath(new URL('..', import.meta.url));
const unknown = new Set();

const classify = {
	name: 'classify-venue-modules',
	enforce: 'pre',
	async resolveId(source, importer, options) {
		if (!importer || source.startsWith('\0')) return null;
		if (source === 'svelte' || source.startsWith('svelte/')) return { id: source, external: true };
		const resolved = await this.resolve(source, importer, { ...options, skipSelf: true });
		const path = resolved && relative(root, resolved.id.split('?')[0]);
		if (OWN.has(path)) return resolved;
		if (!SHARED.has(path)) unknown.add(source);
		return { id: source, external: true };
	}
};

const { output } = await build({
	root,
	configFile: false,
	publicDir: false,
	logLevel: 'warn',
	plugins: [classify, svelte({ configFile: false, compilerOptions: { runes: true } })],
	build: {
		write: false,
		rolldownOptions: { input: `${root}${ENTRY}`, preserveEntrySignatures: 'strict' }
	}
});

if (unknown.size) {
	for (const id of unknown) {
		console.error(`✗ 不認得的模組 ${id}：只給這一格用就加進 OWN，每一頁都會載就加進 SHARED`);
	}
	process.exit(1);
}

const js = output.flatMap((file) => (file.type === 'chunk' ? [file.code] : [])).join('');
const css = output
	.flatMap((file) => (file.fileName.endsWith('.css') ? [file.source] : []))
	.join('');
const read = (path) => readFileSync(`${root}${path}`, 'utf8');
const size = (text) => gzipSync(text).length;

const parts = {
	JS: size(js),
	CSS: size(css),
	'venues.json': size(JSON.stringify(JSON.parse(read('src/lib/data/venues.json'))))
};
const cell = Object.values(parts).reduce((sum, bytes) => sum + bytes, 0);
const outline = size(read('src/lib/taiwanOutline.json'));

for (const [name, bytes] of Object.entries(parts)) console.log(`${name}：${bytes} B`);
console.log(`輪廓 taiwanOutline.json：${outline} B（上限 ${OUTLINE_LIMIT} B）`);

const ok = Boolean(css) && cell <= CELL_LIMIT && outline <= OUTLINE_LIMIT;
if (!css) console.log('CSS 是 0 B：樣式沒被算進去');
console.log(
	`${ok ? '✓' : '✗'} 這一格 ${cell} B（上限 ${CELL_LIMIT} B），輪廓 ${outline} B（上限 ${OUTLINE_LIMIT} B）`
);
process.exit(ok ? 0 : 1);
