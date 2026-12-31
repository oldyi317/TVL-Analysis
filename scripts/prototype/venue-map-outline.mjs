// 拋棄式原型（issue #470）：下載縣市界線，產出三種簡化程度的 SVG path。
// 用法：node scripts/prototype/venue-map-outline.mjs <暫存目錄>
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const out = resolve(dirname(fileURLToPath(import.meta.url)), '../../web/src/lib/venue-map-prototype');
const work = resolve(process.argv[2] ?? '/tmp/venue-map-nlsc');
const raw = join(work, 'raw');
const zip = join(work, 'county.zip');
const URL_ZIP =
	'https://www.tgos.tw/tgos/VirtualDir/Product/1cd4f4c9-6b01-4cf9-bf6c-23a73aa17d24/直轄市、縣(市)界線1140318.zip';
const run = (cmd, args) => execFileSync(cmd, args, { cwd: out, stdio: ['ignore', 'inherit', 'inherit'] });

mkdirSync(raw, { recursive: true });
if (!existsSync(zip)) run('curl', ['-fsSL', '-o', zip, encodeURI(URL_ZIP)]);
if (!readdirSync(raw).length)
	run('python3', ['-I', '-c', 'import sys,zipfile,pathlib\nz=zipfile.ZipFile(sys.argv[1])\n[pathlib.Path(sys.argv[2],pathlib.PurePosixPath(n).name).write_bytes(z.read(n)) for n in z.namelist() if not n.endswith("/")]', zip, raw]);
const shp = join(raw, readdirSync(raw).find((f) => /COUNTY.*\.shp$/i.test(f)));

// 只留本島：範圍外是澎湖、金門、馬祖、東沙南沙；範圍內再扣掉綠島、蘭嶼、小琉球、龜山島
const MAINLAND = [
	'this.area > 5e6',
	'this.centroidX > 119.95 && this.centroidX < 122.1',
	'this.centroidY > 21.85 && this.centroidY < 25.4',
	'!(this.centroidX > 121.4 && this.centroidY < 22.75)',
	'!(this.centroidX < 120.45 && this.centroidY < 22.4)',
	'!(this.centroidX > 121.9 && this.centroidY > 24.8 && this.centroidY < 24.9)',
	// 外傘頂洲
	'!(this.centroidX < 120.12 && this.centroidY > 23.4 && this.centroidY < 23.6)'
].join(' && ');

const K = Math.cos((23.6 * Math.PI) / 180);
const WIDTH = 350;
const PAD = 6;
let projection;

for (const interval of [300, 600, 1200]) {
	const landFile = join(work, `land-${interval}.json`);
	const lineFile = join(work, `lines-${interval}.json`);
	run('npx', ['-y', 'mapshaper@0.6', '-i', shp, 'encoding=utf8', '-explode', '-filter', MAINLAND,
		'-dissolve', 'COUNTYNAME', '-simplify', `interval=${interval}`, 'keep-shapes',
		'-dissolve2', '+', 'name=land', 'target=*', '-innerlines', '+', 'name=lines', 'target=1',
		'-o', landFile, 'target=land', 'format=geojson', '-o', lineFile, 'target=lines', 'format=geojson']);

	const geometries = (file) => {
		const json = JSON.parse(readFileSync(file, 'utf8'));
		return json.geometries ?? json.features.map((f) => f.geometry);
	};
	const rings = geometries(landFile).flatMap((g) =>
		g.type === 'Polygon' ? g.coordinates : g.coordinates.flat()
	);
	const lines = geometries(lineFile).flatMap((g) =>
		g.type === 'LineString' ? [g.coordinates] : g.coordinates
	);

	// 投影參數只算一次（用最細的那份），三個檔與圓點共用
	if (!projection) {
		const points = rings.flat();
		const xs = points.map((p) => p[0] * K);
		const ys = points.map((p) => p[1]);
		const xmin = Math.min(...xs);
		const ymax = Math.max(...ys);
		const scale = WIDTH / (Math.max(...xs) - xmin);
		projection = {
			k: K,
			xmin,
			ymax,
			scale,
			pad: PAD,
			width: WIDTH + PAD * 2,
			height: Math.ceil((ymax - Math.min(...ys)) * scale) + PAD * 2
		};
	}
	const { xmin, ymax, scale } = projection;
	const project = ([lon, lat]) => [
		Math.round(((lon * K - xmin) * scale + PAD) * 10),
		Math.round(((ymax - lat) * scale + PAD) * 10)
	];
	const path = (coords, closed) => {
		let [px, py] = project(coords[0]);
		let d = `M${px / 10} ${py / 10}l`;
		for (const c of closed ? coords.slice(1, -1) : coords.slice(1)) {
			const [x, y] = project(c);
			if (x === px && y === py) continue;
			d += `${(x - px) / 10} ${(y - py) / 10} `;
			[px, py] = [x, y];
		}
		return d.trimEnd() + (closed ? 'z' : '');
	};
	const data = {
		interval,
		projection,
		land: rings.map((r) => path(r, true)).join(''),
		borders: lines.map((l) => path(l, false)).join('')
	};
	const text = JSON.stringify(data);
	writeFileSync(join(out, `outline-${interval}.json`), text);
	console.log(`outline-${interval}.json raw=${Buffer.byteLength(text)} gzip=${gzipSync(text, { level: 9 }).length} rings=${rings.length} lines=${lines.length}`);
}
