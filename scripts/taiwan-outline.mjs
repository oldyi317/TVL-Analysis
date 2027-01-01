// 產出首頁小地圖的底圖 web/src/lib/taiwanOutline.json：台灣本島的外輪廓、縣市界線與投影參數。
// 用法：node scripts/taiwan-outline.mjs
// 需要網路與 npx；下載檔與中間檔放在新開的暫存目錄，跑完刪掉。簡化工具 mapshaper 由 npx 臨時安裝，不進專案依賴。
// 換資料版本：改下面 DATA_ 開頭的四個常數後重跑，看印出的檢查與成品的 git diff。
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';

// 圖資：內政部國土測繪中心「直轄市、縣市界線(TWD97經緯度)」，政府資料開放授權條款第 1 版。
// 資料集頁 https://data.gov.tw/dataset/7442
const DATA_URL =
	'https://www.tgos.tw/tgos/VirtualDir/Product/1cd4f4c9-6b01-4cf9-bf6c-23a73aa17d24/直轄市、縣(市)界線1140318.zip';
// 版本號取自下載檔裡的檔名 COUNTY_MOI_1140318（民國 114 年 3 月 18 日）；顯名聲明要用年份與版本號。
const DATA_VERSION = '1140318';
const DATA_YEAR = 2025;
const DATA_SHA256 = '9ff4d337e03a711d7e17caaf4d0c46a0fe2c6bd3660b321a2e35123030d8491c';

const MAPSHAPER = 'mapshaper@0.6.121';
const INTERVAL_M = 600; // 簡化間隔（公尺），演算法用 mapshaper 的預設值
const LAT0 = 23.6; // 等距圓柱投影：經度乘 cos(LAT0)
const WIDTH = 350; // 本島東西向畫成幾個單位寬
const PAD = 6; // 四邊留白
const COUNTIES = 19;

// 只留本島。整個多邊形的重心在範圍外的是澎湖、金門、馬祖、東沙、南沙；
// 範圍內再扣掉綠島與蘭嶼、小琉球、龜山島、外傘頂洲，面積 5 平方公里以下的小島也不留。
const MAINLAND = [
	'this.area > 5e6',
	'this.centroidX > 119.95 && this.centroidX < 122.1',
	'this.centroidY > 21.85 && this.centroidY < 25.4',
	'!(this.centroidX > 121.4 && this.centroidY < 22.75)',
	'!(this.centroidX < 120.45 && this.centroidY < 22.4)',
	'!(this.centroidX > 121.9 && this.centroidY > 24.8 && this.centroidY < 24.9)',
	'!(this.centroidX < 120.12 && this.centroidY > 23.4 && this.centroidY < 23.6)'
].join(' && ');

const root = join(import.meta.dirname, '..');
const outFile = join(root, 'web/src/lib/taiwanOutline.json');
const venuesFile = join(root, 'src/export/venues.json');
const work = mkdtempSync(join(tmpdir(), 'taiwan-outline-'));

function fail(message) {
	throw new Error(message);
}

try {
	const response = await fetch(encodeURI(DATA_URL));
	if (!response.ok) fail(`下載失敗：HTTP ${response.status} ${DATA_URL}`);
	const archive = Buffer.from(await response.arrayBuffer());
	const sha256 = createHash('sha256').update(archive).digest('hex');
	if (sha256 !== DATA_SHA256)
		fail(`下載檔的 SHA-256 是 ${sha256}，跟腳本記的 ${DATA_SHA256} 不同；官網換了檔就照檔頭說明換資料版本`);
	console.log(`圖資 ${DATA_YEAR} 版本 ${DATA_VERSION} sha256=${sha256}`);
	const zip = join(work, `county-${DATA_VERSION}.zip`);
	writeFileSync(zip, archive);

	// 先照縣市合併再簡化，相鄰縣市共用的邊才會簡化成同一條；界線取縣市之間的內部邊，每條只出現一次。
	const layer = (name) => join(work, `${name}.json`);
	execFileSync(
		'npx',
		[
			'-y', MAPSHAPER, '-i', zip,
			'-explode', '-filter', MAINLAND,
			'-dissolve', 'COUNTYNAME',
			'-simplify', `interval=${INTERVAL_M}`, 'keep-shapes',
			'-dissolve2', '+', 'name=land', 'target=*',
			'-innerlines', '+', 'name=borders', 'target=1',
			'-o', layer('counties'), 'target=1', 'format=geojson',
			'-o', layer('land'), 'target=land', 'format=geojson',
			'-o', layer('borders'), 'target=borders', 'format=geojson'
		],
		{ cwd: work, stdio: ['ignore', 'inherit', 'inherit'] }
	);
	const geometries = (name) => {
		const json = JSON.parse(readFileSync(layer(name), 'utf8'));
		return json.geometries ?? json.features.map((f) => f.geometry);
	};
	const counties = geometries('counties').length;
	if (counties !== COUNTIES) fail(`篩完剩 ${counties} 個縣市，應該是 ${COUNTIES} 個`);
	const rings = geometries('land').flatMap((g) =>
		g.type === 'Polygon' ? g.coordinates : g.coordinates.flat()
	);
	if (rings.length !== 1) fail(`外輪廓有 ${rings.length} 個環，應該只有本島 1 個`);
	const lines = geometries('borders').flatMap((g) =>
		g.type === 'LineString' ? [g.coordinates] : g.coordinates
	);

	// 場館圓點用同一組參數算位置：x = (經度 * k - x0) * scale，y = (y0 - 緯度) * scale
	const k = Math.cos((LAT0 * Math.PI) / 180);
	const xs = rings[0].map((p) => p[0] * k);
	const ys = rings[0].map((p) => p[1]);
	const scale = WIDTH / (Math.max(...xs) - Math.min(...xs));
	const projection = { k, x0: Math.min(...xs) - PAD / scale, y0: Math.max(...ys) + PAD / scale, scale };
	const width = WIDTH + PAD * 2;
	const height = Math.ceil((Math.max(...ys) - Math.min(...ys)) * scale) + PAD * 2;

	// 座標取到 0.1，以整數（十分之一單位）運算，相對指令才不會累積誤差
	const tenths = ([lon, lat]) => [
		Math.round((lon * k - projection.x0) * scale * 10),
		Math.round((projection.y0 - lat) * scale * 10)
	];
	const path = (points, closed) => {
		let [px, py] = points[0];
		let d = `M${px / 10} ${py / 10}l`;
		for (const [x, y] of closed ? points.slice(1, -1) : points.slice(1)) {
			if (x === px && y === py) continue;
			d += `${(x - px) / 10} ${(y - py) / 10} `;
			[px, py] = [x, y];
		}
		return d.trimEnd() + (closed ? 'z' : '');
	};
	const land = rings[0].map(tenths);

	// 場館表的座標照投影參數算位置，要全部落在畫出來的外輪廓裡（射線法）
	const inside = ([x, y]) => {
		let hit = false;
		for (let i = 0, j = land.length - 1; i < land.length; j = i++) {
			const [xi, yi] = land[i];
			const [xj, yj] = land[j];
			if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
		}
		return hit;
	};
	const { venues } = JSON.parse(readFileSync(venuesFile, 'utf8'));
	const outside = venues.filter((v) => !inside(tenths([v.lon, v.lat]))).map((v) => v.name);
	if (outside.length) fail(`場館落在外輪廓以外：${outside.join('、')}`);
	console.log(`✓ 場館表 ${venues.length} 個場館都落在外輪廓以內`);

	const text =
		JSON.stringify({
			width,
			height,
			projection,
			land: path(land, true),
			borders: lines.map((l) => path(l.map(tenths), false)).join('')
		}) + '\n';
	writeFileSync(outFile, text);
	console.log(
		`✓ ${outFile}：${Buffer.byteLength(text)} B，gzip ${gzipSync(text, { level: 9 }).length} B；` +
			`${width}×${height}，外輪廓 ${land.length - 1} 點，界線 ${lines.length} 段`
	);
} finally {
	rmSync(work, { recursive: true, force: true });
}
