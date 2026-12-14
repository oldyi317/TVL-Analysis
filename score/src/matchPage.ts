// 對應 src/etl/match_crawler.py 與 src/utils/match_status.py。
// 兩邊要一起改，共用樣本清單 tests/fixtures/match_page_samples.json 會擋下差異。
function elementStart(html: string, tag: string, className: string): number {
	for (let i = html.indexOf(className); i !== -1; i = html.indexOf(className, i + className.length)) {
		const start = html.lastIndexOf('<', i);
		if (!html.startsWith('<' + tag, start)) continue;
		const end = html.indexOf('>', start);
		if (end < i) continue;
		const classes = /\sclass\s*=\s*(["'])(.*?)\1/i.exec(html.slice(start, end));
		if (classes?.[2].split(/\s+/).includes(className)) return start;
	}
	return -1;
}

function text(html: string): string {
	return html.replace(/<[^>]*>/g, '').replaceAll('&nbsp;', ' ').trim();
}

function goldenHeader(html: string, tableStart: number): boolean {
	const start = elementStart(html, 'div', 'game_header');
	if (start === -1) return false;
	const header = html.slice(start, tableStart > start ? tableStart : undefined);
	const tags = /<\/?div\b[^>]*>/gi;
	let depth = 0;
	for (let tag; (tag = tags.exec(header));) {
		depth += tag[0][1] === '/' ? -1 : 1;
		if (!depth) return text(header.slice(0, tag.index)).includes('黃金決勝局');
	}
	return false;
}

// 官網頁面約 690 KB，區塊標題與比分表都在 64 萬位元組之後（2026-10 到 12 月的七份真實頁面）。
// 免費方案每次只有 10 毫秒的 CPU 時間（#398），所以先只解碼尾段；尾段沒有這兩樣就讀整份，結果不靠這個位置。
const TAIL_START = 600_000;
const decoder = new TextDecoder();

export function matchPageText(bytes: Uint8Array): string {
	const tail = decoder.decode(bytes.subarray(TAIL_START));
	return tail.includes('game_header') && tail.includes('match_table') ? tail : decoder.decode(bytes);
}

export function parseMatchPage(html: string) {
	const start = elementStart(html, 'table', 'match_table');
	if (start === -1) return null;
	const end = html.indexOf('</table>', start);
	if (end === -1) return null;
	const rows = [...html.slice(start, end).matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)];
	if (rows.length < 3) return null;
	const [home, away] = rows.slice(1, 3).map(row =>
		[...row[1].matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/gi)].map(cell => text(cell[1])));
	if (!home[0] || !away[0]) return null;

	const golden_set = goldenHeader(html, start);
	const sets: [number, number][] = [];
	let home_sets_won = 0;
	let away_sets_won = 0;
	for (let i = 1; i <= 5; i++) {
		if (!/^\d+$/.test(home[i]) || !/^\d+$/.test(away[i])) continue;
		const h = Number(home[i]), a = Number(away[i]);
		sets.push([h, a]);
		const target = golden_set || i === 5 ? 15 : 25;
		if (Math.max(h, a) < target || Math.abs(h - a) < 2) continue;
		if (h > a) home_sets_won++;
		else away_sets_won++;
	}

	const wins = Math.max(home_sets_won, away_sets_won);
	const status = wins >= (golden_set ? 1 : 3) ? 'finished' :
		sets.length ? 'ongoing' : 'unplayed';
	return { sets, home_sets_won, away_sets_won, golden_set, status } as const;
}
