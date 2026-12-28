import { SITE_URL } from '#lib/site.js';

const BEACON_SRC = 'https://static.cloudflareinsights.com/beacon.min.js';
// Cloudflare Web Analytics 站台 vstat.tw 的 token：會出現在頁面裡，是公開值
const TOKEN = '0f61c0793292414da311bb4aa3bea43e';

// Cloudflare 對站台的 hostname 用後綴比對，*.vstat.tw 送來的都會收：預覽站、本機與子網域要自己擋
export function shouldLoadAnalytics(hostname: string): boolean {
	return hostname === new URL(SITE_URL).hostname;
}

let started = false;

// 每次換頁都可以呼叫，只有第一次會把統計 script 加進頁面；之後的站內換頁由那支 script 自己追蹤
export function startAnalytics(): void {
	if (started || !shouldLoadAnalytics(location.hostname)) return;
	started = true;
	const script = document.createElement('script');
	script.type = 'module';
	script.src = BEACON_SRC;
	script.dataset.cfBeacon = JSON.stringify({ token: TOKEN });
	document.body.append(script);
}
