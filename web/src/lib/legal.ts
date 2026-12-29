import { taipeiYear } from './datetime.js';

export const ABOUT_TITLE = '關於本站';
export const GITHUB_URL = 'https://github.com/oldyi317/TVL-Analysis';
export const ISSUES_URL = 'https://github.com/oldyi317/TVL-Analysis/issues';
export const CONTACT_EMAIL = 'contact@vstat.tw';
export const TRADEMARK_NOTICE =
	'隊徽與球隊名稱之商標屬中華民國排球協會、企業排球聯賽及各球團所有，本站僅作賽事資訊識別之用。';
export const ANALYTICS_NOTICE =
	'本站用 Cloudflare Web Analytics 統計造訪次數、看了哪些頁、從哪個網站連進來與裝置種類。它不使用 cookie，不在你的裝置上存任何東西，也不做裝置識別。';
export const COPYRIGHT_START_YEAR = 2026;

/** 依台北時間年份產生版權聲明；起始年當年顯示單一年份，隔年起顯示區間。 */
export function copyrightNotice(value: string | Date): string {
	const year = taipeiYear(value);
	if (year <= COPYRIGHT_START_YEAR) {
		return `© ${COPYRIGHT_START_YEAR} VStat 企排`;
	}
	return `© ${COPYRIGHT_START_YEAR}–${year} VStat 企排`;
}

export const COPYRIGHT_NOTICE = copyrightNotice(__BUILD_TIME__);
