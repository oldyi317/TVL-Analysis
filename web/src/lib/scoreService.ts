// 比分服務的網址是 build 時的設定；預設是正式環境，預覽站 build 時用 VITE_SCORE_URL 換掉
export const SCORE_URL: string = import.meta.env.VITE_SCORE_URL || 'https://score.vstat.tw';
