// 這三份用 ?raw 讀，不讓 TypeScript 推斷型別（原因見 data.test.ts）；內容已由 scripts/gen-data.mjs 對 schema 驗過。
import boxScoresRaw from '#lib/data/box_scores.json?raw';
import playerAdvancedRaw from '#lib/data/player_advanced.json?raw';
import playerOpponentsRaw from '#lib/data/player_opponents.json?raw';
import type { BoxScoresData, PlayerAdvancedData, PlayerOpponentsData } from '#lib/data/types.js';

export const boxScores: BoxScoresData = JSON.parse(boxScoresRaw);
export const playerAdvanced: PlayerAdvancedData = JSON.parse(playerAdvancedRaw);
export const playerOpponentSplits: PlayerOpponentsData = JSON.parse(playerOpponentsRaw);
