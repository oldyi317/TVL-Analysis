// 拋棄式原型第二輪：Codex（D–F）與 agy（G–I）各做三版
import type { Component } from 'svelte';
import type { VenueModel } from './model.svelte.js';

// top：標題下面、「最新比分」上面，整頁寬
// standings：跟 A 同一格（手機在「最新比分」與「戰績」之間，桌機在右欄「戰績」下面）
// next：「下一場賽事」那一格的卡片下面（這一組沒有下一場時改放頁面最下面）
// bottom：頁面最下面，整頁寬
export type ProtoSlot = 'top' | 'standings' | 'next' | 'bottom';
export type ProtoEntry = {
	label: string;
	slot: ProtoSlot;
	component: Component<{ model: VenueModel; season: string }>;
};
