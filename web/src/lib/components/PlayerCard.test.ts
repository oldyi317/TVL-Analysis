import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import { seasons, seasonTeam, teams } from '#lib/site.js';
import PlayerCard from './PlayerCard.svelte';

const team = seasonTeam(
	teams.find((t) => t.group === 'men')!,
	seasons[0].cup_id
);

describe('PlayerCard 背號顯示', () => {
	it('背號為 null 時顯示「—」，姓名照常出現', () => {
		const html = render(PlayerCard, {
			props: { player: { name: '陳補登', number: null, position: null, team } }
		}).body.replace(/<!--[\s\S]*?-->/g, '');

		expect(html).toMatch(/<span class="number[^"]*">—<\/span>/);
		expect(html).toMatch(/<p class="name[^"]*">陳補登<\/p>/);
	});

	it('有背號時顯示背號與姓名，不顯示「—」', () => {
		const html = render(PlayerCard, {
			props: { player: { name: '張主力', number: 7, position: 'OH', team } }
		}).body.replace(/<!--[\s\S]*?-->/g, '');

		expect(html).toMatch(/<span class="number[^"]*">7<\/span>/);
		expect(html).toMatch(/<p class="name[^"]*">張主力<\/p>/);
		expect(html).not.toContain('>—<');
	});
});
