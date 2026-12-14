import { handleRead } from './scores.ts';
import { runMinute, type Env } from './schedule.ts';

export default {
	scheduled(event, env) {
		return runMinute(new Date(event.scheduledTime), env);
	},
	fetch(request, env, ctx) {
		return handleRead(request, env, {
			now: new Date(), request: (input, init) => fetch(input, init), get cache() { return caches.default; }, log: console.log,
			waitUntil: promise => ctx.waitUntil(promise)
		});
	}
} satisfies ExportedHandler<Env>;
