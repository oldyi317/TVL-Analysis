// 在瀏覽器裡現壓一次，顯示目前這份輪廓的 gzip 位元組數（iOS 16.4 起支援 CompressionStream）
import type { Outline } from './model.svelte.js';

export function gzipSizes(outline: () => Outline) {
	let value = $state<number | string>('…');
	$effect(() => {
		const stream = new Blob([JSON.stringify(outline())])
			.stream()
			.pipeThrough(new CompressionStream('gzip'));
		new Response(stream).arrayBuffer().then((buffer) => (value = buffer.byteLength));
	});
	return {
		get value() {
			return value;
		}
	};
}
