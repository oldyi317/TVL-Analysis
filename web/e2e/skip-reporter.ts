import type { Reporter, TestCase, TestResult } from '@playwright/test/reporter';

export default class SkipReasonReporter implements Reporter {
	private seen = new Set<string>();
	private counts = { 季節: 0, 稀有樣本: 0, 未分類: 0 };

	onTestEnd(test: TestCase, result: TestResult) {
		if (result.status !== 'skipped' || this.seen.has(test.id)) return;
		this.seen.add(test.id);
		const reason = result.annotations.find((a) => a.type === 'skip')?.description ?? '（未寫原因）';
		const label = result.annotations.find((a) => a.type === 'skip-category')?.description;
		const category = label === '季節' || label === '稀有樣本' ? label : '未分類';
		this.counts[category]++;
		console.log(`  跳過：[${category}] ${test.title} -- ${reason}`);
	}

	onEnd() {
		const { 季節, 稀有樣本, 未分類 } = this.counts;
		const extra = 未分類 ? `、未分類 ${未分類}` : '';
		console.log(`跳過 ${this.seen.size} 條：季節 ${季節}、稀有樣本 ${稀有樣本}${extra}`);
	}
}
