const taipeiParts = new Intl.DateTimeFormat('en-US', {
	timeZone: 'Asia/Taipei',
	year: 'numeric',
	month: '2-digit',
	day: '2-digit',
	hour: '2-digit',
	minute: '2-digit',
	hourCycle: 'h23'
});

function taipeiPartsOf(value: string | Date): Record<string, string> {
	const date = value instanceof Date ? value : new Date(value);
	return Object.fromEntries(taipeiParts.formatToParts(date).map((p) => [p.type, p.value]));
}

export function formatTaipeiMonthDay(iso: string): string {
	const parts = taipeiPartsOf(iso);
	return `${Number(parts.month)}/${Number(parts.day)}`;
}

export function formatTaipeiDate(value: string | Date): string {
	const parts = taipeiPartsOf(value);
	return `${parts.year}-${parts.month}-${parts.day}`;
}

export function formatTaipeiHourMinute(value: string | Date): string {
	const parts = taipeiPartsOf(value);
	return `${parts.hour}:${parts.minute}`;
}

export function formatTaipeiMinute(iso: string): string {
	const parts = taipeiPartsOf(iso);
	return `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}`;
}

export function taipeiYear(value: string | Date): number {
	const parts = taipeiPartsOf(value);
	return Number(parts.year);
}
