export const DEV_VERSION = 'dev';

export function resolveBuildVersion(options: {
	command: 'build' | 'serve';
	ci: boolean;
	readHead: () => string;
}): string {
	if (options.command !== 'build') return DEV_VERSION;
	const shortHash = readShortHash(options.readHead);
	if (shortHash) return shortHash;
	if (options.ci) throw new Error('建置時取不到目前 commit 的短碼，正式站不能顯示 dev');
	return DEV_VERSION;
}

function readShortHash(readHead: () => string): string | undefined {
	try {
		const head = readHead().trim();
		return /^[0-9a-f]{40,}$/.test(head) ? head.slice(0, 7) : undefined;
	} catch {
		return undefined;
	}
}
