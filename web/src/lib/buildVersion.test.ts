import { fileURLToPath } from 'node:url';
import { loadConfigFromFile } from 'vite';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { resolveBuildVersion } from './buildVersion.js';

const HEAD = 'b4fddac0123456789abcdef0123456789abcdef0';

describe('resolveBuildVersion', () => {
	it('建置時回目前 commit 的前 7 碼', () => {
		expect(resolveBuildVersion({ command: 'build', ci: true, readHead: () => `${HEAD}\n` })).toBe(
			'b4fddac'
		);
	});

	it('本機建置拿不到 commit 時回 dev', () => {
		const noGit = () => {
			throw new Error('git: command not found');
		};
		expect(resolveBuildVersion({ command: 'build', ci: false, readHead: noGit })).toBe('dev');
		expect(
			resolveBuildVersion({ command: 'build', ci: false, readHead: () => 'fatal: not a git repo' })
		).toBe('dev');
	});

	it('CI 上建置拿不到 commit 就丟錯，不悄悄顯示 dev', () => {
		const noGit = () => {
			throw new Error('git: command not found');
		};
		expect(() => resolveBuildVersion({ command: 'build', ci: true, readHead: noGit })).toThrow(
			/commit/
		);
		expect(() =>
			resolveBuildVersion({ command: 'build', ci: true, readHead: () => '' })
		).toThrow(/commit/);
	});

	it('dev 伺服器一律回 dev，不去問 git', () => {
		const readHead = () => {
			throw new Error('不該被呼叫');
		};
		expect(resolveBuildVersion({ command: 'serve', ci: true, readHead })).toBe('dev');
		expect(resolveBuildVersion({ command: 'serve', ci: false, readHead: () => HEAD })).toBe('dev');
	});
});

describe('vite.config.ts 注入的 __BUILD_VERSION__', () => {
	const configFile = fileURLToPath(new URL('../../vite.config.ts', import.meta.url));
	const loadBuildConfig = () =>
		loadConfigFromFile({ command: 'build', mode: 'production' }, configFile);

	afterEach(() => {
		vi.unstubAllEnvs();
	});

	it('CI 上 git 失敗時，載入建置設定就丟錯', async () => {
		vi.stubEnv('CI', 'true');
		vi.stubEnv('GIT_DIR', '/nonexistent');
		await expect(loadBuildConfig()).rejects.toThrow(/commit/);
	});

	it('本機 git 失敗時注入 dev，建置照常', async () => {
		vi.stubEnv('CI', '');
		vi.stubEnv('GIT_DIR', '/nonexistent');
		expect((await loadBuildConfig())?.config.define?.__BUILD_VERSION__).toBe('"dev"');
	});
});
