import { spawn } from 'node:child_process';
import { appendFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { test as base, expect } from '@playwright/test';

interface SyntheticWorkspace {
  url: string;
  caseId: string;
  workspacePath: string;
}

export const test = base.extend<{ syntheticWorkspace: SyntheticWorkspace }>({
  syntheticWorkspace: async ({ browserName }, use, testInfo) => {
    const repository = path.resolve(import.meta.dirname, '../../..');
    const outputRoot = testInfo.outputPath('workspace');
    const log = testInfo.outputPath('fixture-server.log');
    mkdirSync(outputRoot, { recursive: true });
    appendFileSync(log, `Browser engine: ${browserName}\n`);
    const child = spawn(
      process.env.REDACTOR_SYNTHETIC_PYTHON || 'python3.12',
      ['-B', path.join(repository, 'scripts/serve_synthetic_browser_fixture.py'), '--output-root', outputRoot],
      {
        cwd: repository,
        env: {
          ...process.env,
          PYTHONDONTWRITEBYTECODE: '1',
          PYTHONPATH: [path.join(repository, 'src'), repository].join(path.delimiter),
        },
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    );
    const exited = new Promise<void>((resolve) => child.once('exit', () => resolve()));
    child.stderr.on('data', (data: Buffer) => appendFileSync(log, data));
    try {
      const workspace = await new Promise<SyntheticWorkspace>((resolve, reject) => {
        let buffered = '';
        const timeout = setTimeout(() => reject(new Error(`Synthetic fixture startup timed out; see ${log}`)), 60_000);
        child.once('error', (error) => { clearTimeout(timeout); reject(error); });
        child.once('exit', (code, signal) => {
          clearTimeout(timeout);
          reject(new Error(`Synthetic fixture exited (${code ?? signal}); see ${log}`));
        });
        child.stdout.on('data', (data: Buffer) => {
          appendFileSync(log, data);
          buffered += data.toString();
          let newline: number;
          while ((newline = buffered.indexOf('\n')) >= 0) {
            const line = buffered.slice(0, newline);
            buffered = buffered.slice(newline + 1);
            if (line.startsWith('SYNTHETIC_FIXTURE_READY ')) {
              clearTimeout(timeout);
              resolve(JSON.parse(line.slice('SYNTHETIC_FIXTURE_READY '.length)) as SyntheticWorkspace);
            }
          }
        });
      });
      await use(workspace);
    } finally {
      if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
      await Promise.race([
        exited,
        new Promise<void>((resolve) => {
          const timer = setTimeout(() => { child.kill('SIGKILL'); resolve(); }, 10_000);
          exited.then(() => clearTimeout(timer));
        }),
      ]);
    }
  },
});

export { expect };
