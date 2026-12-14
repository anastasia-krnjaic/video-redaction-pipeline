import { mkdtempSync, mkdirSync, realpathSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { defineConfig, devices } from '@playwright/test';

// Keep generated media, reports and traces out of the source checkout. The
// per-test Python fixture owns (and removes) only its fresh temporary workspace.
const repository = realpathSync(path.resolve(import.meta.dirname, '..'));
let outputRoot = path.resolve(process.env.REDACTOR_SYNTHETIC_OUTPUT_ROOT || os.tmpdir());
function requireExternalOutput(directory: string) {
  const relative = path.relative(repository, directory);
  if (!relative || (!relative.startsWith(`..${path.sep}`) && relative !== '..' && !path.isAbsolute(relative))) {
    throw new Error('REDACTOR_SYNTHETIC_OUTPUT_ROOT must be outside the repository');
  }
}
requireExternalOutput(outputRoot);
mkdirSync(outputRoot, { recursive: true, mode: 0o700 });
outputRoot = realpathSync(outputRoot);
requireExternalOutput(outputRoot);
const runRoot = mkdtempSync(path.join(outputRoot, 'playwright-synthetic-'));

export default defineConfig({
  testDir: './tests/synthetic',
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 10_000 },
  outputDir: path.join(runRoot, 'results'),
  reporter: [['list'], ['json', { outputFile: path.join(runRoot, 'results.json') }]],
  use: {
    viewport: { width: 1440, height: 1050 },
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'firefox', use: { ...devices['Desktop Firefox'] } },
    // Installed Chrome supplies H.264 support absent from some cached Chromium
    // builds. This does not install a browser or change the locked driver.
    { name: 'chrome', use: { ...devices['Desktop Chrome'], channel: 'chrome' } },
  ],
});
