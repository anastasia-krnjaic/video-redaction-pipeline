import type { Page } from '@playwright/test';
import { test, expect } from './fixture';

async function startReview(page: Page, url: string, caseId: string) {
  await page.goto(`${url}/app/${caseId}`);
  await expect(page.getByRole('heading', { name: 'Final Review Workspace' })).toBeVisible();
  await page.getByRole('button', { name: 'New review session', exact: true }).click();
  await expect(page.locator('#sessionBanner')).toContainText('Review session active');
}

async function playable(page: Page) {
  await expect.poll(() => page.locator('video').evaluate((video: HTMLVideoElement) => ({
    ready: video.readyState >= 2,
    width: video.videoWidth,
    height: video.videoHeight,
    error: video.error?.message || null,
  }))).toEqual({ ready: true, width: 640, height: 360, error: null });
}

async function expectNeverFinalized(page: Page) {
  const response = page.waitForResponse((item) => new URL(item.url()).pathname === '/api/v1/finalization-status');
  await page.getByRole('button', { name: 'Final Results', exact: true }).click();
  const { result } = await (await response).json();
  expect(result.finalized).toBe(false);
  expect(result.ready).toBe(false);
  expect(result.final_video).toBeNull();
  expect(result.finalization_id).toBeNull();
  expect(result.historical_final).toEqual({});
  expect(result.blockers.length).toBeGreaterThan(0);
  const panel = page.locator('.final-status');
  await expect(panel.getByText('Final media unavailable', { exact: true })).toBeVisible();
  await expect(panel).toContainText('Full-video review required');
  await expect(panel).not.toContainText('Final historical');
  await expect(panel).not.toContainText('Historical Final');
  for (const blocker of result.blockers as string[]) {
    await expect(panel.getByText(blocker, { exact: true })).toBeVisible();
  }
  await expect(page.getByRole('button', { name: 'Create Final', exact: true })).toHaveCount(0);
}

test('fresh synthetic case displays authoritative blockers without inventing a historical Final', async ({ page, syntheticWorkspace }, testInfo) => {
  await startReview(page, syntheticWorkspace.url, syntheticWorkspace.caseId);
  await expectNeverFinalized(page);
  await playable(page);
  await page.screenshot({ path: testInfo.outputPath('never-finalized.png'), fullPage: true });
});

test('synthetic media, correction and reviewed state survive navigation and reload without approval', async ({ page, syntheticWorkspace }, testInfo) => {
  const errors: string[] = [];
  const approvalRequests: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('request', (request) => {
    if (request.method() === 'POST' && ['/api/v1/events/sweep', '/api/v1/finalize'].includes(new URL(request.url()).pathname)) {
      approvalRequests.push(request.url());
    }
  });
  await startReview(page, syntheticWorkspace.url, syntheticWorkspace.caseId);
  await page.locator('.version-selector select').selectOption('original');
  await playable(page);
  const video = page.locator('video');
  await video.evaluate((element: HTMLVideoElement) => element.play());
  await expect.poll(() => video.evaluate((element: HTMLVideoElement) => element.currentTime)).toBeGreaterThan(0.2);
  await video.evaluate((element: HTMLVideoElement) => { element.pause(); element.currentTime = 0; });
  await expect(page.locator('.frame-hud')).toContainText('Source frame 0 ·');
  await page.locator('body').click({ position: { x: 4, y: 4 } });
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('.frame-hud')).toContainText('Source frame 1 ·');
  await page.keyboard.press('Shift+ArrowRight');
  await expect(page.locator('.frame-hud')).toContainText('Source frame 11 ·');
  await page.keyboard.press('ArrowLeft');
  await expect(page.locator('.frame-hud')).toContainText('Source frame 10 ·');
  await page.locator('.version-selector select').selectOption('automatic');
  await playable(page);
  await page.locator('body').click({ position: { x: 4, y: 4 } });
  for (let step = 0; step < 11; step++) await page.keyboard.press('Shift+ArrowRight');
  await expect(page.locator('.frame-hud')).toContainText('Source frame 120 ·');
  await page.getByRole('button', { name: 'Manual redaction', exact: true }).click();
  await page.getByLabel('Category').selectOption('other_sensitive');
  await page.getByRole('button', { name: 'Fixed box across interval', exact: true }).click();
  await page.getByLabel('Start source frame', { exact: true }).fill('120');
  await page.getByLabel('End source frame', { exact: true }).fill('159');
  const box = await page.getByTestId('correction-video-overlay').boundingBox();
  if (!box) throw new Error('Synthetic correction overlay is unavailable');
  await page.mouse.move(box.x + box.width * 526 / 640, box.y + box.height * 110 / 360);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 582 / 640, box.y + box.height * 166 / 360, { steps: 5 });
  await page.mouse.up();
  await expect(page.getByRole('button', { name: 'Save correction', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Preview correction', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Save correction', exact: true })).toBeEnabled({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Save correction', exact: true }).click();
  await expect(page.locator('.case-subtitle')).toContainText(/Correction saved|Published/);
  await page.getByRole('button', { name: 'Review', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Approve full-video review', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Build reviewed video', exact: true }).click();
  await expect(page.locator('.version-selector select')).toHaveValue('latest_reviewed', { timeout: 60_000 });
  await expect(page.getByRole('button', { name: 'Build reviewed video', exact: true })).toBeDisabled();
  await playable(page);
  await page.reload();
  const resume = page.getByRole('button', { name: 'Resume review', exact: true });
  if (await resume.count()) await resume.click();
  await expect(page.locator('#sessionBanner')).toContainText(/Review session active|Resumed review session/);
  await expect(page.locator('.version-selector select')).toHaveValue('latest_reviewed');
  await playable(page);
  await page.getByRole('button', { name: 'History', exact: true }).click();
  await expect(page.locator('body')).toContainText('Manual Other sensitive region correction saved');
  await expectNeverFinalized(page);
  expect(approvalRequests).toEqual([]);
  expect(errors).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('reviewed-but-unapproved.png'), fullPage: true });
});
