// Run from the project root, using the existing production build and locked Playwright installation.
// REDACTOR_SYNTHETIC_PYTHON=python3.12 node capture-review.cjs /new/external/directory
// Automated synthetic demonstration only. The fixture discards its new workspace on exit.
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const root = process.cwd();
const { chromium, expect } = require(path.join(root, 'frontend/node_modules/@playwright/test'));
const sha = f => createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const json = f => JSON.parse(fs.readFileSync(f, 'utf8'));
const directory = path.resolve(process.argv[2]);
assert(path.relative(root, fs.realpathSync(path.dirname(directory))).split(path.sep)[0] === '..');
fs.mkdirSync(directory, { mode: 0o700 });
const fixture = spawn(process.env.REDACTOR_SYNTHETIC_PYTHON || 'python3.12',
  ['-B', 'scripts/serve_synthetic_browser_fixture.py', '--output-root', directory],
  { stdio: ['ignore', 'pipe', 'inherit'], env: { ...process.env,
    PYTHONDONTWRITEBYTECODE: '1', PYTHONPATH: [path.join(root, 'src'), root].join(path.delimiter) } });
const stop = () => fixture.kill('SIGTERM');
process.once('exit', stop);

async function capture({ url, caseId, workspacePath }) {
  const project = path.resolve(workspacePath, '../..');
  const demo = json(path.join(project, 'synthetic_demo.json'));
  assert.equal(demo.external_media_used, false);
  assert.equal(demo.model_inference_performed, false);
  assert.equal(sha(path.join(project, demo.source)), demo.source_sha256);
  const browser = await chromium.launch({ channel: 'chrome' });
  try {
    const log = { chrome: browser.version(), source: demo.source_sha256, fps: demo.fps, frameCount: demo.frame_count,
      automatic: sha(path.join(project, demo.automatic)), playback: {}, captures: {} };
    const page = await browser.newPage({ viewport: { width: 1360, height: 1030 } });
    page.setDefaultTimeout(20000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const button = name => page.getByRole('button', { name, exact: true });
    const video = page.locator('video');
    const version = page.locator('.version-selector select');
    async function submit(name, endpoint) {
      const response = page.waitForResponse(r => r.request().method() === 'POST'
        && new URL(r.url()).pathname === '/api/v1/' + endpoint, { timeout: 60000 });
      await button(name).click();
      const result = await response;
      assert(result.ok());
      return result;
    }
    async function playable() {
      await page.waitForFunction(() => {
        const v = document.querySelector('video');
        return v && v.readyState >= 2 && !v.error && !v.seeking &&
          v.videoWidth === 640 && v.videoHeight === 360;
      });
    }
    async function play(role) {
      const preview = role === 'preview';
      await expect(version).toHaveValue(preview ? 'latest_reviewed' : role, { timeout: 60000 });
      const expected = { automatic: 'automatic_preview.mp4', preview: 'corrected_interval.mp4',
        latest_reviewed: 'latest_reviewed.mp4', final_reviewed: 'final_reviewed.mp4' };
      await page.waitForFunction(file => document.querySelector('video')?.currentSrc.endsWith('/' + file), expected[role]);
      await playable();
      const elapsed = await video.evaluate(async (v, seconds) => {
        v.pause(); v.currentTime = 0; v.playbackRate = 1;
        const start = performance.now();
        const done = new Promise((resolve, reject) => {
          const timer = setTimeout(() => reject(Error('Playback stalled')), 20000);
          v.addEventListener('ended', () => { clearTimeout(timer); resolve(); }, { once: true });
        });
        await v.play(); await done;
        if (!v.ended || v.currentTime !== seconds || v.duration !== seconds || v.playbackRate !== 1) throw Error('Unexpected playback');
        return performance.now() - start;
      }, preview ? 2 : 8);
      assert(elapsed >= (preview ? 1800 : 7500));
      log.playback[role] = elapsed;
      console.log('Played', role, elapsed);
    }
    async function shot(index) {
      await playable();
      await video.evaluate((v, time) => { v.pause(); v.currentTime = time; }, index === 2 ? 0.01 : 6.01);
      await expect(page.locator('.frame-hud')).toContainText('Source frame 120 ·');
      await playable();
      await page.mouse.click(5, 10);
      const png = 'review-0' + index + '.png';
      const file = path.join(directory, png);
      // Native panel crop below the private session bar. No DOM or pixel edits.
      const panel = page.locator('.case-panel.active');
      assert(!(await panel.innerText()).includes(session.session_id));
      await panel.scrollIntoViewIfNeeded();
      const box = await panel.boundingBox();
      const links = await page.locator('.download-secondary-row').boundingBox();
      const y = Math.floor(box.y) - 6;
      const clip = { x: 10, y, width: 1340, height: Math.floor(links.y) - y };
      assert(y > 0 && y + clip.height <= page.viewportSize().height);
      await page.screenshot({ path: file, clip });
      log.captures[png] = sha(file);
      console.log('Captured', png);
    }
    await page.goto(url + '/app/' + caseId);
    page.once('dialog', dialog => dialog.accept());
    const session = (await (await submit('New review session', 'sessions')).json()).session;
    async function status() {
      const res = await page.request.get(url + '/api/v1/finalization-status',
        { params: { case_id: caseId, session_id: session.session_id } });
      return (await res.json()).result;
    }
    const name = 'Automated synthetic demonstration';
    await button('Attribution').click();
    await page.getByLabel('Reviewer name', { exact: true }).fill(name);
    await button('Save attribution').click();
    await expect(page.locator('#sessionBanner')).toContainText(name);
    const initial = await status();
    assert(!initial.finalized && !initial.ready);
    await play('automatic');
    await video.evaluate(v => { v.pause(); v.currentTime = 6.01; });
    await expect(page.locator('.frame-hud')).toContainText('Source frame 120 ·');

    // Pointer coordinates include native letterboxing. Check the exact submitted source box.
    await button('Manual redaction').click();
    await page.getByLabel('Category').selectOption('other_sensitive');
    await button('Fixed box across interval').click();
    await page.getByLabel('Start source frame', { exact: true }).fill('120');
    await page.getByLabel('End source frame', { exact: true }).fill('159');
    await expect(page.getByTestId('correction-video-overlay')).toBeVisible();
    await video.scrollIntoViewIfNeeded();
    const rect = await video.boundingBox();
    const scale = Math.min(rect.width / 640, rect.height / 360);
    assert(scale >= 1);
    const point = (x, y) => [Math.round(rect.x + rect.width / 2 + (x - 320) * scale),
      Math.round(rect.y + rect.height / 2 + (y - 180) * scale)];
    await page.mouse.move(...point(526, 110));
    await page.mouse.down();
    await page.mouse.move(...point(582, 166), { steps: 6 });
    await page.mouse.up();
    await expect(button('Save correction')).toBeDisabled();
    await expect(version).toHaveValue('automatic');
    await shot(1);
    const preview = (await (await submit('Preview correction', 'corrections/preview')).json()).preview;
    assert(preview.diagnostic_preview && !preview.latest_reviewed && preview.rendered_frames === 40);
    log.preview = sha(path.join(workspacePath, preview.corrected_preview));
    assert.equal(log.preview, preview.preview_sha256);
    await expect(button('Save correction')).toBeEnabled({ timeout: 60000 });
    await expect(page.locator('.case-subtitle')).toContainText('Previewing unsaved correction');
    await play('preview');
    await shot(2);
    const saved = (await submit('Save correction', 'corrections')).request().postDataJSON().correction;
    assert.deepEqual(saved.keyframe_boxes, [{ bbox_xyxy: [526, 110, 582, 166], source_frame: 120 }]);
    assert.deepEqual([saved.source_frame_start, saved.source_frame_end], [120, 159]);
    await expect(page.locator('.case-subtitle')).toContainText(/Correction saved|Published/);
    await button('Review').click();
    const acknowledge = 'Approve full-video review';
    await expect(button(acknowledge)).toBeDisabled();
    await button('Build reviewed video').click();
    await expect(version).toHaveValue('latest_reviewed', { timeout: 60000 });
    await expect(button('Build reviewed video')).toBeDisabled({ timeout: 60000 });
    const unapproved = await status();
    assert(!unapproved.ready && unapproved.finalization_request === null);
    await play('latest_reviewed');
    await expect(button(acknowledge)).toBeEnabled();
    const approval = await (await submit(acknowledge, 'events/sweep')).json();
    assert.equal(approval.event.actor.display_name, name);
    await expect(page.locator('.next-step-panel')).toContainText('Full-video review approved');
    const ready = await status();
    assert(ready.ready && !ready.finalized && ready.finalization_request);
    await shot(3);

    await button('Final Results').click();
    const panel = page.locator('.final-status');
    await expect(panel).toContainText('Ready to create Final');
    await button('Create Final').click();
    await expect(panel).toContainText(ready.finalization_request.latest_reviewed_revision_id);
    const result = await (await submit('Create Final', 'finalize')).json();
    assert(result.ok && result.result.finalized && result.result.byte_equal_to_latest_reviewed);
    await expect(panel).toContainText('Final current');
    await version.selectOption('final_reviewed');
    await play('final_reviewed');
    await page.setViewportSize({ width: 1360, height: 970 });
    await shot(4);
    const current = role => json(path.join(workspacePath, role, 'current.json')).cases[caseId];
    const latest = current('latest_reviewed'), final = current('final');
    assert.equal(latest.revision_id, ready.finalization_request.latest_reviewed_revision_id);
    assert.equal(latest.revision_id, final.approved_latest_reviewed_revision_id);
    log.latest = sha(path.join(workspacePath, latest.latest_reviewed.path));
    log.final = sha(path.join(workspacePath, final.final_video));
    assert.equal(log.latest, log.final);
    assert.equal(log.final, final.final_video_sha256);
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(directory, 'checks.json'), JSON.stringify(log, null, 2));
  } finally { await browser.close(); }
}

async function run() {
  const prefix = 'SYNTHETIC_FIXTURE_READY ';
  for await (const line of require('node:readline').createInterface({ input: fixture.stdout })) {
    if (line.startsWith(prefix)) return capture(JSON.parse(line.slice(prefix.length)));
  }
  throw Error('Synthetic fixture did not start');
}
run().finally(stop).catch(error => { console.error(error); process.exitCode = 1; });

