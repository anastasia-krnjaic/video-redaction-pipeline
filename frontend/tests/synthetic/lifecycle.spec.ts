import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import type { Page } from '@playwright/test';
import { displayPointToSourcePoint } from '../../src/state/manualGeometry';
import { test, expect } from './fixture';

const actor = { display_name: 'Automated synthetic lifecycle test — not a human privacy audit' };
// Render source pixels at >= 1 CSS pixel so integer browser pointer coordinates
// can select the exact invented source bounds on both engines.
test.use({ viewport: { width: 1600, height: 1100 } });
const jsonFile = (filename: string) => JSON.parse(readFileSync(filename, 'utf8'));
const sha256 = (filename: string) => createHash('sha256').update(readFileSync(filename)).digest('hex');

async function playable(page: Page) {
  await expect.poll(() => page.locator('video').evaluate((video: HTMLVideoElement) => ({
    ready: video.readyState >= 2, width: video.videoWidth, height: video.videoHeight,
    error: video.error?.message || null,
  }))).toEqual({ ready: true, width: 640, height: 360, error: null });
}

async function playFullInterval(page: Page) {
  await playable(page);
  const started = Date.now();
  const playback = await page.locator('video').evaluate(async (video: HTMLVideoElement) => {
    video.pause();
    video.currentTime = 0;
    video.playbackRate = 1;
    const ended = new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => reject(new Error(JSON.stringify({
        message: 'Full-interval playback did not end', currentTime: video.currentTime,
        duration: video.duration, paused: video.paused, connected: video.isConnected,
        readyState: video.readyState, error: video.error?.message,
      }))), 15_000);
      video.addEventListener('ended', () => { window.clearTimeout(timer); resolve(); }, { once: true });
      video.addEventListener('error', () => { window.clearTimeout(timer); reject(new Error(video.error?.message || 'Playback error')); }, { once: true });
    });
    await Promise.all([video.play(), ended]);
    return { ended: video.ended, currentTime: video.currentTime, duration: video.duration, rate: video.playbackRate };
  });
  expect(playback).toEqual({ ended: true, currentTime: 8, duration: 8, rate: 1 });
  expect(Date.now() - started).toBeGreaterThanOrEqual(7_500);
  return { ...playback, elapsed_ms: Date.now() - started, review_kind: actor.display_name };
}

async function saveCorrection(page: Page, interval: [number, number], bounds: [number, number, number, number]) {
  await page.getByRole('button', { name: 'Review', exact: true }).click();
  await page.locator('.version-selector select').selectOption('original');
  await playable(page);
  await page.locator('video').evaluate((video: HTMLVideoElement, frame: number) => {
    video.pause(); video.currentTime = frame / 20;
  }, interval[0]);
  await expect(page.locator('.frame-hud')).toContainText(`Source frame ${interval[0]} ·`);
  await page.getByRole('button', { name: 'Manual redaction', exact: true }).click();
  await page.getByLabel('Category').selectOption('other_sensitive');
  await page.getByRole('button', { name: 'Fixed box across interval', exact: true }).click();
  await page.getByLabel('Start source frame', { exact: true }).fill(String(interval[0]));
  await page.getByLabel('End source frame', { exact: true }).fill(String(interval[1]));
  await expect(page.getByTestId('correction-video-overlay')).toBeVisible();
  const box = await page.locator('video').boundingBox();
  if (!box) throw new Error('Synthetic video display box is unavailable');
  // The real video is letterboxed: use the production transform's scale and
  // offsets rather than treating its full element box as decoded image pixels.
  const { scale, offsetX, offsetY } = displayPointToSourcePoint(
    { clientX: box.x, clientY: box.y },
    { left: box.x, top: box.y, width: box.width, height: box.height },
    { width: 640, height: 360 },
  );
  expect(scale).toBeGreaterThanOrEqual(1);
  await page.mouse.move(Math.round(box.x + offsetX + scale * bounds[0]), Math.round(box.y + offsetY + scale * bounds[1]));
  await page.mouse.down();
  await page.mouse.move(Math.round(box.x + offsetX + scale * bounds[2]), Math.round(box.y + offsetY + scale * bounds[3]), { steps: 5 });
  await page.mouse.up();
  await expect(page.getByRole('button', { name: 'Save correction', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Preview correction', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Save correction', exact: true })).toBeEnabled({ timeout: 60_000 });
  const savedRequest = page.waitForRequest((request) => new URL(request.url()).pathname === '/api/v1/corrections');
  await page.getByRole('button', { name: 'Save correction', exact: true }).click();
  const savedCorrection = (await savedRequest).postDataJSON().correction;
  expect(savedCorrection.keyframe_boxes).toEqual([{ bbox_xyxy: bounds, source_frame: interval[0] }]);
  expect([savedCorrection.source_frame_start, savedCorrection.source_frame_end]).toEqual(interval);
  await expect(page.locator('.case-subtitle')).toContainText(/Correction saved|Published/);
  await page.getByRole('button', { name: 'Review', exact: true }).click();
}

async function buildLatest(page: Page) {
  await page.getByRole('button', { name: 'Build reviewed video', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Build reviewed video', exact: true })).toBeDisabled({ timeout: 60_000 });
  await expect(page.locator('.version-selector select')).toHaveValue('latest_reviewed', { timeout: 60_000 });
  await playable(page);
}

test('synthetic approval, immutable Final and reopened revision remain bound to the reviewed bytes', async ({ page, syntheticWorkspace }, testInfo) => {
  test.setTimeout(180_000);
  const { url, caseId, workspacePath } = syntheticWorkspace;
  const repository = path.resolve(import.meta.dirname, '../../..');
  const python = (code: string, args: string[]) => JSON.parse(execFileSync(
    process.env.REDACTOR_SYNTHETIC_PYTHON || 'python3.12', ['-B', '-c', code, ...args], {
      encoding: 'utf8', cwd: repository, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONPATH: [path.join(repository, 'src'), repository].join(path.delimiter) },
    },
  ));
  const evidence: Record<string, unknown> = {
    actor, browser: testInfo.project.name, browser_version: page.context().browser()?.version(), transitions: [],
  };
  const transitions = evidence.transitions as unknown[];
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const saveEvidence = () => writeFileSync(testInfo.outputPath('lifecycle-evidence.json'), JSON.stringify(evidence, null, 2));
  let sessionId = '';
  const status = async (label: string) => {
    const response = await page.request.get(`${url}/api/v1/finalization-status`, { params: { case_id: caseId, session_id: sessionId } });
    expect(response.ok()).toBe(true);
    const { result } = await response.json();
    transitions.push({ label, result }); saveEvidence();
    return result;
  };
  const latestPointer = () => jsonFile(path.join(workspacePath, 'latest_reviewed/current.json')).cases[caseId];
  const finalPointer = () => jsonFile(path.join(workspacePath, 'final/current.json')).cases[caseId];
  const finalArtifacts = () => {
    const pointer = finalPointer();
    const manifestPath = path.join(workspacePath, pointer.finalization_manifest);
    const manifest = jsonFile(manifestPath);
    const mediaPath = path.join(path.dirname(manifestPath), manifest.final_media_validation);
    const regionPath = path.join(path.dirname(manifestPath), manifest.final_region_validation);
    const latest = latestPointer();
    expect(sha256(path.join(workspacePath, pointer.final_video))).toBe(pointer.final_video_sha256);
    expect(pointer.finalization_manifest_artifact_sha256).toBe(sha256(manifestPath));
    expect(sha256(mediaPath)).toBe(manifest.final_media_validation_sha256);
    expect(sha256(regionPath)).toBe(manifest.final_region_validation_sha256);
    expect(manifest.final_video_sha256).toBe(latest.video_artifact_sha256);
    expect(manifest.final_video_sha256).toBe(sha256(path.join(workspacePath, latest.latest_reviewed.path)));
    expect(pointer.approved_latest_reviewed_revision_id).toBe(latest.revision_id);
    expect(manifest.latest_reviewed_revision_id).toBe(latest.revision_id);
    for (const key of ['finalization_id', 'final_video_sha256', 'finalization_input_sha256', 'reviewed_region_set_sha256', 'source_sha256', 'sweep_acknowledgement_sha256', 'workspace_manifest_sha256']) {
      expect(pointer[key]).toBe(manifest[key]);
    }
    for (const key of ['latest_reviewed_revision_id', 'latest_reviewed_video_sha256', 'reviewed_region_set_sha256', 'source_sha256', 'workspace_manifest_sha256', 'guidance_identity_hash', 'guidance_unreviewed_count']) {
      expect(manifest.sweep_acknowledgement[key]).toBe(manifest[key]);
    }
    expect(jsonFile(mediaPath).passed).toBe(true);
    expect(jsonFile(mediaPath).byte_equal_to_latest_reviewed).toBe(true);
    expect(jsonFile(regionPath).passed).toBe(true);
    return { pointer, manifest, media_validation: jsonFile(mediaPath), region_validation: jsonFile(regionPath), latest };
  };
  const reload = async () => {
    await page.reload();
    const resume = page.getByRole('button', { name: 'Resume review', exact: true });
    if (await resume.count()) await resume.click();
    await expect(page.locator('#sessionBanner')).toContainText(actor.display_name);
  };
  const expectPreservedFinal = (artifacts: ReturnType<typeof finalArtifacts>) => {
    const revision = path.dirname(path.join(workspacePath, artifacts.pointer.finalization_manifest));
    expect(sha256(path.join(workspacePath, artifacts.pointer.final_video))).toBe(artifacts.pointer.final_video_sha256);
    expect(sha256(path.join(workspacePath, artifacts.pointer.finalization_manifest))).toBe(artifacts.pointer.finalization_manifest_artifact_sha256);
    expect(sha256(path.join(revision, artifacts.manifest.final_media_validation))).toBe(artifacts.manifest.final_media_validation_sha256);
    expect(sha256(path.join(revision, artifacts.manifest.final_region_validation))).toBe(artifacts.manifest.final_region_validation_sha256);
  };
  const approveAndFinalize = async (label: string, previousRequest?: unknown) => {
    evidence[`${label}_playback`] = await playFullInterval(page);
    const ackResponse = page.waitForResponse((response) => new URL(response.url()).pathname === '/api/v1/events/sweep');
    await expect(page.getByRole('button', { name: 'Approve full-video review', exact: true })).toBeEnabled();
    await page.getByRole('button', { name: 'Approve full-video review', exact: true }).click();
    const acknowledgement = await (await ackResponse).json();
    evidence[`${label}_acknowledgement`] = acknowledgement;
    expect(acknowledgement.event.actor.display_name).toBe(actor.display_name);
    const ready = await status(`${label}_approved`);
    expect(ready.ready).toBe(true);
    expect(ready.finalized).toBe(false);
    expect(ready.finalization_request).toBeTruthy();
    if (previousRequest) {
      const pointerBeforeReplay = finalPointer();
      const rejected = await page.request.post(`${url}/api/v1/finalize`, {
        data: { session_id: sessionId, case_id: caseId, actor, finalization_request: previousRequest },
      });
      const body = await rejected.json();
      evidence.ready_revision_stale_request_rejection = { http_status: rejected.status(), body, request: previousRequest };
      expect(body.ok).toBe(false);
      expect(body.result.finalized).toBe(false);
      expect(body.result.blockers).toEqual([
        `${caseId}: finalization request latest_reviewed_revision_id mismatch`,
        `${caseId}: finalization request reviewed_region_set_sha256 mismatch`,
        `${caseId}: finalization request sweep_acknowledgement_sha256 mismatch`,
      ]);
      expect(finalPointer()).toEqual(pointerBeforeReplay);
      expect((await status('new_ready_revision_rejected_old_request')).ready).toBe(true);
    }
    await page.getByRole('button', { name: 'Final Results', exact: true }).click();
    await expect(page.locator('.final-status')).toContainText('Ready to create Final');
    await page.getByRole('button', { name: 'Create Final', exact: true }).click();
    await expect(page.locator('.final-status')).toContainText(ready.finalization_request.latest_reviewed_revision_id);
    const response = page.waitForResponse((item) => new URL(item.url()).pathname === '/api/v1/finalize');
    await page.getByRole('button', { name: 'Create Final', exact: true }).click();
    const finalized = await (await response).json();
    evidence[`${label}_finalize`] = finalized;
    expect(finalized.ok).toBe(true);
    expect(finalized.result.finalized).toBe(true);
    expect(finalized.result.byte_equal_to_latest_reviewed).toBe(true);
    const artifacts = finalArtifacts();
    evidence[`${label}_artifacts`] = artifacts; saveEvidence();
    await expect(page.locator('.final-status')).toContainText('Final current');
    await page.locator('.version-selector select').selectOption('final_reviewed');
    evidence[`${label}_final_playback`] = await playFullInterval(page);
    await reload();
    await expect(page.locator('.final-status')).toContainText('Final current');
    const current = await status(`${label}_final_reloaded`);
    expect(current.finalized).toBe(true);
    expect(current.finalization_id).toBe(artifacts.pointer.finalization_id);
    await page.locator('.version-selector select').selectOption('final_reviewed');
    await playable(page);
    await page.screenshot({ path: testInfo.outputPath(`${label}-final.png`), fullPage: true });
    return { request: ready.finalization_request, artifacts };
  };
  try {
    await page.goto(`${url}/app/${caseId}`);
    page.once('dialog', (dialog) => dialog.accept());
    const sessionResponse = page.waitForResponse((response) => new URL(response.url()).pathname === '/api/v1/sessions' && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'New review session', exact: true }).click();
    sessionId = (await (await sessionResponse).json()).session.session_id;
    evidence.session_id = sessionId;
    await page.getByRole('button', { name: 'Attribution', exact: true }).click();
    await page.getByLabel('Reviewer name', { exact: true }).fill(actor.display_name);
    await page.getByRole('button', { name: 'Save attribution', exact: true }).click();
    await expect(page.locator('#sessionBanner')).toContainText(actor.display_name);
    const initial = await status('fresh');
    expect(initial.finalized).toBe(false);
    expect(initial.historical_final).toEqual({});
    await saveCorrection(page, [120, 159], [526, 110, 582, 166]);
    await expect(page.getByRole('button', { name: 'Approve full-video review', exact: true })).toBeDisabled();
    await buildLatest(page);
    const unapproved = await status('latest_unapproved');
    expect(unapproved.ready).toBe(false);
    expect(unapproved.blockers.join('\n')).toContain('full-video sweep');
    expect(unapproved.finalization_request).toBeNull();
    const blockedFinal = await page.request.post(`${url}/api/v1/finalize`, { data: { session_id: sessionId, case_id: caseId, actor } });
    const blockedFinalBody = await blockedFinal.json();
    evidence.preapproval_rejection = { http_status: blockedFinal.status(), body: blockedFinalBody };
    expect(blockedFinal.status()).toBe(409);
    expect(blockedFinalBody.ok).toBe(false);
    expect((await status('preapproval_attempt_blocked')).final_video).toBeNull();
    expect(existsSync(path.join(workspacePath, 'final/current.json'))).toBe(false);
    await page.getByRole('button', { name: 'Final Results', exact: true }).click();
    await expect(page.getByRole('button', { name: 'Create Final', exact: true })).toHaveCount(0);
    await page.locator('.case-tabs button').first().click();
    await page.locator('.version-selector select').selectOption('latest_reviewed');
    const first = await approveAndFinalize('first');

    // Reopening is a supported production Python API, without a React control
    // or HTTP route. Let that API write its own event and pointer; never forge them.
    await page.goto('about:blank');
    const reopened = python(`
import json, sys
from pathlib import Path
from redactor import review_finalization, review_sessions
package = Path(sys.argv[1])
print(json.dumps(review_finalization.reopen_case_final_for_review(
    package_root=package, case_id=sys.argv[3],
    session_dir=review_sessions.session_directory(package, sys.argv[2]),
    actor={"display_name": sys.argv[4]},
    reason="Automated synthetic lifecycle test: reopen for a pixel-affecting correction, not a human privacy audit",
)))
`, [workspacePath, sessionId, caseId, actor.display_name]);
    evidence.reopen = reopened; saveEvidence();
    expect(reopened.ok).toBe(true);
    expect(reopened.historical_final_pointer.current).toBe(false);
    expectPreservedFinal(first.artifacts);
    await page.goto(`${url}/app/${caseId}`);
    await reload();
    const reopenedStatus = await status('reopened');
    expect(reopenedStatus.finalized).toBe(false);
    expect(reopenedStatus.ready).toBe(false);
    expect(reopenedStatus.historical_final.finalization_id).toBe(first.artifacts.pointer.finalization_id);
    await saveCorrection(page, [0, 39], [20, 20, 400, 60]);
    const stale = await page.request.post(`${url}/api/v1/finalize`, { data: { session_id: sessionId, case_id: caseId, actor, finalization_request: first.request } });
    const staleResult = await stale.json();
    evidence.stale_request_rejection = { http_status: stale.status(), body: staleResult, request: first.request }; saveEvidence();
    expect(staleResult.ok).toBe(false);
    expect(staleResult.result?.finalized || false).toBe(false);
    await buildLatest(page);
    const secondLatest = latestPointer();
    expect(secondLatest.revision_id).not.toBe(first.artifacts.latest.revision_id);
    expect(secondLatest.video_artifact_sha256).not.toBe(first.artifacts.latest.video_artifact_sha256);
    const pixelChange = python(`
import hashlib, json, sys
import cv2
import numpy as np
regions = []
for filename in sys.argv[1:]:
    capture = cv2.VideoCapture(filename)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 20)
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError("Synthetic revision frame 20 could not be decoded")
    regions.append(image[20:60, 20:400])
difference = np.abs(regions[0].astype(np.int16) - regions[1].astype(np.int16))
print(json.dumps({"source_frame": 20, "roi_xyxy": [20, 20, 400, 60],
    "decoded_roi_sha256": [hashlib.sha256(region.tobytes()).hexdigest() for region in regions],
    "mean_absolute_difference": float(difference.mean()),
    "changed_channel_values": int(np.count_nonzero(difference))}))
`, [path.join(workspacePath, first.artifacts.pointer.final_video), path.join(workspacePath, secondLatest.latest_reviewed.path)]);
    evidence.reopened_pixel_change = pixelChange;
    expect(pixelChange.decoded_roi_sha256[0]).not.toBe(pixelChange.decoded_roi_sha256[1]);
    expect(pixelChange.changed_channel_values).toBeGreaterThan(0);
    const changed = await status('new_latest_still_unapproved');
    expect(changed.ready).toBe(false);
    expect(changed.finalized).toBe(false);
    expect(changed.finalization_request).toBeNull();
    expectPreservedFinal(first.artifacts);
    await reload();
    await page.getByRole('button', { name: 'Final Results', exact: true }).click();
    await expect(page.locator('.final-status')).toContainText('Final historical');
    await expect(page.locator('.final-status')).toContainText(first.artifacts.pointer.finalization_id);
    await expect(page.getByRole('button', { name: 'Create Final', exact: true })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath('historical-after-new-latest.png'), fullPage: true });
    await page.locator('.case-tabs button').first().click();
    await page.locator('.version-selector select').selectOption('latest_reviewed');
    const second = await approveAndFinalize('second', first.request);
    expect(second.artifacts.pointer.finalization_id).not.toBe(first.artifacts.pointer.finalization_id);
    expect(second.artifacts.manifest.sweep_acknowledgement_sha256).not.toBe(first.artifacts.manifest.sweep_acknowledgement_sha256);
    expectPreservedFinal(first.artifacts);
    expect(errors).toEqual([]);
  } finally {
    evidence.browser_errors = errors;
    saveEvidence();
  }
});
