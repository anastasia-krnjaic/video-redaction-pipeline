import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { FinalResultsPage } from '../src/pages/FinalResultsPage';
import type { FinalizationStatus, WorkspaceSummary } from '../src/types/api';

const { useStateMock } = vi.hoisted(() => ({ useStateMock: vi.fn() }));

vi.mock('react', async (importOriginal) => {
  const actual = await importOriginal<typeof import('react')>();
  return { ...actual, useState: useStateMock.mockImplementation(actual.useState) };
});

vi.mock('../src/hooks/usePersistentState', () => ({
  usePersistentState: (_key: string, initial: unknown) => [initial, vi.fn()],
}));
vi.mock('../src/hooks/useVideoController', () => ({ useVideoController: () => ({}) }));
vi.mock('../src/components/ReviewVideoPlayer', () => ({ ReviewVideoPlayer: () => null }));

const workspace: WorkspaceSummary = {
  alignment: {},
  api_schema_version: 'final_review_workspace_api.v1',
  cases: {
    case: {
      case_id: 'case',
      display_name: 'Synthetic case',
      fps: '20/1',
      frame_count: 160,
      source_frame_start: 0,
      source_frame_end: 159,
      source_path: 'media/case/original.mp4',
      status: 'ready',
      video_roles: [],
    },
  },
  entities: { cases: {} },
  raw_signals: {},
  tasks: { actions: [], task_count: 0, tasks: [] },
  timeline: {},
  workspace: {},
};

const blockedStatus: FinalizationStatus = {
  schema_version: 'review_finalization_status.v1',
  case_id: 'case',
  finalized: false,
  ready: false,
  final_video: null,
  finalization_id: null,
  finalization_request: null,
  historical_final: {},
  blockers: ['case: full-video sweep has not been acknowledged for Latest reviewed'],
  blocker_groups: [{
    key: 'full_video_approval',
    label: 'Full-video approval is stale or missing',
    count: 1,
  }],
};

const historicalFinal = {
  finalization_id: 'finalization_previous',
  final_video: 'final/case/previous.mp4',
  final_video_sha256: 'previous_media_hash',
  historical_status: 'stale',
};

function renderStatus(status: FinalizationStatus): string {
  // Seed the page's loaded status; SSR does not run its API-loading effect.
  useStateMock.mockImplementationOnce(() => [{ case: status }, vi.fn()]);
  return renderToStaticMarkup(createElement(FinalResultsPage, {
    attribution: null,
    events: [],
    session: null,
    workspace,
    onError: vi.fn(),
    onEventsChange: vi.fn(),
    onRequireAttribution: vi.fn(),
  }));
}

describe('Final Results backend status presentation', () => {
  it('shows actual approval blockers for a never-finalized case with empty historical_final', () => {
    const html = renderStatus(blockedStatus);

    expect(html).toContain('Full-video review required');
    expect(html).toContain('Final media unavailable');
    expect(html).toContain('Full-video approval is stale or missing (1)');
    expect(html).toContain(blockedStatus.blockers![0]);
    expect(html).not.toContain('Final historical');
    expect(html).not.toContain('Historical Final');
    expect(html).not.toContain('Create Final');
  });

  it.each([undefined, null, { finalization_id: '' }, { finalization_id: ' ' }])(
    'keeps a blocked case blocked without a historical Final identity (%j)',
    (historical) => {
      const html = renderStatus({ ...blockedStatus, historical_final: historical });

      expect(html).toContain(blockedStatus.blockers![0]);
      expect(html).not.toContain('Final historical');
      expect(html).not.toContain('Create Final');
    },
  );

  it('preserves an authoritative current Final', () => {
    const html = renderStatus({
      ...blockedStatus,
      finalized: true,
      final_video: 'final/case/current.mp4',
      finalization_id: 'finalization_current',
      blockers: [],
      blocker_groups: [],
    });

    expect(html).toContain('Final current');
    expect(html).toContain('Final media is available.');
    expect(html).not.toContain('Final media unavailable');
    expect(html).not.toContain('Final historical');
    expect(html).not.toContain('Create Final');
  });

  it('preserves a genuine stale historical Final without treating it as current', () => {
    const html = renderStatus({ ...blockedStatus, historical_final: historicalFinal });

    expect(html).toContain('Final historical — case reopened');
    expect(html).toContain('Historical Final finalization_previous is no longer current.');
    expect(html).not.toContain('Final current');
    expect(html).not.toContain('Final media is available.');
    expect(html).not.toContain('Create Final');
  });

  it('uses backend readiness ahead of a previous historical Final', () => {
    const html = renderStatus({
      ...blockedStatus,
      ready: true,
      historical_final: historicalFinal,
      blockers: [],
      blocker_groups: [],
      finalization_request: { latest_reviewed_revision_id: 'latest_reviewed_current' },
    });

    expect(html).toContain('Ready to create Final');
    expect(html).toContain('Create Final');
    expect(html).not.toContain('Final historical');
    expect(html).not.toContain('Final current');
  });
});
