import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MIN_SPEED_RATIO,
  alignSegment,
  alignSegments,
  minSpeedRatio,
  summarizeAlignment,
  underfillRatio,
  type AlignInputSegment,
  type AlignSettings,
} from './align.js';

const SETTINGS: AlignSettings = { maxSpeedRatio: 1.15, allowedOverflowMs: 300 };

function seg(generatedDurationMs: number, startMs = 0, endMs = 1000): AlignInputSegment {
  return { segmentId: 'seg_0001', startMs, endMs, audioPath: '/tmp/seg_0001.wav', generatedDurationMs };
}

describe('narration pause and contention policy', () => {
  const narration = { ...SETTINGS, preserveNarrationPauses: true };

  it('leaves the full tail pause anchored at the source cue, even with an explicit slowdown floor', () => {
    const [a] = alignSegments([seg(1100, 500, 2500)], { ...narration, minSpeedRatio: 0.8 }, 3200);
    expect(a).toMatchObject({ startMs: 500, speedRatio: 1, placedDurationMs: 1100, status: 'ok' });
    expect(2500 - (a!.startMs + a!.placedDurationMs)).toBe(900);
  });

  it('borrows a real 700 ms gap without rushing a 2200 ms read in a 2000 ms cue', () => {
    const [a] = alignSegments([seg(2200, 0, 2000), seg(1000, 2700, 3700)], narration);
    expect(a).toMatchObject({ startMs: 0, placedDurationMs: 2200, speedRatio: 1, status: 'ok' });
  });

  it('does not mistake an overlapping subtitle window for free time before the next voice', () => {
    const [a] = alignSegments([seg(2400, 0, 2500), seg(800, 1800, 2800)], narration);
    expect(a).toMatchObject({ startMs: 0, status: 'timing-conflict', speedRatio: 1.15 });
    expect(a!.overflowMs).toBeGreaterThan(0);
  });
});

describe('alignSegment', () => {
  it('places a fitting segment at natural speed (status ok)', () => {
    // 98 % of the line: inside UNDERFILL_TOLERANCE, so not slowed.
    const a = alignSegment(seg(980, 0, 1000), SETTINGS);
    expect(a.status).toBe('ok');
    expect(a.speedRatio).toBe(1);
    expect(a.overflowMs).toBe(0);
    expect(a.placedDurationMs).toBe(980);
    expect(a.startMs).toBe(0);
  });

  it('treats an exactly-fitting segment as ok', () => {
    const a = alignSegment(seg(1000, 0, 1000), SETTINGS);
    expect(a.status).toBe('ok');
    expect(a.speedRatio).toBe(1);
    expect(a.overflowMs).toBe(0);
  });

  it('speeds up within the cap to fit (needs-review, no overflow)', () => {
    // window 1000ms, generated 1100ms -> required ratio 1.1 (<=1.15) -> fits.
    const a = alignSegment(seg(1100, 0, 1000), SETTINGS);
    expect(a.status).toBe('needs-review');
    expect(a.speedRatio).toBeCloseTo(1.1, 5);
    expect(a.placedDurationMs).toBe(1000);
    expect(a.overflowMs).toBe(0);
  });

  it('caps speed at maxSpeedRatio and allows overflow within budget', () => {
    // window 1000ms, generated 1300ms. Required ratio 1.3 capped to 1.15.
    // placed = 1300/1.15 = ~1130 -> overflow ~130ms <= 300 allowed.
    const a = alignSegment(seg(1300, 0, 1000), SETTINGS);
    expect(a.status).toBe('needs-review');
    expect(a.speedRatio).toBeCloseTo(1.15, 5);
    expect(a.placedDurationMs).toBe(Math.round(1300 / 1.15));
    expect(a.overflowMs).toBe(Math.round(1300 / 1.15) - 1000);
    expect(a.overflowMs).toBeLessThanOrEqual(SETTINGS.allowedOverflowMs);
  });

  it('marks timing-conflict when it cannot fit even at max speed + overflow', () => {
    // window 1000ms, generated 2000ms. capped 1.15 -> placed ~1739 -> overflow 739 > 300.
    const a = alignSegment(seg(2000, 0, 1000), SETTINGS);
    expect(a.status).toBe('timing-conflict');
    expect(a.speedRatio).toBeCloseTo(1.15, 5);
    expect(a.overflowMs).toBeGreaterThan(SETTINGS.allowedOverflowMs);
  });

  it('never compresses beyond maxSpeedRatio', () => {
    const a = alignSegment(seg(5000, 0, 1000), { maxSpeedRatio: 1.15, allowedOverflowMs: 0 });
    expect(a.speedRatio).toBeLessThanOrEqual(1.15);
  });

  it('honors a larger allowedOverflowMs budget (accepts as needs-review)', () => {
    const a = alignSegment(seg(2000, 0, 1000), { maxSpeedRatio: 1.15, allowedOverflowMs: 1000 });
    expect(a.status).toBe('needs-review');
  });

  it('handles a zero-length window as a timing-conflict when audio exists', () => {
    const a = alignSegment(seg(500, 1000, 1000), SETTINGS);
    expect(a.status).toBe('timing-conflict');
    expect(a.speedRatio).toBe(1);
  });

  it('keeps integer millisecond timings', () => {
    const a = alignSegment(seg(1234, 0, 999), SETTINGS);
    expect(Number.isInteger(a.placedDurationMs)).toBe(true);
    expect(Number.isInteger(a.overflowMs)).toBe(true);
  });

  it('respects maxSpeedRatio <= 1 as no compression', () => {
    const a = alignSegment(seg(1500, 0, 1000), { maxSpeedRatio: 1, allowedOverflowMs: 0 });
    expect(a.speedRatio).toBe(1);
    expect(a.status).toBe('timing-conflict');
  });
});

describe('alignSegments + summarizeAlignment', () => {
  it('summarizes a mixed batch correctly', () => {
    const inputs: AlignInputSegment[] = [
      { segmentId: 'seg_0001', startMs: 0, endMs: 1000, audioPath: 'a', generatedDurationMs: 800 }, // ok
      { segmentId: 'seg_0002', startMs: 1000, endMs: 2000, audioPath: 'b', generatedDurationMs: 1100 }, // needs-review + atempo
      { segmentId: 'seg_0003', startMs: 2000, endMs: 3000, audioPath: 'c', generatedDurationMs: 5000 }, // timing-conflict
    ];
    const aligned = alignSegments(inputs, SETTINGS);
    const summary = summarizeAlignment(aligned);
    expect(summary.total).toBe(3);
    expect(summary.ok).toBe(1);
    expect(summary.needsReview).toBe(1);
    expect(summary.timingConflicts).toBe(1);
    expect(summary.needsAtempo).toBeGreaterThanOrEqual(1);
  });

  it('does not let the overflow budget spill a clip into the next line', () => {
    // Regression: the gap-aware window already runs to the next line's start, so
    // allowing another `allowedOverflowMs` on top accepted up to 1.5 s of
    // literal overlap — two voices at once, reported as a harmless
    // needs-review, so nothing downstream tried to shorten it.
    const settings: AlignSettings = { maxSpeedRatio: 1, allowedOverflowMs: 1500 };
    const inputs: AlignInputSegment[] = [
      { segmentId: 'seg_0001', startMs: 0, endMs: 1000, audioPath: 'a', generatedDurationMs: 1800 },
      { segmentId: 'seg_0002', startMs: 1000, endMs: 2000, audioPath: 'b', generatedDurationMs: 500 },
    ];
    const [first] = alignSegments(inputs, settings, 2000);
    expect(first?.overflowMs).toBe(800);
    expect(first?.status).toBe('timing-conflict');
    expect(first?.note).toContain('into the next line');
  });

  it('still tolerates overflow into a real silence gap', () => {
    // Nothing is spoken until 5000 ms, so the window runs to 5000 and a clip
    // that fits inside it is simply `ok` — the gap does the work, no budget
    // needed.
    const settings: AlignSettings = { maxSpeedRatio: 1, allowedOverflowMs: 1500 };
    const inputs: AlignInputSegment[] = [
      { segmentId: 'seg_0001', startMs: 0, endMs: 1000, audioPath: 'a', generatedDurationMs: 1800 },
      { segmentId: 'seg_0002', startMs: 5000, endMs: 6000, audioPath: 'b', generatedDurationMs: 500 },
    ];
    const [first] = alignSegments(inputs, settings, 6000);
    expect(first?.overflowMs).toBe(0);
    expect(first?.status).toBe('ok');
  });

  it('keeps the full budget for a trailing segment of unknown total duration', () => {
    const settings: AlignSettings = { maxSpeedRatio: 1, allowedOverflowMs: 1500 };
    const inputs: AlignInputSegment[] = [
      { segmentId: 'seg_0001', startMs: 0, endMs: 1000, audioPath: 'a', generatedDurationMs: 1800 },
    ];
    const [only] = alignSegments(inputs, settings);
    expect(only?.overflowMs).toBe(800);
    expect(only?.status).toBe('needs-review');
  });
});

describe('slowing a clip shorter than its line (underfill)', () => {
  it('slows a short clip to fill the line, never below the floor', () => {
    // 900 of 1000 ms: slowed to exactly fill (0.9 is also the default floor).
    const a = alignSegment(seg(900, 0, 1000), SETTINGS);
    expect(a.status).toBe('ok');
    expect(a.speedRatio).toBeCloseTo(0.9, 5);
    expect(a.placedDurationMs).toBe(1000);
    expect(a.note).toContain('Slowed');
    // 800 of 1000 ms: the floor holds; the clip ends 111 ms early, not 200.
    const b = alignSegment(seg(800, 0, 1000), SETTINGS);
    expect(b.speedRatio).toBe(DEFAULT_MIN_SPEED_RATIO);
    expect(b.placedDurationMs).toBe(Math.round(800 / 0.9));
  });

  it('fills the line\'s OWN time, not the pause before the next line', () => {
    // Own window 1000 ms, next line at 3000: the clip may NOT be slowed into
    // the 2 s pause (the original's own silence).
    const [a] = alignSegments([seg(950, 0, 1000), { ...seg(500, 3000, 3500), segmentId: 'seg_0002' }], SETTINGS);
    expect(a!.speedRatio).toBeCloseTo(0.95, 5);
    expect(a!.placedDurationMs).toBe(1000);
  });

  it('leaves a clip that spills into the following silence alone', () => {
    const [a] = alignSegments([seg(1500, 0, 1000), { ...seg(500, 3000, 3500), segmentId: 'seg_0002' }], SETTINGS);
    expect(a!.speedRatio).toBe(1);
    expect(a!.status).toBe('ok');
  });

  it('is off with minSpeedRatio 1, and counted in the summary otherwise', () => {
    expect(alignSegment(seg(500, 0, 1000), { ...SETTINGS, minSpeedRatio: 1 }).speedRatio).toBe(1);
    const aligned = [alignSegment(seg(800, 0, 1000), SETTINGS), alignSegment(seg(1000, 0, 1000), SETTINGS)];
    expect(summarizeAlignment(aligned)).toMatchObject({ ok: 2, slowed: 1, needsAtempo: 0 });
  });

  it('underfillRatio: tolerance, floor and degenerate inputs', () => {
    expect(underfillRatio(975, 1000, 0.9)).toBe(1);
    expect(underfillRatio(950, 1000, 0.9)).toBeCloseTo(0.95, 5);
    expect(underfillRatio(100, 1000, 0.3)).toBe(0.5); // never below atempo's single-stage 0.5
    expect(underfillRatio(0, 1000, 0.9)).toBe(1);
    expect(underfillRatio(500, 0, 0.9)).toBe(1);
  });

  it('reads the floor from VD_ALIGN_MIN_SPEED_RATIO, ignoring nonsense', () => {
    const before = process.env.VD_ALIGN_MIN_SPEED_RATIO;
    try {
      process.env.VD_ALIGN_MIN_SPEED_RATIO = '0.85';
      expect(minSpeedRatio()).toBe(0.85);
      process.env.VD_ALIGN_MIN_SPEED_RATIO = '1.4';
      expect(minSpeedRatio()).toBe(DEFAULT_MIN_SPEED_RATIO);
      process.env.VD_ALIGN_MIN_SPEED_RATIO = 'fast';
      expect(minSpeedRatio()).toBe(DEFAULT_MIN_SPEED_RATIO);
    } finally {
      if (before === undefined) delete process.env.VD_ALIGN_MIN_SPEED_RATIO;
      else process.env.VD_ALIGN_MIN_SPEED_RATIO = before;
    }
  });
});
