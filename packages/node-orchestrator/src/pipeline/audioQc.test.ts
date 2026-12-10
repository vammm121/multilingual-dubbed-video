import { mkdtemp, rm, stat, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { syntheticQcWav as wav } from '../test/syntheticQcWav.js';
import { analyseWindow, openPcmWav } from './audioQcAcoustics.js';
import {
  cachedQcVad,
  measureDubQc,
  optionalMixQc,
  parseMixMeter,
  type QcInput,
} from './audioQc.js';

const tone = (t: number, hz = 150, gain = 0.25) => gain * Math.sin((2 * Math.PI * hz * t) / 1000);
const measure = (a: Buffer, rate = 16000, channels = 1) =>
  analyseWindow({ data: a.subarray(44), rate, channels });
const unit = (id: string, startMs: number, endMs: number, placedDurationMs = endMs - startMs) => ({
  segmentId: id,
  startMs,
  endMs,
  placedDurationMs,
  speedRatio: 1,
});
const src = (id: string, startMs: number, endMs: number, speakerId = 'A') => ({
  id,
  startMs,
  endMs,
  speakerId,
});
const group = (id: string, segmentIds: string[]) => ({
  id,
  segmentIds,
  text: 'Hôm nay trời mưa nhẹ.',
  speakerId: 'A',
});
let tmp: string;
beforeEach(async () => {
  tmp = await mkdtemp(path.join(os.tmpdir(), 'vd-audio-qc-'));
});
afterEach(async () => {
  vi.unstubAllEnvs();
  await rm(tmp, { recursive: true, force: true });
});
const put = async (name: string, b: Buffer | string) => {
  const p = path.join(tmp, name);
  await writeFile(p, b);
  return p;
};
const base = (stem: string): QcInput => ({
  stem,
  aligned: [],
  groups: [],
  source: [],
  targetLanguage: 'vi',
  greetings: [],
  signal: new AbortController().signal,
});

describe('audio QC: local synthetic signals', () => {
  it('measures activity, an internal pause, RMS, sample peak and pitch rather than window width', () => {
    const signal = (t: number) => ((t >= 100 && t < 600) || (t >= 900 && t < 1400) ? tone(t) : 0);
    const s = measure(wav(1700, signal));
    expect(s).toMatchObject({
      onsetMs: 100,
      offsetMs: 1400,
      activeMs: 1000,
      internalPauses100ms: 1,
      longestInternalPauseMs: 300,
    });
    expect(s.pitch.reliable).toBe(true);
    expect(s.pitch.medianHz!).toBeCloseTo(150, 0);
    const loud = measure(wav(1700, (t) => signal(t) * 2));
    expect(loud.activeRmsDbfs! - s.activeRmsDbfs!).toBeCloseTo(6.02, 1);
    expect(loud.samplePeakDbfs! - s.samplePeakDbfs!).toBeCloseTo(6.02, 1);
    const high = measure(wav(1000, (t) => tone(t, 180)));
    expect(12 * Math.log2(high.pitch.medianHz! / s.pitch.medianHz!)).toBeCloseTo(3.16, 1);
  });
  it('does not invent F0, zero dB, or silent phonemes when pitch is unreliable', () => {
    expect(measure(wav(1000))).toMatchObject({
      onsetMs: null,
      offsetMs: null,
      activeMs: 0,
      activeRmsDbfs: null,
      samplePeakDbfs: null,
      pitch: { reliable: false, medianHz: null },
    });
    const anti = measure(
      wav(500, (t, c) => tone(t) * (c ? -1 : 1), 48000, 2),
      48000,
      2,
    );
    expect(anti.activeMs).toBe(500);
    expect(anti.pitch.medianHz).toBeNull();
    let seed = 17;
    const noise = measure(
      wav(1000, () => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return 0.3 * (seed / 0x80000000 - 1);
      }),
    );
    expect(noise.pitch.reliable).toBe(false);
  });
  it('seeks bounded native stereo PCM windows and rejects invalid/truncated data', async () => {
    const orig = wav(250, (t, c) => tone(t) * (c ? -1 : 1), 48000, 2);
    const p = await put('a.wav', orig),
      r = await openPcmWav(p);
    try {
      expect(r.stamp.bytes).toBe(orig.length);
      expect(r.durationMs).toBe(250);
      expect((await r.read(100, 200)).data.length).toBe(4800 * 4);
      await expect(r.read(0, 31000)).rejects.toThrow('invalid-window');
    } finally {
      await r.close();
    }
    await expect(
      openPcmWav(await put('truncated.wav', orig.subarray(0, orig.length - 1))),
    ).rejects.toThrow('truncated-wav');
    orig.writeUInt16LE(3, 20);
    await expect(openPcmWav(await put('float.wav', orig))).rejects.toThrow('unsupported-wav');
  });
  it('accepts only a cache that belongs to this source and has unambiguous intervals', async () => {
    const audio = await put('a.wav', wav(1200));
    const s = await stat(audio);
    const cache = await put('map.json', '{}'),
      stamp = { sizeBytes: s.size, mtimeMs: Math.round(s.mtimeMs) };
    const regions = [{ startMs: 50, endMs: 350 }];
    const fill = (a: unknown, r: unknown) =>
      writeFile(cache, JSON.stringify({ audio: a, regions: r }));
    await fill(stamp, regions);
    expect(await cachedQcVad(audio, cache)).toEqual(regions);
    await fill({ ...stamp, mtimeMs: stamp.mtimeMs + 10 }, regions);
    expect(await cachedQcVad(audio, cache)).toBeUndefined();
    await fill(stamp, [...regions, { startMs: 200, endMs: 450 }]);
    expect(await cachedQcVad(audio, cache)).toBeUndefined();
  });
  it('compares actual aligned activity to mapped source anchors by member IDs; never emits text or raw paths', async () => {
    const stem = await put(
      'dub.wav',
      wav(5000, (t) => ((t >= 1300 && t < 1800) || (t >= 3000 && t < 3300) ? tone(t, 180) : 0)),
    );
    const isolate = await put(
      'vocals.wav',
      wav(5000, (t) => (t >= 100 && t < 450 ? tone(t) : 0)),
    );
    const input = {
      ...base(stem),
      aligned: [unit('group-x', 0, 2400, 1900), unit('group-y', 2900, 4000, 500)],
      groups: [
        { ...group('group-x', ['source-a']), text: 'never-print-this-test-marker' },
        group('group-y', ['absent-id']),
      ],
      source: [src('source-a', 0, 2400), src('distractor', 2900, 4000)],
      sourceVad: [
        { startMs: 100, endMs: 450 },
        { startMs: 3000, endMs: 3300 },
      ],
      isolatedSource: isolate,
    };
    const report = await measureDubQc(input),
      [x, y] = report.groups;
    expect(x!).toMatchObject({
      status: 'measured',
      source: { basis: 'isolated-vocals', active: { startMs: 100, endMs: 450 } },
      dub: { active: { startMs: 1300, endMs: 1800 }, tailWithinCueMs: 600, gapToNextMs: 1100 },
      compared: { onsetDeltaMs: 1200, offsetDeltaMs: 1350, sourceRelativeSt: null },
      observations: ['anchor-delta-over-1s'],
    });
    expect(x!.source.metrics!.pitch.medianHz!).toBeCloseTo(150, 0);
    expect(x!.dub!.metrics.pitch.medianHz!).toBeCloseTo(180, 0);
    expect(y!).toMatchObject({
      source: { basis: 'unmapped', active: null },
      compared: { onsetDeltaMs: null, offsetDeltaMs: null },
    });
    const json = JSON.stringify(report);
    expect(json).not.toContain('never-print');
    expect(json).not.toContain(stem);
    expect(json).not.toContain(isolate);
    const {
      groups: [noVad],
    } = await measureDubQc({ ...input, sourceVad: undefined });
    expect(noVad!).toMatchObject({
      source: { basis: 'cue-window-only', metrics: null },
      observations: [],
    });
    const {
      groups: [vadOnly],
    } = await measureDubQc({ ...input, isolatedSource: undefined });
    expect(vadOnly!.source).toMatchObject({ basis: 'cached-source-vad', metrics: null });
  });
  it('does not attribute stacked, greeting, shared source, or cut-off boundaries to one voice', async () => {
    const stem = await put(
      'dub.wav',
      wav(5000, (t) => tone(t)),
    );
    const r = await measureDubQc({
      ...base(stem),
      aligned: [
        unit('a', 0, 600, 800),
        unit('b', 600, 1150),
        unit('c', 1400, 1600),
        unit('d', 2000, 2800),
      ],
      groups: [group('d', ['m1', 'm2'])],
      source: [src('m1', 2000, 2600), src('m2', 2500, 2800)],
      sourceVad: [{ startMs: 2100, endMs: 2700 }],
      greetings: [{ startMs: 1410, endMs: 1490 }],
    });
    expect(r.groups.map((g) => g.status)).toEqual([
      'ambiguous-overlap',
      'ambiguous-overlap',
      'greeting-overlap',
      'measured',
    ]);
    expect(r.groups[0]!.observations).toEqual(['planned-overlap']);
    expect(r.groups[3]!).toMatchObject({
      speakerId: null,
      source: { basis: 'cue-window-only', active: null },
      dub: { atWindowEdge: true },
      compared: { offsetDeltaMs: null },
    });
  });
  it('normalizes each known speaker only after three reliable measured groups per track', async () => {
    const stem = await put(
      'dub.wav',
      wav(4800, (t) => {
        const n = Math.floor(t / 1000);
        return t - n * 1000 < 500 ? tone(t, [150, 180, 210, 300, 150][n] ?? 150) : 0;
      }),
    );
    const units = [0, 1, 2, 3].map((i) => unit(String(i), i * 1000, i * 1000 + 800, 500));
    const r = await measureDubQc({
      ...base(stem),
      aligned: units,
      groups: units.map((u) => group(u.segmentId, [u.segmentId])),
      source: units.map((u, i) => src(u.segmentId, u.startMs, u.endMs, i === 3 ? 'B' : 'A')),
    });
    expect(r.groups[0]!.compared.dubRelativeSt!).toBeCloseTo(-3.16, 1);
    expect(r.groups[1]!.compared.dubRelativeSt).toBe(0);
    expect(r.groups[3]!.compared.dubRelativeSt).toBeNull();
    expect(r.groups.every((g) => g.compared.sourceRelativeSt === null)).toBe(true);
  });
  it('bounds long windows, count and wall-clock; reports omitted units and respects cancellation', async () => {
    const stem = await put('silence.wav', wav(32000, undefined, 8000));
    const long = await measureDubQc({ ...base(stem), aligned: [unit('long', 0, 31500)] });
    expect(long.groups[0]!.status).toBe('window-too-long');
    expect(long.coverage.windowAudioMsRead).toBe(0);
    const many = await measureDubQc({
      ...base(stem),
      aligned: Array.from({ length: 3005 }, (_, i) => unit(String(i), 0, 100)),
    });
    expect(many.coverage).toMatchObject({
      omittedGroups: 5,
      reportedGroups: 3000,
      statuses: { 'ambiguous-overlap': 3000 },
    });
    const ctl = new AbortController();
    ctl.abort();
    await expect(measureDubQc({ ...base(stem), signal: ctl.signal })).rejects.toMatchObject({
      name: 'AbortError',
    });
    const now = Date.now();
    const clock = vi
      .spyOn(Date, 'now')
      .mockReturnValueOnce(now)
      .mockReturnValue(now + 26000);
    try {
      const r = await measureDubQc({ ...base(stem), aligned: [unit('short', 0, 1000)] });
      expect(r.groups[0]!.status).toBe('skipped-budget');
    } finally {
      clock.mockRestore();
    }
  });
  it('only reports valid EBU Summary readings; optional meter is off by default and duration bounded', async () => {
    expect(
      parseMixMeter(
        'old Summary:\n Integrated loudness: I: -99 LUFS\n Summary:\n Integrated loudness:\n I: -23.1 LUFS\n True peak:\n Peak: -2.3 dBFS',
      ),
    ).toEqual({ integratedLufs: -23.1, truePeakDbtp: -2.3 });
    expect(
      parseMixMeter('Summary:\n Integrated loudness: I: -70 LUFS\n True peak: Peak: -inf dBFS'),
    ).toBeNull();
    vi.stubEnv('VD_AUDIO_QC_MIX', '');
    expect((await optionalMixQc('unused', 1000, new AbortController().signal)).status).toBe(
      'not-requested',
    );
    vi.stubEnv('VD_AUDIO_QC_MIX', 'on');
    expect((await optionalMixQc('unused', 300001, new AbortController().signal)).status).toBe(
      'skipped-duration-budget',
    );
  });
});
