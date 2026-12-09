import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import Fastify, { type FastifyReply } from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { toHttpError } from '../httpErrors.js';
import { ProviderRegistry } from '../providers/registry.js';
import { CONSENT_VERSION } from './consent.js';
import { registerProfileRoutes } from './profileRoutes.js';
import { VoiceProfileService } from './profileService.js';
import { VoiceProfileStore } from './profileStore.js';
import { parseWavPcm16 } from './referenceAnalysis.js';
import { ReferencePrep } from './referencePrep.js';
import { NARRATED_SHORT } from '../test/narratedShort.js';
import {
  analyzeProjectSource,
  bestTranscriptWindow,
  encodePcmWav,
  joinPcm,
  pickLineRanges,
  speakerLineRanges,
  TRANSCRIPT_WINDOW_MAX_MS,
  TRANSCRIPT_WINDOW_MIN_MS,
} from './sourceVoices.js';
import { makeSpeakerVoices } from './speakerVoices.js';
import {
  makeVoiceFromVideo,
  sanitizeVoiceFromVideo,
  voiceFromVideoEngine,
  voiceFromVideoPending,
  voiceFromVideoProvider,
} from './voiceFromVideo.js';
import type { Project } from '@videodubber/shared';

const PROJECT = `proj_${'d'.repeat(32)}`;
const POLICY = { minSpeechMs: 3000, idealMs: 8000, maxMs: 8000, transcript: 'unused' as const };

function tone(ms: number, rate = 48_000): Buffer {
  const n = Math.round((ms * rate) / 1000);
  const samples = new Int16Array(n);
  for (let i = 0; i < n; i++) samples[i] = Math.round(0.3 * 32767 * Math.sin((2 * Math.PI * 200 * i) / rate));
  return encodePcmWav({ sampleRate: rate, samples });
}

describe('voices from a project video', () => {
  it('picks the chosen lines in order, merges touching ones, and caps the total', () => {
    const segs = [
      { id: 'a', startMs: 1000, endMs: 3000 },
      { id: 'b', startMs: 3100, endMs: 5000 },
      { id: 'c', startMs: 9000, endMs: 12_000 },
      { id: 'd', startMs: 20_000, endMs: 90_000 },
    ];
    expect(pickLineRanges(segs, ['c', 'a', 'b', 'zzz'])).toEqual([
      { startMs: 1000, endMs: 5000 },
      { startMs: 9000, endMs: 12_000 },
    ]);
    expect(pickLineRanges(segs, ['d'], 60_000)).toEqual([{ startMs: 20_000, endMs: 80_000 }]);
    expect(pickLineRanges(segs, [])).toEqual([]);
  });

  it("takes a speaker's longest clean lines, never their crosstalk, and lists only what it used", () => {
    const segs = [
      { id: 's1', startMs: 0, endMs: 2000, speakerId: 'SPEAKER_00' },
      { id: 's2', startMs: 3000, endMs: 9000, speakerId: 'SPEAKER_00' },
      { id: 'o1', startMs: 9500, endMs: 12_000, speakerId: 'SPEAKER_01' },
      { id: 's3', startMs: 11_000, endMs: 15_000, speakerId: 'SPEAKER_00' }, // over SPEAKER_01
      { id: 's4', startMs: 20_000, endMs: 24_000, speakerId: 'SPEAKER_00' },
    ];
    // 6 s + 4 s, longest first, never s3; in time order.
    expect(speakerLineRanges(segs, 'SPEAKER_00', 10_000)).toEqual({
      ranges: [
        { startMs: 3000, endMs: 9000 },
        { startMs: 20_000, endMs: 24_000 },
      ],
      segmentIds: ['s2', 's4'],
    });
    // Only crosstalk: better than nothing.
    expect(speakerLineRanges(segs, 'SPEAKER_01').segmentIds).toEqual(['o1']);
    expect(speakerLineRanges(segs, 'SPEAKER_07')).toEqual({ ranges: [], segmentIds: [] });
    // A cap that trims a line away does not list it.
    expect(speakerLineRanges(segs, 'SPEAKER_00', 6000).segmentIds).toEqual(['s2']);
  });

  it('joins clips with a short pause, and refuses mixed rates', () => {
    const a = { sampleRate: 1000, samples: new Int16Array([1, 2]) };
    const b = { sampleRate: 1000, samples: new Int16Array([3]) };
    expect(Array.from(joinPcm([a, b], 3).samples)).toEqual([1, 2, 0, 0, 0, 3]);
    expect(() => joinPcm([a, { sampleRate: 2000, samples: new Int16Array(1) }])).toThrow();
    expect(parseWavPcm16(encodePcmWav(a)).samples).toEqual(a.samples);
  });

  it("finds the clearest 8-15 s of one speaker from the recognizer's word timings", () => {
    const w = bestTranscriptWindow(NARRATED_SHORT)!;
    expect(w.endMs - w.startMs).toBeGreaterThanOrEqual(TRANSCRIPT_WINDOW_MIN_MS);
    expect(w.endMs - w.startMs).toBeLessThanOrEqual(TRANSCRIPT_WINDOW_MAX_MS + 400);
    // A speaker change ends a window: alternate speakers every line and none is long enough.
    const alternating = NARRATED_SHORT.map((l, i) => ({ ...l, speakerId: i % 2 ? 'speaker_B' : 'speaker_A' }));
    expect(bestTranscriptWindow(alternating)).toBeUndefined();
    // No word timings, no window (the analysis chooses, as before).
    expect(bestTranscriptWindow(NARRATED_SHORT.map(({ words: _w, ...l }) => l))).toBeUndefined();
  });

  it('prefers dense, confident speech over a window with long pauses or unsure words', () => {
    const words = (from: number, n: number, step: number, confidence: number) =>
      Array.from({ length: n }, (_, i) => ({ word: 'w', startMs: from + i * step, endMs: from + i * step + 300, confidence }));
    const sparse = { startMs: 0, endMs: 10_000, words: words(0, 12, 900, 0.99) }; // 600 ms pauses
    const unsure = { startMs: 20_000, endMs: 30_000, words: words(20_000, 30, 320, 0.5) };
    const clear = { startMs: 40_000, endMs: 50_000, words: words(40_000, 30, 320, 0.98) };
    const w = bestTranscriptWindow([sparse, unsure, clear])!;
    expect(w.startMs).toBeGreaterThanOrEqual(40_000 - 200);
  });

  describe('end to end with a fake ffmpeg', () => {
    let tmp: string;
    let prep: ReferencePrep;
    let media: { referenceClip: ReturnType<typeof vi.fn> };

    beforeEach(async () => {
      tmp = await fsp.mkdtemp(path.join(os.tmpdir(), 'vd-source-'));
      await fsp.mkdir(path.join(tmp, 'p'), { recursive: true });
      await fsp.writeFile(path.join(tmp, 'p', 'original.wav'), tone(30_000));
      await fsp.writeFile(
        path.join(tmp, 'p', 'source.json'),
        JSON.stringify({ segments: [{ id: 'seg_0001', startMs: 2000, endMs: 6000 }, { id: 'seg_0002', startMs: 10_000, endMs: 13_000 }] }),
      );
      // Like ffmpeg here: the output is as long as the requested part of the input.
      media = {
        referenceClip: vi.fn(async (input: string, out: string, o: { startMs?: number; endMs?: number; maxMs?: number; sampleRate?: number }) => {
          const src = parseWavPcm16(await fsp.readFile(input));
          const total = Math.round((src.samples.length * 1000) / src.sampleRate);
          const start = o.startMs ?? 0;
          const ms = Math.max(0, Math.min(o.endMs ?? total, total, start + (o.maxMs ?? total)) - start);
          await fsp.writeFile(out, tone(ms, o.sampleRate ?? 48_000));
          return { audioPath: out, sampleRate: o.sampleRate ?? 48_000, channels: 1, durationMs: ms };
        }),
      };
      prep = new ReferencePrep({ workRoot: path.join(tmp, 'work'), media });
    });
    afterEach(async () => {
      await fsp.rm(tmp, { recursive: true, force: true });
    });

    const deps = () => deps0();
    const deps0 = () => ({
      projectAudio: async (id: string) =>
        id === PROJECT ? { audioPath: path.join(tmp, 'p', 'original.wav'), transcriptPath: path.join(tmp, 'p', 'source.json') } : undefined,
      media,
      prep,
      workRoot: path.join(tmp, 'work'),
    });

    it('analyses the chosen lines joined, remembering where they came from', async () => {
      const a = await analyzeProjectSource(deps(), PROJECT, POLICY, { segmentIds: ['seg_0002', 'seg_0001'] });
      expect(a.origin).toEqual({ projectId: PROJECT, segmentIds: ['seg_0002', 'seg_0001'] });
      // 4 s + 0.15 s pause + 3 s.
      expect(Math.abs(a.durationMs - 7150)).toBeLessThan(5);
      expect(media.referenceClip.mock.calls.slice(0, 2).map((c) => [c[2].startMs, c[2].endMs])).toEqual([
        [2000, 6000],
        [10_000, 13_000],
      ]);
      // The joining scratch is gone; only the analysis remains.
      expect((await fsp.readdir(path.join(tmp, 'work'))).every((n) => n.startsWith('va_'))).toBe(true);
    });

    it("takes the lines' voices without the music when separation is installed, and the lines as they are when not", async () => {
      const isolateVoices = vi.fn(async (_id: string, wav: string, workDir: string) => {
        await fsp.mkdir(workDir, { recursive: true });
        const out = path.join(workDir, 'vocals.wav');
        await fsp.writeFile(out, tone(5000)); // shorter than the 7.15 s of joined lines: proves it was used
        expect(path.basename(wav)).toBe('lines.wav');
        return out;
      });
      const a = await analyzeProjectSource({ ...deps(), isolateVoices }, PROJECT, POLICY, { segmentIds: ['seg_0001', 'seg_0002'] });
      expect(isolateVoices).toHaveBeenCalledWith(PROJECT, expect.any(String), expect.any(String), undefined);
      expect(a.voicesIsolated).toBe(true);
      expect(Math.abs(a.durationMs - 5000)).toBeLessThan(5);

      const notNow = await analyzeProjectSource({ ...deps(), isolateVoices: async () => undefined }, PROJECT, POLICY, {
        segmentIds: ['seg_0001', 'seg_0002'],
      });
      expect(notNow.voicesIsolated).toBeUndefined();
      expect(Math.abs(notNow.durationMs - 7150)).toBeLessThan(5);
    });

    it('uses the separated voices a render already made for the whole track', async () => {
      const vocals = path.join(tmp, 'p', 'vocals.wav');
      await fsp.writeFile(vocals, tone(12_000));
      const a = await analyzeProjectSource({ ...deps(), cachedVocals: async () => vocals }, PROJECT, POLICY);
      expect(a.voicesIsolated).toBe(true);
      expect(Math.abs(a.durationMs - 12_000)).toBeLessThan(5);
      const raw = await analyzeProjectSource({ ...deps(), cachedVocals: async () => undefined }, PROJECT, POLICY);
      expect(Math.abs(raw.durationMs - 30_000)).toBeLessThan(5);
    });

    it('with word timings, cuts the clearest 8-15 s of the track and separates only that', async () => {
      // A narrated short's transcript (word timings, one speaker) over the 30 s track.
      const lines = NARRATED_SHORT.slice(0, 9);
      await fsp.writeFile(path.join(tmp, 'p', 'source.json'), JSON.stringify({ segments: lines }));
      const window = bestTranscriptWindow(lines)!;
      const isolateVoices = vi.fn(async (_id: string, wav: string, workDir: string) => {
        await fsp.mkdir(workDir, { recursive: true });
        const out = path.join(workDir, 'vocals.wav');
        await fsp.copyFile(wav, out);
        expect(path.basename(wav)).toBe('window.wav');
        return out;
      });
      const a = await analyzeProjectSource({ ...deps(), isolateVoices }, PROJECT, POLICY);
      expect(media.referenceClip.mock.calls[0]![2]).toMatchObject({ startMs: window.startMs, endMs: window.endMs });
      expect(isolateVoices).toHaveBeenCalledTimes(1);
      expect(a.voicesIsolated).toBe(true);
      expect(Math.abs(a.durationMs - (window.endMs - window.startMs))).toBeLessThan(5);
      expect(a.origin).toEqual({ projectId: PROJECT });
      // The scratch is gone; only the analysis remains.
      expect((await fsp.readdir(path.join(tmp, 'work'))).every((n) => n.startsWith('va_'))).toBe(true);

      // Separated voices a render made: the window is cut from them, nothing separated again.
      const vocals = path.join(tmp, 'p', 'vocals.wav');
      await fsp.writeFile(vocals, tone(30_000));
      isolateVoices.mockClear();
      const b = await analyzeProjectSource({ ...deps(), isolateVoices, cachedVocals: async () => vocals }, PROJECT, POLICY);
      expect(media.referenceClip.mock.calls.some((c) => c[0] === vocals && c[2].startMs === window.startMs)).toBe(true);
      expect(isolateVoices).not.toHaveBeenCalled();
      expect(b.voicesIsolated).toBe(true);
    });

    it('analyses the whole track without lines, and says when audio is not ready', async () => {
      const a = await analyzeProjectSource(deps(), PROJECT, POLICY);
      expect(a.origin).toEqual({ projectId: PROJECT });
      await expect(analyzeProjectSource(deps(), `proj_${'e'.repeat(32)}`, POLICY)).rejects.toMatchObject({
        appError: { code: 'VOICE_REFERENCE_REJECTED' },
      });
      await expect(analyzeProjectSource(deps(), PROJECT, POLICY, { segmentIds: ['nope'] })).rejects.toThrow(/None of the chosen lines/);
    });

    it('never turns a project id that is not one into a path', async () => {
      const projectAudio = vi.fn(deps().projectAudio);
      for (const id of ['..\\..\\x', '../x', `proj_${'d'.repeat(32)}\\..`, 'proj_ABC']) {
        await expect(analyzeProjectSource({ ...deps(), projectAudio }, id, POLICY)).rejects.toMatchObject({
          appError: { code: 'VOICE_REFERENCE_REJECTED' },
        });
      }
      expect(projectAudio).not.toHaveBeenCalled();
    });

    it('keeps such a voice in its project, under the source-video declaration', async () => {
      const store = new VoiceProfileStore(path.join(tmp, 'config'), path.join(tmp, 'projects'));
      const registry = new ProviderRegistry();
      const service = new VoiceProfileService({ store, prep, registry: () => registry, projectExists: async () => true });
      registry.registerTts({
        id: 'vieneu-tts',
        displayName: 'VieNeu',
        isLocal: true,
        enroll: async (_r: string, out: string) => {
          await fsp.writeFile(out, 'npz');
          return { fingerprint: 'c'.repeat(64), engineVersion: '3.8.4' };
        },
        synthesizeSegments: async () => ({ segments: [] }),
      } as never);
      const a = await analyzeProjectSource(deps(), PROJECT, POLICY, { segmentIds: ['seg_0001'] });
      const consent = { accepted: true, statementVersion: CONSENT_VERSION, locale: 'vi' };
      await expect(
        service.create({ analysisId: a.analysisId, window: a.window, name: 'x', consent: { ...consent, relation: 'self' } }),
      ).rejects.toMatchObject({ appError: { code: 'VOICE_CONSENT_REQUIRED' } });
      await expect(
        service.create({
          analysisId: a.analysisId,
          window: a.window,
          name: 'x',
          consent: { ...consent, relation: 'source-video' },
          projectId: `proj_${'f'.repeat(32)}`,
        }),
      ).rejects.toMatchObject({ appError: { code: 'VOICE_REFERENCE_REJECTED' } });
      const p = await service.create({
        analysisId: a.analysisId,
        window: a.window,
        name: 'Người nói 1',
        consent: { ...consent, relation: 'source-video' },
      });
      expect(p.scope).toEqual({ kind: 'project', projectId: PROJECT });
      expect(p.source).toEqual({ kind: 'project-lines', segmentIds: ['seg_0001'] });
      expect(p.consent.relation).toBe('source-video');
    });

    describe('speakers', () => {
      const consent = { accepted: true, statementVersion: CONSENT_VERSION, locale: 'vi', relation: 'source-video' };

      function cloning() {
        const store = new VoiceProfileStore(path.join(tmp, 'config'), path.join(tmp, 'projects'));
        const registry = new ProviderRegistry();
        registry.registerTts({
          id: 'vieneu-tts',
          displayName: 'VieNeu',
          isLocal: true,
          enroll: async (_r: string, out: string) => {
            await fsp.writeFile(out, 'npz');
            return { fingerprint: 'c'.repeat(64), engineVersion: '3.8.4' };
          },
          synthesizeSegments: async () => ({ segments: [] }),
        } as never);
        return new VoiceProfileService({ store, prep, registry: () => registry, projectExists: async () => true });
      }

      beforeEach(async () => {
        // SPEAKER_00 says 8 s in two lines; SPEAKER_01 only 1.5 s.
        await fsp.writeFile(
          path.join(tmp, 'p', 'source.json'),
          JSON.stringify({
            segments: [
              { id: 'seg_0001', startMs: 2000, endMs: 6000, speakerId: 'SPEAKER_00' },
              { id: 'seg_0002', startMs: 10_000, endMs: 11_500, speakerId: 'SPEAKER_01' },
              { id: 'seg_0003', startMs: 14_000, endMs: 18_000, speakerId: 'SPEAKER_00' },
            ],
          }),
        );
      });

      it("makes a speaker's voice from their lines, and the voice remembers whose it is", async () => {
        const a = await analyzeProjectSource(deps(), PROJECT, POLICY, { speakerId: 'SPEAKER_00' });
        expect(a.origin).toEqual({ projectId: PROJECT, segmentIds: ['seg_0001', 'seg_0003'], speakerId: 'SPEAKER_00' });
        const p = await cloning().create({ analysisId: a.analysisId, window: a.window, name: 'Người nói 1', consent });
        expect(p.scope).toEqual({ kind: 'project', projectId: PROJECT, speakerId: 'SPEAKER_00' });
        expect(p.source).toEqual({ kind: 'project-speaker', segmentIds: ['seg_0001', 'seg_0003'] });
        await expect(analyzeProjectSource(deps(), PROJECT, POLICY, { speakerId: 'SPEAKER_09' })).rejects.toThrow(/no lines/);
        await expect(analyzeProjectSource(deps(), PROJECT, POLICY, { speakerId: '../x' })).rejects.toThrow(/Unknown speaker/);
      });

      it('makes a voice for every speaker who says enough, under one declaration, and assigns them', async () => {
        const assign = vi.fn(async () => undefined);
        const service = cloning();
        const result = await makeSpeakerVoices({ source: deps(), service, assign }, PROJECT, POLICY, {
          consent,
          names: { SPEAKER_00: 'Người nói 1' },
        });
        expect(result.made.map((m) => [m.speakerId, m.profile.name, m.profile.scope])).toEqual([
          ['SPEAKER_00', 'Người nói 1', { kind: 'project', projectId: PROJECT, speakerId: 'SPEAKER_00' }],
        ]);
        expect(result.skipped).toEqual([expect.objectContaining({ speakerId: 'SPEAKER_01', reason: 'too-short' })]);
        expect(assign).toHaveBeenCalledWith(PROJECT, [{ speakerId: 'SPEAKER_00', voiceId: result.made[0]!.profile.id }]);

        // No declaration, or the wrong one: nothing is analysed.
        for (const bad of [{}, { ...consent, relation: 'self' }, { ...consent, accepted: false }]) {
          await expect(makeSpeakerVoices({ source: deps(), service, assign }, PROJECT, POLICY, { consent: bad })).rejects.toMatchObject({
            appError: { code: 'VOICE_CONSENT_REQUIRED' },
          });
        }
        // Only the speakers asked for.
        const one = await makeSpeakerVoices({ source: deps(), service, assign }, PROJECT, POLICY, { consent, speakerIds: ['SPEAKER_01'] });
        expect(one.made).toEqual([]);
        expect(one.skipped.map((s) => s.speakerId)).toEqual(['SPEAKER_01']);
      });

      it('says so when the transcript has no speakers yet', async () => {
        await fsp.writeFile(path.join(tmp, 'p', 'source.json'), JSON.stringify({ segments: [{ id: 'seg_0001', startMs: 0, endMs: 5000 }] }));
        await expect(
          makeSpeakerVoices({ source: deps(), service: cloning(), assign: vi.fn() }, PROJECT, POLICY, { consent }),
        ).rejects.toThrow(/no speakers yet/);
      });
    });

    describe('the voice of the person in the video, inside a dub (voiceFromVideo.ts)', () => {
      const settings = (
        consent = sanitizeVoiceFromVideo({ consent: { relation: 'source-video', statementVersion: CONSENT_VERSION }, locale: 'vi' })!,
        targetLanguage = 'vi-VN',
      ) => ({ id: PROJECT, settings: { sourceLanguage: 'en', targetLanguage, voiceFromVideo: consent } }) as unknown as Project;

      function service(laneJob: ReturnType<typeof vi.fn>) {
        const store = new VoiceProfileStore(path.join(tmp, 'config'), path.join(tmp, 'projects'));
        const registry = new ProviderRegistry();
        for (const [id, engineVersion] of [
          ['vieneu-tts', '3.8.4'],
          ['kittentts', '2.0.0'],
        ] as const) {
          registry.registerTts({
            id,
            displayName: id,
            isLocal: true,
            enroll: async (_r: string, out: string) => {
              await fsp.writeFile(out, 'npz');
              return { fingerprint: 'c'.repeat(64), engineVersion };
            },
            synthesizeSegments: async () => ({ segments: [] }),
          } as never);
        }
        return {
          store,
          registry,
          service: new VoiceProfileService({ store, prep, registry: () => registry, projectExists: async () => true, laneJob: laneJob as never }),
        };
      }

      it('makes one voice of the whole track under the dub\'s own engine owner, and takes it again rather than making a second', async () => {
        const laneJob = vi.fn(async (_owner: string, fn: () => Promise<unknown>) => fn());
        const { store, service: svc } = service(laneJob);
        const deps = { source: deps0(), service: svc, list: (id: string) => store.list(id) };
        const made = await makeVoiceFromVideo(deps, settings());
        expect(made).toMatchObject({
          name: 'Giọng người trong video',
          engine: 'vieneu',
          scope: { kind: 'project', projectId: PROJECT },
          source: { kind: 'project-speaker' },
          referenceLanguage: 'en',
        });
        expect(made.consent.relation).toBe('source-video');
        // Never an owner of its own: the dub holds the lane, which would refuse it.
        expect(laneJob).not.toHaveBeenCalled();
        expect(voiceFromVideoProvider(made)).toBe('vieneu-tts');
        // A run that stopped before the project took it finds it again.
        const again = await makeVoiceFromVideo(deps, settings());
        expect(again.id).toBe(made.id);
        expect((await store.list(PROJECT)).filter((p) => p.scope.kind === 'project')).toHaveLength(1);
      });

      it('makes the voice with KittenTTS 2 for a dub language it speaks, never taking a VieNeu voice for it', async () => {
        const { store, service: svc } = service(vi.fn());
        const deps = { source: deps0(), service: svc, list: (id: string) => store.list(id) };
        const vieneuVoice = await makeVoiceFromVideo(deps, settings());
        const kitten = sanitizeVoiceFromVideo({
          consent: { relation: 'source-video', statementVersion: CONSENT_VERSION },
          locale: 'en',
          engine: 'kittentts',
        })!;
        const made = await makeVoiceFromVideo(deps, settings(kitten, 'ja-JP'));
        expect(made.id).not.toBe(vieneuVoice.id);
        expect(made).toMatchObject({ name: 'Voice from the video', engine: 'kittentts', referenceLanguage: 'en' });
        expect(voiceFromVideoProvider(made)).toBe('kittentts');
        // A Vietnamese dub cannot be spoken by KittenTTS 2: refused, with the reason.
        await expect(makeVoiceFromVideo(deps, settings(kitten, 'vi-VN'))).rejects.toMatchObject({
          appError: { code: 'VOICE_ENGINE_CANNOT_CLONE' },
        });
      });

      function m5Service() {
        const base = service(vi.fn(async (_owner: string, fn: () => Promise<unknown>) => fn()));
        const transcribe = vi.fn(async ({ audioPath }: { audioPath: string }) => {
          expect(parseWavPcm16(await fsp.readFile(audioPath)).samples.length).toBeGreaterThan(0);
          return { segments: [{ sourceText: 'words from the final cut' }] };
        });
        const enroll = vi.fn(async (_reference: string, out: string, _opts: { referenceText?: string }) => {
          await fsp.writeFile(out, 'm5 enrollment');
          return { fingerprint: 'c'.repeat(64), engineVersion: 'test' };
        });
        base.registry.registerStt({ id: 'faster-whisper', isLocal: true, transcribe } as never);
        base.registry.registerTts({ id: 'm5tts', isLocal: true, enroll, synthesizeSegments: async () => ({ segments: [] }) } as never);
        return { ...base, transcribe, enroll };
      }

      it('transcribes the final M5 WAV when a mid-video sample has clip-relative offsets', async () => {
        const { store, service: svc, transcribe, enroll } = m5Service();
        await fsp.writeFile(path.join(tmp, 'p', 'original.wav'), tone(60_000));
        const words = Array.from({ length: 20 }, (_, i) => ({
          word: 'word', startMs: 45_000 + i * 500, endMs: 45_500 + i * 500, confidence: 1,
        }));
        await fsp.writeFile(path.join(tmp, 'p', 'source.json'), JSON.stringify({ segments: [
          { id: 'seg_0001', startMs: 2000, endMs: 6000, sourceText: 'unrelated opening sentence' },
          { id: 'seg_0002', startMs: 45_000, endMs: 55_000, sourceText: 'entire uncut line', words },
        ] }));
        const project = settings({ ...settings().settings.voiceFromVideo!, engine: 'm5tts' }, 'ja');
        const deps = { source: deps0(), service: svc, list: (id: string) => store.list(id) };
        const made = await makeVoiceFromVideo(deps, project);
        expect(media.referenceClip).toHaveBeenCalledWith(
          path.join(tmp, 'p', 'original.wav'), expect.any(String), expect.objectContaining({ startMs: 44_800 }), undefined,
        );
        const wav = store.fileOf(made.id, 'reference.wav');
        expect(transcribe).toHaveBeenCalledTimes(1);
        expect(transcribe).toHaveBeenCalledWith(expect.objectContaining({ audioPath: wav, language: 'en' }), undefined);
        expect(enroll).toHaveBeenCalledWith(wav, expect.any(String), expect.objectContaining({ referenceText: 'words from the final cut' }), undefined);
        expect((await store.require(made.id)).reference).toMatchObject({ transcript: 'words from the final cut', transcriptBy: 'stt' });

        // Simulate a profile created before this fix; creating a new voice must not rewrite the old one.
        const legacy = await store.require(made.id);
        delete legacy.reference!.transcript;
        delete legacy.reference!.transcriptBy;
        await store.save(legacy);
        const before = await fsp.readFile(store.fileOf(legacy.id, 'profile.json'));
        const fresh = await makeVoiceFromVideo(deps, project);
        expect(fresh.id).not.toBe(legacy.id);
        expect(await fsp.readFile(store.fileOf(legacy.id, 'profile.json'))).toEqual(before);
        expect(voiceFromVideoPending({ settings: { ...project.settings, ttsVoiceId: legacy.id } })).toBe(false);
        expect((await makeVoiceFromVideo(deps, project)).id).toBe(fresh.id);
        expect(transcribe).toHaveBeenCalledTimes(2);
      });

      it('uses a manual M5 reference transcript without STT and records its provenance', async () => {
        const { store, service: svc, transcribe, enroll } = m5Service();
        const sample = await analyzeProjectSource(deps0(), PROJECT, POLICY);
        const made = await svc.create({
          name: 'Manual', engine: 'm5tts', analysisId: sample.analysisId, window: sample.window,
          projectId: PROJECT, referenceText: '  hand-checked words  ',
          consent: { relation: 'source-video', statementVersion: CONSENT_VERSION, locale: 'en', accepted: true },
        });
        expect(transcribe).not.toHaveBeenCalled();
        expect(enroll.mock.calls[0]?.[2].referenceText).toBe('hand-checked words');
        expect((await store.require(made.id)).reference).toMatchObject({ transcript: 'hand-checked words', transcriptBy: 'user' });
      });

      it('picks the engine chosen in New project, else the first that speaks the dub language', () => {
        const consent = settings().settings.voiceFromVideo!;
        expect(voiceFromVideoEngine({ targetLanguage: 'vi-VN', voiceFromVideo: consent })).toBe('vieneu');
        expect(voiceFromVideoEngine({ targetLanguage: 'ko-KR', voiceFromVideo: consent })).toBe('m5tts');
        expect(voiceFromVideoEngine({ targetLanguage: 'en', voiceFromVideo: consent })).toBe('m5tts');
        expect(voiceFromVideoEngine({ targetLanguage: 'es', voiceFromVideo: consent })).toBe('kittentts');
        expect(voiceFromVideoEngine({ targetLanguage: 'th', voiceFromVideo: consent })).toBe('vieneu');
        expect(voiceFromVideoEngine({ targetLanguage: 'vi', voiceFromVideo: { ...consent, engine: 'kittentts' } })).toBe('kittentts');
        expect(voiceFromVideoEngine({ targetLanguage: 'ko', voiceFromVideo: { ...consent, engine: 'm5tts' } })).toBe('m5tts');
        const kept = sanitizeVoiceFromVideo({ consent: { relation: 'source-video', statementVersion: CONSENT_VERSION }, engine: 'kittentts' });
        expect(kept?.engine).toBe('kittentts');
        const keptM5 = sanitizeVoiceFromVideo({ consent: { relation: 'source-video', statementVersion: CONSENT_VERSION }, engine: 'm5tts' });
        expect(keptM5?.engine).toBe('m5tts');
        const dropped = sanitizeVoiceFromVideo({ consent: { relation: 'source-video', statementVersion: CONSENT_VERSION }, engine: 'kokoro' });
        expect(dropped).not.toHaveProperty('engine');
      });

      it('refuses a video with too little clear speech', async () => {
        await fsp.writeFile(path.join(tmp, 'p', 'original.wav'), tone(1500));
        const { store, service: svc } = service(vi.fn());
        await expect(makeVoiceFromVideo({ source: deps0(), service: svc, list: (id) => store.list(id) }, settings())).rejects.toMatchObject({
          appError: { code: 'VOICE_REFERENCE_REJECTED' },
        });
        expect(await store.list(PROJECT)).toEqual([]);
      });

      it('is pending only while it has not been made and the project voice is not one of the user\'s', () => {
        const vfv = settings().settings.voiceFromVideo!;
        expect(voiceFromVideoPending({ settings: { voiceFromVideo: vfv } } as never)).toBe(true);
        expect(voiceFromVideoPending({ settings: { voiceFromVideo: { ...vfv, profileId: 'vp_x.1' } } } as never)).toBe(false);
        expect(voiceFromVideoPending({ settings: { voiceFromVideo: vfv, ttsVoiceId: 'vp_lib.1' } } as never)).toBe(false);
        expect(voiceFromVideoPending({ settings: {} } as never)).toBe(false);
        expect(sanitizeVoiceFromVideo(undefined)).toBeUndefined();
        expect(sanitizeVoiceFromVideo(false)).toBeUndefined();
        expect(() => sanitizeVoiceFromVideo({ locale: 'vi' })).toThrow(/Confirm/);
      });
    });

    it('over HTTP: the analysis decides the source, whatever the client claims', async () => {
      const store = new VoiceProfileStore(path.join(tmp, 'config'), path.join(tmp, 'projects'));
      const registry = new ProviderRegistry();
      registry.registerTts({
        id: 'vieneu-tts',
        displayName: 'VieNeu',
        isLocal: true,
        enroll: async (_r: string, out: string) => {
          await fsp.writeFile(out, 'npz');
          return { fingerprint: 'c'.repeat(64), engineVersion: '3.8.4' };
        },
        synthesizeSegments: async () => ({ segments: [] }),
      } as never);
      const service = new VoiceProfileService({ store, prep, registry: () => registry, projectExists: async () => true });
      const sendError = (reply: FastifyReply, err: unknown) => {
        const { status, body } = toHttpError(err);
        return reply.status(status).send(body);
      };
      const app = Fastify();
      registerProfileRoutes(app, { store, service, prep, source: deps(), sendError });
      await app.ready();

      const res = await app.inject({
        method: 'POST',
        url: `/projects/${PROJECT}/voices/analyze`,
        payload: { segmentIds: ['seg_0002', 42, 'seg_0001'], engine: 'vieneu' },
      });
      expect(res.statusCode).toBe(200);
      const a = res.json<{ analysisId: string; window: { startMs: number; endMs: number }; origin: unknown }>();
      expect(a.origin).toEqual({ projectId: PROJECT, segmentIds: ['seg_0002', 'seg_0001'] });

      const made = await app.inject({
        method: 'POST',
        url: '/voice-profiles',
        payload: {
          analysisId: a.analysisId,
          window: a.window,
          name: 'Speaker',
          source: { kind: 'file', fileName: 'mine.wav' },
          consent: { accepted: true, statementVersion: CONSENT_VERSION, locale: 'en', relation: 'source-video' },
        },
      });
      expect(made.statusCode).toBe(201);
      expect(made.json()).toMatchObject({
        scope: { kind: 'project', projectId: PROJECT },
        source: { kind: 'project-lines', segmentIds: ['seg_0002', 'seg_0001'] },
      });

      const bare = Fastify();
      registerProfileRoutes(bare, { store, service, prep, sendError });
      await bare.ready();
      expect((await bare.inject({ method: 'POST', url: `/projects/${PROJECT}/voices/analyze`, payload: {} })).statusCode).toBe(404);
    });
  });
});
