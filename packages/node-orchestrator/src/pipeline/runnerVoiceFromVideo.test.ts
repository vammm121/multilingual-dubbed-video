/**
 * The voice of the person in the video, made inside the dub before the lines
 * are translated (settings.voiceFromVideo; voices/voiceFromVideo.ts).
 */
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  AppErrorException,
  type Project,
  type ProjectSettings,
  type TtsInput,
  type TtsProvider,
  type TtsResult,
  type VoiceProfile,
} from '@videodubber/shared';
import { PipelineRunner } from './runner.js';
import { FileVoiceRateBook, voiceRateKey } from '../providers/translation/speechFit.js';
import { ProjectStore } from '../workspace/projectStore.js';
import { EventBusRegistry } from '../events.js';
import { ProjectLogger } from '../logging.js';
import { CONSENT_VERSION } from '../voices/consent.js';
import {
  FakeMediaService,
  FakeSttProvider,
  FakeTranslationProvider,
  createProjectInput,
  defaultSettings,
  fakeMediaInfo,
  fakeRegistry,
  makeSegments,
  writeDummyVideo,
} from '../test/fixtures.js';

let tmp: string;
let store: ProjectStore;
let buses: EventBusRegistry;

beforeEach(async () => {
  tmp = await fsp.mkdtemp(path.join(os.tmpdir(), 'vd-voice-from-video-'));
  store = new ProjectStore(path.join(tmp, 'projects'));
  buses = new EventBusRegistry();
});

afterEach(async () => {
  await fsp.rm(tmp, { recursive: true, force: true });
});

/** The declaration as New project sends it (the server writes its own record). */
const TICKED = {
  consent: {
    relation: 'source-video',
    statementVersion: CONSENT_VERSION,
    statementText: 'whatever the client says',
    acceptedAt: '2000-01-01T00:00:00.000Z',
    method: 'declaration',
  },
  locale: 'vi',
} as unknown as NonNullable<ProjectSettings['voiceFromVideo']>;

/** A TTS engine that speaks 300 ms a syllable and says which voice spoke what. */
function tts(id: string, events: string[]): TtsProvider {
  return {
    id,
    displayName: id,
    isLocal: true,
    async synthesizeSegments(input: TtsInput): Promise<TtsResult> {
      events.push(`tts:${id}:${input.voiceId ?? '-'}:${input.segments.map((s) => s.id).join(',')}`);
      const segments = await Promise.all(
        input.segments.map(async (s, i) => {
          const num = Number.parseInt(s.id.replace(/\D/g, ''), 10) || i + 1;
          const audioPath = path.join(input.outputDir, `segment_${String(num).padStart(4, '0')}.wav`);
          const durationMs = s.text.trim().split(/\s+/).length * 300;
          await fsp.mkdir(input.outputDir, { recursive: true });
          await fsp.writeFile(audioPath, String(durationMs), 'utf8');
          return { segmentId: s.id, text: s.text, audioPath, durationMs, startMs: s.startMs, endMs: s.endMs, speedRatio: 1 };
        }),
      );
      return { segments };
    },
  };
}

function profileFor(projectId: string, engine: VoiceProfile['engine'] = 'vieneu'): VoiceProfile {
  return {
    id: `vp_${projectId}.0a1b2c3d`,
    name: 'Giọng người trong video',
    engine,
    scope: { kind: 'project', projectId },
    source: { kind: 'project-speaker' },
  } as unknown as VoiceProfile;
}

interface Built {
  project: Project;
  run: (opts?: { retryFromStep?: 'translation'; signal?: AbortSignal }) => Promise<void>;
  events: string[];
  book: FileVoiceRateBook;
}

async function build(
  settings: Partial<ProjectSettings>,
  clone: ((project: Project, signal: AbortSignal) => Promise<VoiceProfile>) | undefined,
): Promise<Built> {
  const video = await writeDummyVideo(tmp);
  const project = await store.createProject(createProjectInput(video, { settings: defaultSettings({ autoFitOverflow: false, ...settings }) }));
  const paths = store.paths(project.id);
  const events: string[] = [];
  const registry = fakeRegistry(new FakeSttProvider(makeSegments([[0, 3000, 'Hello there']])), new FakeTranslationProvider(), tts('piper-local', events));
  registry.registerTts(tts('vieneu-tts', events) as never);
  registry.registerTts(tts('kittentts', events) as never);
  const book = new FileVoiceRateBook(path.join(tmp, 'voice_rates.json'));
  const bus = buses.get(project.id);
  const run = async (opts: { retryFromStep?: 'translation'; signal?: AbortSignal } = {}): Promise<void> => {
    await new PipelineRunner({
      store,
      media: new FakeMediaService({ mediaInfo: fakeMediaInfo(10_000), clipEdges: { leadMs: 0, tailMs: 0 } }),
      registry,
      bus,
      logger: new ProjectLogger(paths.pipelineLog, bus),
      voiceRates: book,
      ...(clone
        ? {
            voiceFromVideo: async (p: Project, signal: AbortSignal) => {
              events.push('clone');
              return clone(p, signal);
            },
          }
        : {}),
    }).run(await store.getProject(project.id), {
      signal: opts.signal ?? new AbortController().signal,
      ...(opts.retryFromStep ? { retryFromStep: opts.retryFromStep } : {}),
    });
  };
  return { project, run, events, book };
}

describe('the voice of the person in the video (settings.voiceFromVideo)', () => {
  it('is made after speech-to-text and before the voice is calibrated and the lines translated, then dubs the video', async () => {
    const b = await build({ voiceFromVideo: TICKED }, async (p) => profileFor(p.id));
    await b.run();
    const vp = profileFor(b.project.id).id;
    // Made first, then the calibration lines read in the new voice, then the dub's lines.
    const clone = b.events.indexOf('clone');
    const calibration = b.events.findIndex((e) => e.startsWith(`tts:vieneu-tts:${vp}:seg_9001`));
    const dub = b.events.findIndex((e) => e.startsWith(`tts:vieneu-tts:${vp}:seg_0001`));
    expect(clone).toBeGreaterThan(-1);
    expect(calibration).toBeGreaterThan(clone);
    expect(dub).toBeGreaterThan(calibration);
    // The stock voice never spoke.
    expect(b.events.some((e) => e.startsWith('tts:piper-local'))).toBe(false);
    // The pace is the clone's, kept under its own key.
    expect((await b.book.calibration(voiceRateKey('vieneu-tts', vp, 'vi-VN')))?.perSecond).toBeCloseTo(3.33, 2);
    // The project holds it, and the setting says it was made.
    const saved = await store.getProject(b.project.id);
    expect(saved.settings.ttsProviderId).toBe('vieneu-tts');
    expect(saved.settings.ttsVoiceId).toBe(vp);
    expect(saved.settings.voiceFromVideo?.profileId).toBe(vp);
    // The declaration kept is the server's own record, not the client's.
    expect(saved.settings.voiceFromVideo?.consent.statementText).toMatch(/^Tôi có quyền sử dụng giọng nói trong video này/);
    expect(saved.settings.voiceFromVideo?.consent.acceptedAt).not.toBe('2000-01-01T00:00:00.000Z');
    expect((await store.getPipeline(b.project.id)).status).toBe('completed');
  });

  it('is made once: a re-dub from translation keeps the voice made', async () => {
    const b = await build({ voiceFromVideo: TICKED }, async (p) => profileFor(p.id));
    await b.run();
    await b.run({ retryFromStep: 'translation' });
    expect(b.events.filter((e) => e === 'clone')).toHaveLength(1);
  });

  it('calibrates the selected KittenTTS clone in Korean before dubbing', async () => {
    const b = await build({ targetLanguage: 'ko-KR', voiceFromVideo: { ...TICKED, engine: 'kittentts' } }, async (p) => {
      expect(p.settings.voiceFromVideo?.engine).toBe('kittentts');
      return profileFor(p.id, 'kittentts');
    });
    await b.run();
    const voiceId = profileFor(b.project.id).id;
    const clone = b.events.indexOf('clone');
    const calibration = b.events.findIndex((e) => e.startsWith(`tts:kittentts:${voiceId}:seg_9001`));
    const dub = b.events.findIndex((e) => e.startsWith(`tts:kittentts:${voiceId}:seg_0001`));
    expect(clone).toBeGreaterThanOrEqual(0);
    expect(calibration).toBeGreaterThan(clone);
    expect(dub).toBeGreaterThan(calibration);
    expect(await b.book.calibration(voiceRateKey('kittentts', voiceId, 'ko-KR'))).toBeDefined();
    expect((await store.getProject(b.project.id)).settings.ttsProviderId).toBe('kittentts');
  });

  it('a voice that cannot be made is a warning, and the voice chosen in New project dubs it', async () => {
    const b = await build({ voiceFromVideo: TICKED, ttsVoiceId: 'vi_VN-vais1000-medium' }, async () => {
      throw new AppErrorException('VOICE_REFERENCE_REJECTED', 'The video has 1.2 s of clear speech');
    });
    await b.run();
    const pipeline = await store.getPipeline(b.project.id);
    expect(pipeline.status).toBe('completed');
    const warning = (pipeline.warnings ?? []).find((w) => w.code === 'voice-from-video-failed');
    expect(warning).toMatchObject({ step: 'translation', key: 'warning.voice-from-video-failed' });
    expect(warning?.params?.['reason']).toMatch(/1\.2 s of clear speech/);
    expect(b.events.some((e) => e.startsWith('tts:piper-local:vi_VN-vais1000-medium:seg_0001'))).toBe(true);
    const saved = await store.getProject(b.project.id);
    expect(saved.settings.ttsProviderId).toBe('piper-local');
    expect(saved.settings.voiceFromVideo?.profileId).toBeUndefined();
  });

  it('without the setting nothing is made', async () => {
    const b = await build({}, async (p) => profileFor(p.id));
    await b.run();
    expect(b.events).not.toContain('clone');
  });

  it('leaves a voice of the user\'s own alone', async () => {
    const b = await build({ voiceFromVideo: TICKED, ttsProviderId: 'vieneu-tts', ttsVoiceId: 'vp_lib.11112222' }, async (p) => profileFor(p.id));
    await b.run();
    expect(b.events).not.toContain('clone');
  });

  it('a cancel while it is made pauses the dub, it does not fail it', async () => {
    const controller = new AbortController();
    const b = await build({ voiceFromVideo: TICKED }, async () => {
      controller.abort();
      throw new AppErrorException('CANCELLED', 'cancelled');
    });
    await b.run({ signal: controller.signal });
    const pipeline = await store.getPipeline(b.project.id);
    expect(pipeline.status).toBe('paused');
    expect((pipeline.warnings ?? []).some((w) => w.code === 'voice-from-video-failed')).toBe(false);
  });
});

describe('the declaration, when the project is made', () => {
  it('is required: a voice from the video without the source-video declaration is refused', async () => {
    const video = await writeDummyVideo(tmp);
    const bad = { ...TICKED, consent: { ...TICKED.consent, relation: 'self' } } as typeof TICKED;
    await expect(store.createProject(createProjectInput(video, { settings: defaultSettings({ voiceFromVideo: bad }) }))).rejects.toMatchObject({
      appError: { code: 'VOICE_CONSENT_REQUIRED' },
    });
  });

  it('is asked again when its statement changed', async () => {
    const video = await writeDummyVideo(tmp);
    const old = { ...TICKED, consent: { ...TICKED.consent, statementVersion: '2020-01-01' } } as typeof TICKED;
    await expect(store.createProject(createProjectInput(video, { settings: defaultSettings({ voiceFromVideo: old }) }))).rejects.toMatchObject({
      appError: { code: 'VOICE_CONSENT_REQUIRED' },
    });
  });

  it('a voice id the client sends is dropped: only a run sets it', async () => {
    const video = await writeDummyVideo(tmp);
    const project = await store.createProject(
      createProjectInput(video, { settings: defaultSettings({ voiceFromVideo: { ...TICKED, profileId: 'vp_x.12345678' } }) }),
    );
    expect(project.settings.voiceFromVideo?.profileId).toBeUndefined();
    expect(project.settings.voiceFromVideo?.locale).toBe('vi');
  });
});
