/**
 * Dub with the voice of the person in the video from the first run
 * (ProjectSettings.voiceFromVideo).
 *
 * Before, a voice of the video's speaker could only be made once a dub had
 * reached speech-to-text: the user dubbed the whole video with a stock voice,
 * made the voice in the editor ("Copy the speaker's voice…"), then translated
 * and voiced it all again, sized for the new voice's pace. Chosen in New
 * project instead, the voice is made inside the dub, right after
 * speech-to-text and before the lines are translated: the voice's pace is
 * then measured (runner.calibrateVoiceRate) and the lines are written for it
 * in that same run.
 *
 * The voice is made exactly as the editor makes it from the whole track
 * (sourceVoices.analyzeProjectSource: the clearest 8-15 s of speech, its
 * music separated when separation is installed), under the source-video
 * declaration the user accepted in New project, and stays in the project.
 * One voice for the whole video.
 */
import {
  AppErrorException,
  isVoiceProfileId,
  VOICE_ENGINE_PROVIDER,
  type Project,
  type VoiceFromVideo,
  type VoiceProfile,
} from '@videodubber/shared';
import { acceptConsent, type ConsentLocale } from './consent.js';
import type { VoiceProfileService } from './profileService.js';
import { analyzeProjectSource, type SourceVoiceDeps } from './sourceVoices.js';
import { voiceEngineInfo } from './voiceCatalog.js';

/** The engine that makes it (VieNeu-TTS 3.8: the one that clones). */
export const VOICE_FROM_VIDEO_ENGINE = 'vieneu' as const;

/** The voice's name in the project, in the language the declaration was shown in. */
export const VOICE_FROM_VIDEO_NAME: Readonly<Record<ConsentLocale, string>> = {
  vi: 'Giọng người trong video',
  en: 'Voice from the video',
};

/**
 * The setting as New project sends it, checked: the declaration must be the
 * source-video one, in its current version, or the project is not made
 * (VOICE_CONSENT_REQUIRED: the user reads it again). The record kept is the
 * server's own (statement text, time), never the client's; a voice id the
 * client sends is dropped (only a run sets it). Absent/false: undefined.
 */
export function sanitizeVoiceFromVideo(raw: unknown, now = new Date()): VoiceFromVideo | undefined {
  if (raw === undefined || raw === null || raw === false) return undefined;
  const r = (typeof raw === 'object' ? raw : {}) as Partial<VoiceFromVideo>;
  const locale: ConsentLocale = r.locale === 'en' ? 'en' : 'vi';
  if (r.consent?.relation !== 'source-video') {
    throw new AppErrorException('VOICE_CONSENT_REQUIRED', 'Confirm that you may use the voices in this video.');
  }
  const consent = acceptConsent(
    { relation: 'source-video', statementVersion: r.consent.statementVersion, locale, accepted: true },
    'project',
    now,
  );
  return { consent, locale };
}

/**
 * What the run does: nothing when the setting is off, when the voice was made
 * already (`profileId`: a resume or a re-dub never makes a second), or when
 * the project voice already is one of the user's voices (they chose it).
 */
export function voiceFromVideoPending(project: Pick<Project, 'settings'>): boolean {
  const vfv = project.settings.voiceFromVideo;
  if (!vfv || vfv.profileId) return false;
  return !isVoiceProfileId(project.settings.ttsVoiceId);
}

/**
 * The project's own voice of its whole track, when it has one: made by an
 * earlier run that stopped before the project took it, or by the user in the
 * editor. Used rather than made again.
 */
export function wholeTrackVoice(profiles: readonly VoiceProfile[], projectId: string): VoiceProfile | undefined {
  return profiles.find(
    (p) =>
      p.scope.kind === 'project' &&
      p.scope.projectId === projectId &&
      !p.scope.speakerId &&
      p.source.kind === 'project-speaker' &&
      !(p.source.segmentIds?.length) &&
      p.enrollments[p.engine] !== undefined,
  );
}

export interface VoiceFromVideoDeps {
  source: SourceVoiceDeps;
  service: VoiceProfileService;
  /** The project's voices (VoiceProfileStore.list). */
  list: (projectId: string) => Promise<VoiceProfile[]>;
}

/**
 * Make the voice of the person in the video (or take the one made already),
 * inside the dub's run. Throws what stops it (too little speech, the engine
 * missing or failing, a declaration out of date); the runner warns and dubs
 * with the voice chosen in New project.
 */
export async function makeVoiceFromVideo(deps: VoiceFromVideoDeps, project: Project, signal?: AbortSignal): Promise<VoiceProfile> {
  const vfv = project.settings.voiceFromVideo;
  if (!vfv) throw new AppErrorException('VOICE_CONSENT_REQUIRED', 'This project does not use the voice from its video.');
  const made = wholeTrackVoice(await deps.list(project.id), project.id);
  if (made) return made;
  const policy = voiceEngineInfo(VOICE_FROM_VIDEO_ENGINE)!.reference!;
  const analysis = await analyzeProjectSource(deps.source, project.id, policy, {}, signal);
  if (analysis.checks.warnings.includes('too-short')) {
    throw new AppErrorException(
      'VOICE_REFERENCE_REJECTED',
      `The video has ${(analysis.checks.speechMs / 1000).toFixed(1)} s of clear speech where the voice was looked for; it needs at least ${policy.minSpeechMs / 1000} s.`,
    );
  }
  return deps.service.create(
    {
      analysisId: analysis.analysisId,
      window: analysis.window,
      name: VOICE_FROM_VIDEO_NAME[vfv.locale],
      engine: VOICE_FROM_VIDEO_ENGINE,
      projectId: project.id,
      consent: { relation: 'source-video', statementVersion: vfv.consent.statementVersion, locale: vfv.locale, accepted: true },
      keepRecording: true,
      denoise: true,
      referenceLanguage: project.settings.sourceLanguage,
    },
    signal,
    { inRun: true },
  );
}

/** The provider that speaks a voice made here. */
export function voiceFromVideoProvider(profile: Pick<VoiceProfile, 'engine'>): string {
  return VOICE_ENGINE_PROVIDER[profile.engine] ?? VOICE_ENGINE_PROVIDER[VOICE_FROM_VIDEO_ENGINE];
}
