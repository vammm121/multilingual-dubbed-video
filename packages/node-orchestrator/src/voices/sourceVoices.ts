/**
 * Voices from a project's own video ("keep the original speaker's voice").
 *
 * The reference comes from the project's extracted audio: either the whole
 * track (a one-speaker video: narration, a lecture, a vlog; the usual window
 * choice finds its cleanest 8 s), or the lines the user picked in the editor,
 * joined with a short pause, which is how a video with several speakers gets
 * one voice per speaker. Everything after that is the cloning flow: checks,
 * the source-video declaration, enrollment. Such voices stay in the project
 * (deleted with it, never exported).
 *
 * Pure helpers first; the I/O function at the end.
 */
import crypto from 'node:crypto';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { AppErrorException, isSpeakerId, type TranscriptSegment, type VoiceReferencePolicy } from '@videodubber/shared';
import type { PipelineMediaService } from '../media.js';
import { isProjectId } from './profileStore.js';
import { parseWavPcm16, type PcmMono, type TimeRange } from './referenceAnalysis.js';
import type { ReferenceAnalysis, ReferencePrep } from './referencePrep.js';

/** At most this much of the chosen lines is used (a reference needs seconds). */
export const SOURCE_LINES_MAX_MS = 60_000;
/** Silence put between joined lines. */
const JOIN_GAP_MS = 150;

/**
 * The time ranges of the chosen lines: sorted, touching ones merged, and cut
 * off once the total reaches `maxMs`. Lines that are not in the transcript
 * are ignored. Pure.
 */
export function pickLineRanges(
  segments: readonly Pick<TranscriptSegment, 'id' | 'startMs' | 'endMs'>[],
  ids: readonly string[],
  maxMs = SOURCE_LINES_MAX_MS,
): TimeRange[] {
  const wanted = new Set(ids);
  const ranges = segments
    .filter((s) => wanted.has(s.id) && s.endMs > s.startMs)
    .map((s) => ({ startMs: Math.max(0, Math.round(s.startMs)), endMs: Math.round(s.endMs) }))
    .sort((a, b) => a.startMs - b.startMs);
  const merged: TimeRange[] = [];
  for (const r of ranges) {
    const last = merged.at(-1);
    if (last && r.startMs <= last.endMs + 200) last.endMs = Math.max(last.endMs, r.endMs);
    else merged.push({ ...r });
  }
  const out: TimeRange[] = [];
  let total = 0;
  for (const r of merged) {
    if (total >= maxMs) break;
    const take = Math.min(r.endMs - r.startMs, maxMs - total);
    out.push({ startMs: r.startMs, endMs: r.startMs + take });
    total += take;
  }
  return out;
}

/** Lines that overlap another speaker's by more than this are crosstalk. */
const CROSSTALK_MS = 100;

/**
 * The best material for one speaker's voice: their longest lines first (long
 * lines are continuous speech, short ones are often interjections), never a
 * line spoken over someone else's, up to `maxMs`, returned in time order with
 * the line ids used. Lines overlapping another speaker are used only when the
 * speaker has nothing else. Pure.
 */
export function speakerLineRanges(
  segments: readonly Pick<TranscriptSegment, 'id' | 'startMs' | 'endMs' | 'speakerId'>[],
  speakerId: string,
  maxMs = SOURCE_LINES_MAX_MS,
): { ranges: TimeRange[]; segmentIds: string[] } {
  const own = segments.filter((s) => s.speakerId === speakerId && s.endMs > s.startMs);
  const others = segments.filter((s) => s.speakerId !== speakerId && s.endMs > s.startMs);
  const clean = own.filter(
    (s) => !others.some((o) => Math.min(s.endMs, o.endMs) - Math.max(s.startMs, o.startMs) > CROSSTALK_MS),
  );
  const pool = (clean.length > 0 ? clean : own).slice().sort((a, b) => b.endMs - b.startMs - (a.endMs - a.startMs));
  const chosen: typeof pool = [];
  let total = 0;
  for (const s of pool) {
    if (total >= maxMs) break;
    chosen.push(s);
    total += s.endMs - s.startMs;
  }
  chosen.sort((a, b) => a.startMs - b.startMs);
  const ranges = pickLineRanges(chosen, chosen.map((s) => s.id), maxMs);
  // The cap trims in time order: list only the lines that are still in.
  const used = chosen.filter((s) => ranges.some((r) => r.startMs < s.endMs && s.startMs < r.endMs));
  return { ranges, segmentIds: used.map((s) => s.id) };
}

/** The window a whole-track voice is cut from: at least this much speech... */
export const TRANSCRIPT_WINDOW_MIN_MS = 8_000;
/** ...and at most this long (VieNeu uses ~10 s; a little more lets prep choose). */
export const TRANSCRIPT_WINDOW_MAX_MS = 15_000;
/** Silence left around the chosen words, so the first and last are whole. */
const WINDOW_PAD_MS = 200;
/** A pause between words longer than this counts against a window. */
const WINDOW_PAUSE_MS = 600;

type TimedLine = Pick<TranscriptSegment, 'startMs' | 'endMs' | 'speakerId' | 'words'>;

/**
 * The clearest 8-15 s of one speaker in a transcript with word timings:
 * consecutive words of ONE speaker (a window never spans a speaker change),
 * scored by how much of it is speech, how sure the recognizer was of its
 * words, and how few long pauses it holds. Returned padded by WINDOW_PAD_MS;
 * undefined when no window of at least TRANSCRIPT_WINDOW_MIN_MS exists.
 *
 * Why. The whole-track voice used to be analysed from the first ten minutes
 * of the MIX, the window chosen by loudness alone — on a narrated short with
 * music under every word (2026-12-07) that is the music's window as much as
 * the voice's. The recognizer already knows where the clearest speech is.
 * Pure.
 */
export function bestTranscriptWindow(
  lines: readonly TimedLine[],
  opts: { minMs?: number; maxMs?: number } = {},
): TimeRange | undefined {
  const minMs = opts.minMs ?? TRANSCRIPT_WINDOW_MIN_MS;
  const maxMs = opts.maxMs ?? TRANSCRIPT_WINDOW_MAX_MS;
  type W = { startMs: number; endMs: number; confidence: number; speaker: string };
  const words: W[] = lines
    .flatMap((l) =>
      (l.words ?? []).map((w) => ({
        startMs: w.startMs,
        endMs: w.endMs,
        confidence: typeof w.confidence === 'number' ? w.confidence : 0.8,
        speaker: l.speakerId ?? '',
      })),
    )
    .filter((w) => Number.isFinite(w.startMs) && w.endMs > w.startMs)
    .sort((a, b) => a.startMs - b.startMs);
  let best: { range: TimeRange; score: number } | undefined;
  for (let i = 0; i < words.length; i++) {
    let speech = 0;
    let conf = 0;
    let pauses = 0;
    for (let j = i; j < words.length; j++) {
      const w = words[j]!;
      if (w.speaker !== words[i]!.speaker) break;
      const span = w.endMs - words[i]!.startMs;
      if (span > maxMs) break;
      if (j > i && w.startMs - words[j - 1]!.endMs > WINDOW_PAUSE_MS) pauses++;
      speech += w.endMs - w.startMs;
      conf += w.confidence;
      if (span < minMs) continue;
      const n = j - i + 1;
      // Speech density × mean confidence, a long pause costing 5 %; a longer
      // window wins ties (more of the voice for the same quality).
      const score = (speech / span) * (conf / n) * Math.pow(0.95, pauses) + span / 1e7;
      if (!best || score > best.score) best = { range: { startMs: words[i]!.startMs, endMs: w.endMs }, score };
    }
  }
  if (!best) return undefined;
  return { startMs: Math.max(0, best.range.startMs - WINDOW_PAD_MS), endMs: best.range.endMs + WINDOW_PAD_MS };
}

/** Join mono clips of one rate with `gapMs` of silence between them. Pure. */
export function joinPcm(parts: readonly PcmMono[], gapMs = JOIN_GAP_MS): PcmMono {
  if (parts.length === 0) return { sampleRate: 48_000, samples: new Int16Array(0) };
  const rate = parts[0]!.sampleRate;
  if (parts.some((p) => p.sampleRate !== rate)) throw new Error('clips of different rates');
  const gap = Math.round((gapMs * rate) / 1000);
  const total = parts.reduce((n, p) => n + p.samples.length, 0) + gap * (parts.length - 1);
  const samples = new Int16Array(total);
  let at = 0;
  parts.forEach((p, i) => {
    samples.set(p.samples, at);
    at += p.samples.length + (i < parts.length - 1 ? gap : 0);
  });
  return { sampleRate: rate, samples };
}

/** A 16-bit mono PCM WAV of `pcm`. Pure. */
export function encodePcmWav(pcm: PcmMono): Buffer {
  const data = Buffer.alloc(pcm.samples.length * 2);
  pcm.samples.forEach((s, i) => data.writeInt16LE(s, i * 2));
  const head = Buffer.alloc(44);
  head.write('RIFF', 0, 'ascii');
  head.writeUInt32LE(36 + data.length, 4);
  head.write('WAVEfmt ', 8, 'ascii');
  head.writeUInt32LE(16, 16);
  head.writeUInt16LE(1, 20);
  head.writeUInt16LE(1, 22);
  head.writeUInt32LE(pcm.sampleRate, 24);
  head.writeUInt32LE(pcm.sampleRate * 2, 28);
  head.writeUInt16LE(2, 32);
  head.writeUInt16LE(16, 34);
  head.write('data', 36, 'ascii');
  head.writeUInt32LE(data.length, 40);
  return Buffer.concat([head, data]);
}

export interface SourceVoiceDeps {
  /** The project's extracted audio (`audio/original.wav`) and transcript (`subtitles/source.json`). */
  projectAudio: (projectId: string) => Promise<{ audioPath: string; transcriptPath: string } | undefined>;
  media: Pick<PipelineMediaService, 'referenceClip'>;
  prep: ReferencePrep;
  /** Scratch space for joining lines (removed afterwards). */
  workRoot: string;
  /**
   * Music & voice separation, when installed: the voices of a short WAV
   * without the music and effects under them (written under `workDir`), or
   * undefined when it is not installed or cannot run now. A video's voice comes
   * out cleaner from them: cloned from an old man's line over a film score,
   * VieNeu garbled 2 of 30 lines from the mix (CER 10.8 %) and none from the
   * separated voice (CER 2.8 %; Phase 0, 2026-11-18).
   */
  isolateVoices?: (projectId: string, wavPath: string, workDir: string, signal?: AbortSignal) => Promise<string | undefined>;
  /** The project's own separated voices, when stems made from its audio as it is now exist. */
  cachedVocals?: (projectId: string) => Promise<string | undefined>;
}

/** What to take a voice from: chosen lines, one speaker's lines, or (neither) the whole track. */
export interface SourceSelection {
  segmentIds?: readonly string[];
  speakerId?: string;
}

/** A project's transcript lines (source.json), or none. */
export async function readProjectLines(transcriptPath: string): Promise<TranscriptSegment[]> {
  try {
    const raw = JSON.parse(await fsp.readFile(transcriptPath, 'utf8')) as { segments?: TranscriptSegment[] } | TranscriptSegment[];
    return Array.isArray(raw) ? raw : (raw.segments ?? []);
  } catch {
    return [];
  }
}

/** Analyse a project's own speech: the whole track, the chosen lines, or one speaker's. */
export async function analyzeProjectSource(
  deps: SourceVoiceDeps,
  projectId: string,
  policy: VoiceReferencePolicy,
  selection: SourceSelection = {},
  signal?: AbortSignal,
): Promise<ReferenceAnalysis> {
  if (!isProjectId(projectId)) throw new AppErrorException('VOICE_REFERENCE_REJECTED', 'That project does not exist.');
  if (selection.speakerId !== undefined && !isSpeakerId(selection.speakerId)) {
    throw new AppErrorException('VOICE_REFERENCE_REJECTED', 'Unknown speaker.');
  }
  const audio = await deps.projectAudio(projectId);
  if (!audio || !(await fsp.stat(audio.audioPath).then((s) => s.size > 44, () => false))) {
    throw new AppErrorException(
      'VOICE_REFERENCE_REJECTED',
      "This project's audio is not ready yet. Start the dub and let it reach speech-to-text first.",
    );
  }
  const segmentIds = selection.segmentIds ?? [];
  const segments = await readProjectLines(audio.transcriptPath);
  if (!selection.speakerId && segmentIds.length === 0) {
    // Separated voices a render already made are used when they match the audio.
    const vocals = await deps.cachedVocals?.(projectId).catch(() => undefined);
    // With word timings, the clearest 8-15 s of speech is cut first and its
    // voice separated from the music (a few seconds separate quickly; the
    // whole track would not): bestTranscriptWindow.
    const window = bestTranscriptWindow(segments);
    if (window && deps.media.referenceClip) {
      return analyzeTranscriptWindow(deps, projectId, policy, vocals ?? audio.audioPath, vocals !== undefined, window, signal);
    }
    // No word timings (an older transcript, a recognizer without them): the
    // whole track, the window chosen by the analysis, as before.
    return deps.prep.analyze(vocals ?? audio.audioPath, policy, {
      sourceName: 'video',
      origin: { projectId },
      ...(vocals ? { voicesIsolated: true } : {}),
      ...(signal ? { signal } : {}),
    });
  }
  let ranges: TimeRange[];
  let usedIds: string[];
  if (selection.speakerId) {
    ({ ranges, segmentIds: usedIds } = speakerLineRanges(segments, selection.speakerId));
    if (ranges.length === 0) throw new AppErrorException('VOICE_REFERENCE_REJECTED', 'This speaker has no lines in the transcript.');
  } else {
    ranges = pickLineRanges(segments, segmentIds);
    usedIds = [...segmentIds];
    if (ranges.length === 0) throw new AppErrorException('VOICE_REFERENCE_REJECTED', 'None of the chosen lines is in the transcript.');
  }
  const referenceClip = deps.media.referenceClip;
  if (!referenceClip) throw new AppErrorException('VOICE_REFERENCE_REJECTED', 'This build cannot prepare voice recordings.');
  const scratch = path.join(deps.workRoot, `lines_${crypto.randomBytes(6).toString('hex')}`);
  await fsp.mkdir(scratch, { recursive: true });
  try {
    const parts: PcmMono[] = [];
    for (const [i, r] of ranges.entries()) {
      const file = path.join(scratch, `${i}.wav`);
      await referenceClip(audio.audioPath, file, { startMs: r.startMs, endMs: r.endMs, sampleRate: 48_000 }, signal);
      parts.push(parseWavPcm16(await fsp.readFile(file)));
    }
    const joined = path.join(scratch, 'lines.wav');
    await fsp.writeFile(joined, encodePcmWav(joinPcm(parts)));
    const vocals = deps.isolateVoices ? await deps.isolateVoices(projectId, joined, path.join(scratch, 'separated'), signal) : undefined;
    return await deps.prep.analyze(vocals ?? joined, policy, {
      sourceName: selection.speakerId ?? `${usedIds.length} line(s)`,
      origin: { projectId, segmentIds: usedIds, ...(selection.speakerId ? { speakerId: selection.speakerId } : {}) },
      ...(vocals ? { voicesIsolated: true } : {}),
      ...(signal ? { signal } : {}),
    });
  } finally {
    await fsp.rm(scratch, { recursive: true, force: true }).catch(() => undefined);
  }
}

/**
 * Cut `window` from the project's audio (or its separated voices), separate
 * the cut's voices when they are not separated yet and separation is
 * installed, and analyse it. Levelling to the engine's loudness happens when
 * the window is cut for enrollment (referencePrep.cut, as for any reference).
 */
async function analyzeTranscriptWindow(
  deps: SourceVoiceDeps,
  projectId: string,
  policy: VoiceReferencePolicy,
  audioPath: string,
  alreadyIsolated: boolean,
  window: TimeRange,
  signal?: AbortSignal,
): Promise<ReferenceAnalysis> {
  const scratch = path.join(deps.workRoot, `window_${crypto.randomBytes(6).toString('hex')}`);
  await fsp.mkdir(scratch, { recursive: true });
  try {
    const clip = path.join(scratch, 'window.wav');
    await deps.media.referenceClip!(audioPath, clip, { startMs: window.startMs, endMs: window.endMs, sampleRate: 48_000 }, signal);
    const vocals =
      !alreadyIsolated && deps.isolateVoices ? await deps.isolateVoices(projectId, clip, path.join(scratch, 'separated'), signal) : undefined;
    const isolated = alreadyIsolated || vocals !== undefined;
    return await deps.prep.analyze(vocals ?? clip, policy, {
      sourceName: 'video',
      origin: { projectId },
      ...(isolated ? { voicesIsolated: true } : {}),
      ...(signal ? { signal } : {}),
    });
  } finally {
    await fsp.rm(scratch, { recursive: true, force: true }).catch(() => undefined);
  }
}
