/**
 * Cloud speech-to-text via AssemblyAI's pre-recorded transcription API.
 *
 * The extracted WAV is uploaded directly to AssemblyAI, then a transcript job
 * is submitted and polled until completion. AssemblyAI returns utterances and
 * word-level timestamps in milliseconds, which are mapped to VideoDubber's
 * shared transcript contract.
 */
import { readFile } from 'node:fs/promises';
import {
  AppErrorException,
  normalizeLanguageCode,
  type TranscriptSegment,
  type TranscriptWord,
  type SttInput,
  type SttResult,
} from '@videodubber/shared';
import type { CancellableSttProvider } from '../types.js';
import type { CredentialsStore } from '../../credentials/credentialsStore.js';
import { cloudFetch, requireCredential } from '../cloud/cloudHttp.js';

const DEFAULT_BASE_URL = 'https://api.assemblyai.com';
const POLL_INTERVAL_MS = 3_000;
const MAX_POLLS = 1_200;
const MAX_SEGMENT_WORDS = 14;
const MAX_SEGMENT_DURATION_MS = 7_000;
const MAX_SEGMENT_CHARS = 100;

interface AssemblyAiWord {
  text?: string;
  start?: number;
  end?: number;
  confidence?: number;
}

interface AssemblyAiUtterance {
  text?: string;
  start?: number;
  end?: number;
  speaker?: string;
  confidence?: number;
  words?: AssemblyAiWord[];
}

interface AssemblyAiTranscript {
  id?: string;
  status?: 'queued' | 'processing' | 'completed' | 'error';
  error?: string;
  language_code?: string;
  audio_duration?: number;
  utterances?: AssemblyAiUtterance[];
  words?: AssemblyAiWord[];
}

function toWords(words: AssemblyAiWord[] | undefined): TranscriptWord[] | undefined {
  const mapped = (words ?? [])
    .filter(
      (w) => typeof w.text === 'string' && typeof w.start === 'number' && typeof w.end === 'number',
    )
    .map((w) => ({
      word: w.text!.trim(),
      startMs: Math.max(0, Math.round(w.start!)),
      endMs: Math.max(0, Math.round(w.end!)),
      ...(typeof w.confidence === 'number' ? { confidence: w.confidence } : {}),
    }))
    .filter((w) => w.word.length > 0 && w.endMs >= w.startMs);
  return mapped.length > 0 ? mapped : undefined;
}

/**
 * The hard ceiling a piece may grow to when that keeps a sentence (or a clause)
 * whole. The soft limits above are what a subtitle should be; these are the
 * most it may be before readability loses to rhythm.
 */
const HARD_SEGMENT_WORDS = 22;
const HARD_SEGMENT_DURATION_MS = 10_000;
const HARD_SEGMENT_CHARS = 150;
/** A clause cut must leave at least this many words on each side. */
const MIN_PIECE_WORDS = 3;
/** A pause this long ends a piece on its own, sentence end or not. */
const LONG_PAUSE_MS = 700;

const SENTENCE_END = /[.!?。！？…]["'”’)]*$/;
const CLAUSE_END = /[,;:，；：、—–]["'”’)]*$/;

function piecesText(words: readonly TranscriptWord[]): string {
  return words.map((word) => word.word).join(' ');
}

function fitsLimits(
  words: readonly TranscriptWord[],
  maxWords: number,
  maxMs: number,
  maxChars: number,
): boolean {
  return (
    words.length <= maxWords &&
    words.at(-1)!.endMs - words[0]!.startMs <= maxMs &&
    piecesText(words).length <= maxChars
  );
}

/**
 * Cut one sentence into subtitle-sized pieces AT ITS CLAUSES.
 *
 * WHY: the first version cut wherever a piece reached 14 words / 7 s / 100
 * characters, so a narrated short (en→vi, 2026-12-07) came out as "…down the
 * hill, an army is" | "marching straight for his fort." and "…goes something
 * long" | "and thin wrapped in paper". Every later step treats a line as a
 * unit: the translator translated "and thin wrapped in paper" on its own
 * ("và mỏng bọc giấy"), and the voice dropped its pitch at a boundary that is
 * not a pause in the original — the reading lost its rhythm. A cut at a comma
 * is a place the narrator breathes anyway.
 *
 * So: a sentence within the soft limits stays whole; a longer one is cut at the
 * clause boundary (comma, semicolon, colon, dash) nearest its middle, each
 * side keeping at least {@link MIN_PIECE_WORDS} words, and each side is cut
 * again the same way. With no clause boundary, a sentence within the HARD
 * limits stays whole; past them it is cut at its longest pause (ties: nearest
 * the middle) — never at an arbitrary word count.
 */
function splitSentence(words: readonly TranscriptWord[]): TranscriptWord[][] {
  if (
    words.length <= 1 ||
    fitsLimits(words, MAX_SEGMENT_WORDS, MAX_SEGMENT_DURATION_MS, MAX_SEGMENT_CHARS)
  ) {
    return [[...words]];
  }
  const middle = words.length / 2;
  // A cut "at i" ends the first piece with words[i - 1].
  let clauseCut = -1;
  for (let i = MIN_PIECE_WORDS; i <= words.length - MIN_PIECE_WORDS; i += 1) {
    if (!CLAUSE_END.test(words[i - 1]!.word)) continue;
    if (clauseCut < 0 || Math.abs(i - middle) < Math.abs(clauseCut - middle)) clauseCut = i;
  }
  if (
    clauseCut < 0 &&
    fitsLimits(words, HARD_SEGMENT_WORDS, HARD_SEGMENT_DURATION_MS, HARD_SEGMENT_CHARS)
  ) {
    return [[...words]];
  }
  let cut = clauseCut;
  if (cut < 0) {
    let bestGap = -1;
    for (let i = 1; i < words.length; i += 1) {
      const gap = words[i]!.startMs - words[i - 1]!.endMs;
      if (gap > bestGap || (gap === bestGap && Math.abs(i - middle) < Math.abs(cut - middle))) {
        bestGap = gap;
        cut = i;
      }
    }
  }
  return [...splitSentence(words.slice(0, cut)), ...splitSentence(words.slice(cut))];
}

function splitUtterance(utterance: AssemblyAiUtterance): AssemblyAiUtterance[] {
  const words = toWords(utterance.words);
  if (!words || words.length === 0) return [utterance];

  const toPiece = (piece: readonly TranscriptWord[]): AssemblyAiUtterance => ({
    text: piecesText(piece),
    start: piece[0]!.startMs,
    end: piece.at(-1)!.endMs,
    ...(utterance.speaker ? { speaker: utterance.speaker } : {}),
    ...(typeof utterance.confidence === 'number' ? { confidence: utterance.confidence } : {}),
    words: piece.map((word) => ({
      text: word.word,
      start: word.startMs,
      end: word.endMs,
      ...(typeof word.confidence === 'number' ? { confidence: word.confidence } : {}),
    })),
  });

  // Sentences first (a sentence end, or a pause long enough to be one), then
  // each sentence at its clauses (splitSentence).
  const sentences: TranscriptWord[][] = [];
  let current: TranscriptWord[] = [];
  for (const word of words) {
    const previous = current.at(-1);
    if (previous !== undefined && word.startMs - previous.endMs >= LONG_PAUSE_MS) {
      sentences.push(current);
      current = [];
    }
    current.push(word);
    if (SENTENCE_END.test(word.word)) {
      sentences.push(current);
      current = [];
    }
  }
  if (current.length > 0) sentences.push(current);
  return sentences.flatMap((sentence) => splitSentence(sentence)).map(toPiece);
}

/** Map AssemblyAI utterances to the shared transcript contract. */
export function mapAssemblyAiSegments(result: AssemblyAiTranscript): TranscriptSegment[] {
  const source = result.utterances?.length
    ? result.utterances
    : result.words?.length
      ? [
          {
            text: result.words
              .map((w) => w.text ?? '')
              .join(' ')
              .trim(),
            start: result.words[0]?.start,
            end: result.words.at(-1)?.end,
            words: result.words,
          },
        ]
      : [];

  return source
    .flatMap((utterance) => splitUtterance(utterance))
    .filter(
      (s) =>
        typeof s.text === 'string' &&
        s.text.trim().length > 0 &&
        typeof s.start === 'number' &&
        typeof s.end === 'number',
    )
    .map((s, index) => {
      const words = toWords(s.words);
      return {
        id: `seg_${String(index + 1).padStart(4, '0')}`,
        index,
        startMs: Math.max(0, Math.round(s.start!)),
        endMs: Math.max(0, Math.round(s.end!)),
        sourceText: s.text!.trim(),
        ...(s.speaker ? { speakerId: `speaker_${s.speaker}` } : {}),
        ...(typeof s.confidence === 'number' ? { confidence: s.confidence } : {}),
        ...(words ? { words } : {}),
      };
    });
}

/** AssemblyAI cloud transcription provider. */
export class AssemblyAiSttProvider implements CancellableSttProvider {
  readonly id = 'assemblyai-stt';
  readonly displayName = 'AssemblyAI (cloud)';
  readonly isLocal = false;
  readonly credentialService = 'assemblyai' as const;

  constructor(
    private readonly credentials: CredentialsStore,
    private readonly timeoutMs: number,
  ) {}

  async transcribe(input: SttInput, signal?: AbortSignal): Promise<SttResult> {
    const cred = await requireCredential(this.credentials, this.credentialService);
    const baseUrl = (cred.baseUrl ?? DEFAULT_BASE_URL).replace(/\/$/, '');
    const headers = { authorization: cred.apiKey };
    const audio = await readFile(input.audioPath).catch((err: unknown) => {
      throw new AppErrorException(
        'UNSUPPORTED_MEDIA',
        `Could not read the audio file for upload: ${input.audioPath}`,
        {
          cause: String(err),
        },
      );
    });

    const upload = await cloudFetch(
      `${baseUrl}/v2/upload`,
      {
        method: 'POST',
        headers: { ...headers, 'content-type': 'application/octet-stream' },
        body: new Uint8Array(audio),
      },
      { service: this.credentialService, timeoutMs: this.timeoutMs, signal },
    );
    const uploaded = (await upload.json()) as { upload_url?: string };
    if (!uploaded.upload_url) {
      throw new AppErrorException(
        'CLOUD_REQUEST_FAILED',
        'AssemblyAI did not return an upload URL.',
      );
    }

    const language = normalizeLanguageCode(input.language ?? '').split('-')[0];
    const submit = await cloudFetch(
      `${baseUrl}/v2/transcript`,
      {
        method: 'POST',
        headers: { ...headers, 'content-type': 'application/json' },
        body: JSON.stringify({
          audio_url: uploaded.upload_url,
          speaker_labels: true,
          language_detection: !language,
          ...(language ? { language_code: language } : {}),
        }),
      },
      { service: this.credentialService, timeoutMs: this.timeoutMs, signal },
    );
    const submitted = (await submit.json()) as AssemblyAiTranscript;
    if (!submitted.id) {
      throw new AppErrorException(
        'CLOUD_REQUEST_FAILED',
        'AssemblyAI did not return a transcript id.',
      );
    }

    let result: AssemblyAiTranscript = submitted;
    for (let poll = 0; poll < MAX_POLLS; poll += 1) {
      if (signal?.aborted)
        throw new AppErrorException('CANCELLED', 'The cloud request was cancelled.');
      if (result.status === 'completed') break;
      if (result.status === 'error') {
        throw new AppErrorException(
          'CLOUD_REQUEST_FAILED',
          `AssemblyAI transcription failed: ${result.error ?? 'unknown error'}`,
        );
      }
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, POLL_INTERVAL_MS);
        signal?.addEventListener(
          'abort',
          () => {
            clearTimeout(timer);
            reject(new AppErrorException('CANCELLED', 'The cloud request was cancelled.'));
          },
          { once: true },
        );
      });
      const response = await cloudFetch(
        `${baseUrl}/v2/transcript/${submitted.id}`,
        { headers },
        { service: this.credentialService, timeoutMs: this.timeoutMs, signal },
      );
      result = (await response.json()) as AssemblyAiTranscript;
    }

    if (result.status !== 'completed') {
      throw new AppErrorException(
        'WORKER_TIMEOUT',
        'AssemblyAI transcription did not finish in time.',
        {
          remediation: 'Retry the step; long audio files can take several minutes to transcribe.',
        },
      );
    }

    const segments = mapAssemblyAiSegments(result);
    return {
      segments,
      detectedLanguage: normalizeLanguageCode(result.language_code ?? input.language ?? ''),
      durationMs: Math.round((result.audio_duration ?? 0) * 1000) || (segments.at(-1)?.endMs ?? 0),
    };
  }
}
