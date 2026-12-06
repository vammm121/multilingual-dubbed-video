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

function splitUtterance(utterance: AssemblyAiUtterance): AssemblyAiUtterance[] {
  const words = toWords(utterance.words);
  if (!words || words.length === 0) return [utterance];

  const pieces: AssemblyAiUtterance[] = [];
  let current: TranscriptWord[] = [];
  const flush = (): void => {
    if (current.length === 0) return;
    pieces.push({
      text: current.map((word) => word.word).join(' '),
      start: current[0]!.startMs,
      end: current.at(-1)!.endMs,
      ...(utterance.speaker ? { speaker: utterance.speaker } : {}),
      ...(typeof utterance.confidence === 'number' ? { confidence: utterance.confidence } : {}),
      words: current.map((word) => ({
        text: word.word,
        start: word.startMs,
        end: word.endMs,
        ...(typeof word.confidence === 'number' ? { confidence: word.confidence } : {}),
      })),
    });
    current = [];
  };

  for (const word of words) {
    const previous = current.at(-1);
    current.push(word);
    const text = current.map((item) => item.word).join(' ');
    const sentenceEnd = /[.!?。！？…]["'”’)]*$/.test(word.word);
    const longPause = previous !== undefined && word.startMs - previous.endMs >= 700;
    const tooLong =
      current.length >= MAX_SEGMENT_WORDS ||
      word.endMs - current[0]!.startMs >= MAX_SEGMENT_DURATION_MS ||
      text.length >= MAX_SEGMENT_CHARS;
    if (sentenceEnd || longPause || tooLong) flush();
  }
  flush();
  return pieces;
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
