/**
 * audio/audio_qc.json v1 is an observation of THIS rendered, pre-mix stem.
 * Timings derived from subtitle windows are labelled separately from measured activity.
 * No score, rewrite, resynthesis, parameter mutation, or original media upload.
 */
import { stat, readFile } from 'node:fs/promises';
import { runFfmpeg } from '@videodubber/media-worker';
import { countSpeechUnits, type AlignedSegment, type TranscriptSegment } from '@videodubber/shared';
import {
  analyseWindow,
  FRAME_MS,
  MAX_WINDOW_MS,
  openPcmWav,
  percentile,
} from './audioQcAcoustics.js';
import type { SynthesisGroup } from './grouping.js';

export const QC_VERSION = 1;
const MAX_GROUPS = 3000;
const BUDGET_MS = 300_000; // combined original and dubbed acoustic windows
const MAX_WALL_MS = 25_000;
type Bounds = { startMs: number; endMs: number };
type Activity = ReturnType<typeof analyseWindow>;
type SourceCue = Pick<TranscriptSegment, 'id' | 'startMs' | 'endMs' | 'speakerId'>;
type Unit = Pick<
  AlignedSegment,
  'segmentId' | 'startMs' | 'endMs' | 'placedDurationMs' | 'speedRatio'
>;
type Group = Pick<SynthesisGroup, 'id' | 'segmentIds' | 'text' | 'speakerId'>;
const ms = (v: number): number => Math.round(v);
const overlap = (a: Bounds, b: Bounds): boolean => a.startMs < b.endMs && b.startMs < a.endMs;
const valid = (b: Bounds): boolean =>
  Number.isFinite(b.startMs) && Number.isFinite(b.endMs) && b.startMs >= 0 && b.endMs > b.startMs;
const deltaSt = (a: number, b: number): number => Number((12 * Math.log2(a / b)).toFixed(2));

/** Use only an existing VAD result whose identity matches this 16k source. Never launch a worker. */
export async function cachedQcVad(audio: string, cache: string): Promise<Bounds[] | undefined> {
  try {
    const [wav, json] = await Promise.all([stat(audio), stat(cache)]);
    if (json.size > 8 * 1024 * 1024) return undefined;
    const d = JSON.parse(await readFile(cache, 'utf8'));
    if (
      d.audio?.sizeBytes !== wav.size ||
      d.audio.mtimeMs !== Math.round(wav.mtimeMs) ||
      !Array.isArray(d.regions) ||
      !d.regions.every((r: Bounds) => r && valid(r))
    )
      return undefined;
    const v = (d.regions as Bounds[]).sort((a, b) => a.startMs - b.startMs);
    if (v.some((r, i) => i > 0 && v[i - 1]!.endMs > r.startMs)) return undefined;
    return v;
  } catch {
    return undefined;
  }
}

/** Only complete VAD regions can supply acoustic anchors. A region that
 * straddles another turn cannot be split reliably at an arbitrary subtitle time. */
function vadBounds(regions: readonly Bounds[] | undefined, span: Bounds): Bounds | undefined {
  if (!regions) return;
  let lo = 0,
    hi = regions.length;
  while (lo < hi) {
    const m = (lo + hi) >>> 1;
    if (regions[m]!.endMs <= span.startMs) lo = m + 1;
    else hi = m;
  }
  const first = regions[lo];
  if (!first || !overlap(first, span) || first.startMs < span.startMs) return;
  let last = first;
  while (++lo < regions.length && regions[lo]!.startMs < span.endMs) last = regions[lo]!;
  if (last.endMs <= span.endMs) return { startMs: first.startMs, endMs: last.endMs };
}

export interface QcInput {
  stem: string;
  aligned: readonly Unit[];
  groups?: readonly Group[];
  source: readonly SourceCue[];
  targetLanguage: string;
  greetings: readonly Bounds[];
  sourceVad?: readonly Bounds[];
  /** ONLY an existing isolated vocal track from this run; never the mixed original. */
  isolatedSource?: string;
  signal: AbortSignal;
}
type Status =
  | 'measured'
  | 'quiet'
  | 'ambiguous-overlap'
  | 'greeting-overlap'
  | 'outside-stem'
  | 'skipped-budget'
  | 'window-too-long';
interface Row {
  id: string;
  memberIds: readonly string[];
  speakerId: string | null;
  status: Status;
  observations: ('planned-overlap' | 'anchor-delta-over-1s' | 'vi-rate-over-6-estimated')[];
  planned: {
    startMs: number;
    cueEndMs: number;
    placedEndMs: number;
    speedRatio: number;
    overlapNextMs: number;
  };
  source: {
    basis: 'unmapped' | 'cue-window-only' | 'cached-source-vad' | 'isolated-vocals';
    cue: Bounds | null;
    active: Bounds | null;
    metrics: Activity | null;
  };
  dub: {
    measuredWindow: Bounds;
    active: Bounds | null;
    metrics: Activity;
    atWindowEdge: boolean;
    tailWithinCueMs: number | null;
    gapToNextMs: number | null;
    viSyllablesPerActiveSecondEstimate: number | null;
  } | null;
  compared: {
    onsetDeltaMs: number | null;
    offsetDeltaMs: number | null;
    dubRelativeSt: number | null;
    sourceRelativeSt: number | null;
  };
}

export async function measureDubQc(input: QcInput) {
  input.signal.throwIfAborted();
  const tick = Date.now(),
    rows: Row[] = [],
    counts: Partial<Record<Status, number>> = {};
  const file = await openPcmWav(input.stem);
  let original: Awaited<ReturnType<typeof openPcmWav>> | undefined;
  try {
    if (input.isolatedSource)
      original = await openPcmWav(input.isolatedSource).catch(() => undefined);
    const groups = new Map(input.groups?.map((g) => [g.id, g]));
    const sortedSrc = [...input.source].sort((a, b) => a.startMs - b.startMs);
    const src = new Map(sortedSrc.map((c, i) => [c.id, i]));
    const earlierEnd: number[] = [];
    let maxEnd = -Infinity;
    for (const c of sortedSrc) {
      earlierEnd.push(maxEnd);
      maxEnd = Math.max(maxEnd, c.endMs);
    }
    const items = [...input.aligned].sort((a, b) => a.startMs - b.startMs);
    let budgetMs = 0,
      priorEnd = -Infinity;
    for (let i = 0; i < Math.min(MAX_GROUPS, items.length); i++) {
      input.signal.throwIfAborted();
      const a = items[i]!,
        next = items[i + 1],
        g = groups.get(a.segmentId);
      const end = a.startMs + a.placedDurationMs,
        nextMs = next?.startMs ?? file.durationMs;
      const amb = a.startMs < priorEnd || (next !== undefined && nextMs < end);
      priorEnd = Math.max(priorEnd, end);
      const win = {
        startMs: a.startMs,
        endMs: Math.min(file.durationMs, nextMs, Math.max(a.endMs, end + 120)),
      };
      // No numeric-index matching: retain only complete consecutive source IDs; if an
      // adjacent source cue overlaps, attribution is ambiguous even with a vocal stem.
      const ids = g?.segmentIds ?? [],
        positions = ids.map((id) => src.get(id));
      const first = positions[0],
        last = positions.at(-1);
      const mapped =
        first !== undefined && last !== undefined && positions.every((p, k) => p === first + k);
      const c = mapped
        ? { startMs: sortedSrc[first!]!.startMs, endMs: sortedSrc[last!]!.endMs }
        : null;
      const unshared =
        c &&
        valid(c) &&
        earlierEnd[first!]! <= c.startMs &&
        (sortedSrc[last! + 1]?.startMs ?? Infinity) >= c.endMs;
      const speakers = new Set(
        mapped ? positions.map((p) => sortedSrc[p!]!.speakerId).filter(Boolean) : [],
      );
      const ownSpeaker =
        speakers.size === 1 && positions.every((p) => sortedSrc[p!]!.speakerId)
          ? [...speakers][0]!
          : null;
      // Even inside one synthesis group, overlapping original turns cannot provide unique anchors.
      const internalOverlap =
        mapped && positions.some((p, k) => k > 0 && earlierEnd[p!]! > sortedSrc[p!]!.startMs);
      const v =
        unshared && !internalOverlap && speakers.size <= 1
          ? vadBounds(input.sourceVad, c!)
          : undefined;
      const row: Row = {
        id: a.segmentId,
        memberIds: ids,
        speakerId: internalOverlap ? null : ownSpeaker,
        status: 'outside-stem',
        observations: [],
        planned: {
          startMs: a.startMs,
          cueEndMs: a.endMs,
          placedEndMs: end,
          speedRatio: a.speedRatio,
          overlapNextMs: next ? Math.max(0, end - nextMs) : 0,
        },
        source: {
          basis: v ? 'cached-source-vad' : c ? 'cue-window-only' : 'unmapped',
          cue: c,
          active: v ?? null,
          metrics: null,
        },
        dub: null,
        compared: {
          onsetDeltaMs: null,
          offsetDeltaMs: null,
          dubRelativeSt: null,
          sourceRelativeSt: null,
        },
      };
      if (amb) row.status = 'ambiguous-overlap';
      else if (input.greetings.some((b) => overlap(b, win))) row.status = 'greeting-overlap';
      else if (!valid(win) || !Number.isFinite(end) || a.placedDurationMs <= 0)
        row.status = 'outside-stem';
      else if (win.endMs - win.startMs > MAX_WINDOW_MS) row.status = 'window-too-long';
      else if (budgetMs + win.endMs - win.startMs > BUDGET_MS || Date.now() - tick > MAX_WALL_MS)
        row.status = 'skipped-budget';
      else {
        const m = analyseWindow(await file.read(win.startMs, win.endMs));
        budgetMs += win.endMs - win.startMs;
        const active =
          m.onsetMs === null || m.offsetMs === null
            ? null
            : { startMs: ms(win.startMs + m.onsetMs), endMs: ms(win.startMs + m.offsetMs) };
        const edge = active !== null && win.endMs - active.endMs <= FRAME_MS;
        row.status = active ? 'measured' : 'quiet';
        row.dub = {
          measuredWindow: win,
          active,
          metrics: m,
          atWindowEdge: edge,
          tailWithinCueMs: active && !edge ? Math.max(0, a.endMs - active.endMs) : null,
          gapToNextMs: active && !edge && next ? Math.max(0, nextMs - active.endMs) : null,
          viSyllablesPerActiveSecondEstimate:
            /^vi(?:-|$)/i.test(input.targetLanguage) && g && m.activeMs >= 300
              ? Number((countSpeechUnits(g.text, 'vi') / (m.activeMs / 1000)).toFixed(2))
              : null,
        };
        // A separated vocal stem can still contain music or multiple speakers. Require
        // matching VAD anchors, member mapping and an unshared source window; never infer identity.
        if (
          v &&
          original &&
          v.endMs <= original.durationMs &&
          v.endMs - v.startMs <= MAX_WINDOW_MS &&
          budgetMs + v.endMs - v.startMs <= BUDGET_MS &&
          Date.now() - tick <= MAX_WALL_MS
        ) {
          budgetMs += v.endMs - v.startMs;
          const m0 = await original
            .read(v.startMs, v.endMs)
            .then(analyseWindow)
            .catch(() => undefined);
          if (m0?.onsetMs != null && m0.offsetMs != null) {
            row.source = {
              basis: 'isolated-vocals',
              cue: c,
              active: { startMs: ms(v.startMs + m0.onsetMs), endMs: ms(v.startMs + m0.offsetMs) },
              metrics: m0,
            };
          }
        }
        if (active && row.source.active) {
          row.compared.onsetDeltaMs = active.startMs - row.source.active.startMs;
          row.compared.offsetDeltaMs = edge ? null : active.endMs - row.source.active.endMs;
        }
      }
      if (row.planned.overlapNextMs > 0) row.observations.push('planned-overlap');
      if (
        [row.compared.onsetDeltaMs, row.compared.offsetDeltaMs].some(
          (d) => d !== null && Math.abs(d) > 1000,
        )
      ) {
        row.observations.push('anchor-delta-over-1s');
      }
      if (
        row.dub &&
        row.dub.metrics.activeMs >= 2000 &&
        (row.dub.viSyllablesPerActiveSecondEstimate ?? 0) > 6
      ) {
        row.observations.push('vi-rate-over-6-estimated');
      }
      rows.push(row);
      counts[row.status] = (counts[row.status] ?? 0) + 1;
    }
    input.signal.throwIfAborted();
    const bySpeaker = new Map<string, { original: number[]; dub: number[]; rows: Row[] }>();
    for (const r of rows) {
      if (!r.speakerId) continue;
      const b = bySpeaker.get(r.speakerId) ?? { original: [], dub: [], rows: [] };
      b.rows.push(r);
      const d = r.dub?.metrics.pitch.medianHz,
        s = r.source.metrics?.pitch.medianHz;
      if (d) b.dub.push(d);
      if (s) b.original.push(s);
      bySpeaker.set(r.speakerId, b);
    }
    for (const b of bySpeaker.values()) {
      const db = b.dub.length >= 3 ? percentile(b.dub, 0.5) : null,
        sb = b.original.length >= 3 ? percentile(b.original, 0.5) : null;
      for (const r of b.rows) {
        const d = r.dub?.metrics.pitch.medianHz,
          s = r.source.metrics?.pitch.medianHz;
        r.compared.dubRelativeSt = d && db ? deltaSt(d, db) : null;
        r.compared.sourceRelativeSt = s && sb ? deltaSt(s, sb) : null;
      }
    }
    return {
      stage: 'aligned-dialogue-stem-before-mix' as const,
      stem: file.stamp,
      durationMs: ms(file.durationMs),
      coverage: {
        totalGroups: items.length,
        reportedGroups: rows.length,
        omittedGroups: items.length - rows.length,
        statuses: counts,
        windowAudioMsRead: ms(budgetMs),
        maxAudioMs: BUDGET_MS,
        maxWindowMs: MAX_WINDOW_MS,
        wallBudgetMs: MAX_WALL_MS,
      },
      methods: {
        activity: '10ms adaptive energy gate, not ASR',
        pitch: '40ms normalized autocorrelation; 20ms hop, 65–450 Hz; low-confidence values null',
        level: 'active RMS and sample peak in dBFS, not LUFS or true peak',
        relativePitch:
          'relative to median of at least three reliable group medians per diarized speaker per track',
        timing:
          'same project timeline and synthesis member IDs; not word-level or independent edited media',
        pace: 'estimated Vietnamese text syllables per energy-active second, not recognized speech',
        observations:
          'Pilot listening cues only: >1s anchor delta with valid mapping, or >6 estimated VI syllables/s on at least 2s activity; planned overlap is not measured clipping.',
        interpretation:
          'Diagnostics only. A deliberate pause is not an error. No voice-similarity, emotion, or automatic correction.',
      },
      groups: rows,
    };
  } finally {
    try {
      await original?.close();
    } finally {
      await file.close();
    }
  }
}

/** Optional: opt-in only, final MIX (not the dub stem, nor the encoded export). */
export function parseMixMeter(stderr: string) {
  const s = stderr.slice(stderr.lastIndexOf('Summary:'));
  const i = /Integrated loudness:\s*I:\s*([-\d.]+) LUFS/.exec(s);
  const pk = /True peak:\s*Peak:\s*([-\d.]+) dBFS/.exec(s);
  if (
    !i ||
    !pk ||
    !Number.isFinite(Number(i[1])) ||
    !Number.isFinite(Number(pk[1])) ||
    Number(i[1]) <= -70
  )
    return null;
  return { integratedLufs: Number(i[1]), truePeakDbtp: Number(pk[1]) };
}
export async function optionalMixQc(file: string, durationMs: number, signal: AbortSignal) {
  if (process.env.VD_AUDIO_QC_MIX !== 'on') return { status: 'not-requested' };
  if (!Number.isFinite(durationMs) || durationMs <= 0 || durationMs > BUDGET_MS)
    return { status: 'skipped-duration-budget' };
  try {
    const r = await runFfmpeg(
      [
        '-nostdin',
        '-hide_banner',
        '-nostats',
        '-v',
        'info',
        '-i',
        file,
        '-map',
        '0:a:0',
        '-af',
        'ebur128=peak=true:framelog=verbose',
        '-f',
        'null',
        '-',
      ],
      { signal, timeoutMs: 15_000 },
    );
    const levels = parseMixMeter(r.stderr);
    return levels ? { status: 'measured', ...levels } : { status: 'unavailable' };
  } catch {
    signal.throwIfAborted();
    return { status: 'unavailable' };
  }
}
