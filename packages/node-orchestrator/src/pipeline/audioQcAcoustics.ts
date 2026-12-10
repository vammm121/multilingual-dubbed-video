/**
 * Local measurement only. WAV windows come from the already-rendered stem, not
 * estimated samples from untrimmed TTS clips. No native module/model/download.
 */
import { open, type FileHandle } from 'node:fs/promises';

export const FRAME_MS = 10;
const ANALYSIS_HZ = 4000;
export const MAX_WINDOW_MS = 30_000;
const round = (n: number, d = 2): number => Number(n.toFixed(d));
const db = (amplitude: number): number | null =>
  amplitude > 0 ? round(20 * Math.log10(amplitude)) : null;

export interface PcmWindow {
  data: Buffer;
  rate: number;
  channels: number;
}
export interface PcmReader {
  durationMs: number;
  stamp: { bytes: number; mtimeMs: number };
  read(startMs: number, endMs: number): Promise<PcmWindow>;
  close(): Promise<void>;
}

async function bytes(f: FileHandle, at: number, n: number): Promise<Buffer> {
  const b = Buffer.alloc(n);
  let pos = 0;
  while (pos < n) {
    const r = await f.read(b, pos, n - pos, at + pos);
    if (!r.bytesRead) throw new Error('truncated-wav');
    pos += r.bytesRead;
  }
  return b;
}

/** Seek to requested windows. Never load a full-length recording into memory. */
export async function openPcmWav(file: string): Promise<PcmReader> {
  const f = await open(file, 'r');
  try {
    const stat = await f.stat();
    const h = await bytes(f, 0, 12);
    if (h.toString('ascii', 0, 4) !== 'RIFF' || h.toString('ascii', 8, 12) !== 'WAVE')
      throw new Error('unsupported-wav');
    let rate = 0,
      channels = 0;
    for (let at = 12, chunk = 0; at + 8 <= stat.size && chunk++ < 128;) {
      const header = await bytes(f, at, 8),
        id = header.toString('ascii', 0, 4),
        len = header.readUInt32LE(4);
      const start = at + 8;
      if (start + len > stat.size) throw new Error('truncated-wav');
      if (id === 'fmt ') {
        if (len < 16) throw new Error('invalid-wav');
        const fmt = await bytes(f, start, Math.min(40, len));
        const format = fmt.readUInt16LE(0);
        const pcm =
          format === 1 ||
          (format === 0xfffe &&
            fmt.length === 40 &&
            fmt.readUInt16LE(16) >= 22 &&
            fmt.readUInt16LE(18) === 16 &&
            fmt.subarray(24, 40).toString('hex') === '0100000000001000800000aa00389b71');
        channels = fmt.readUInt16LE(2);
        rate = fmt.readUInt32LE(4);
        if (
          !pcm ||
          fmt.readUInt16LE(14) !== 16 ||
          channels < 1 ||
          channels > 2 ||
          rate < 8000 ||
          rate > 96000 ||
          fmt.readUInt16LE(12) !== channels * 2
        )
          throw new Error('unsupported-wav');
      }
      if (id === 'data' && rate && channels) {
        const frames = Math.floor(len / (channels * 2)),
          durationMs = (frames * 1000) / rate;
        if (!frames || len % (channels * 2)) throw new Error('invalid-wav');
        return {
          durationMs,
          stamp: { bytes: stat.size, mtimeMs: Math.round(stat.mtimeMs) },
          close: () => f.close(),
          async read(a, b) {
            if (!Number.isFinite(a) || !Number.isFinite(b) || b <= a || b - a > MAX_WINDOW_MS + 1)
              throw new Error('invalid-window');
            const lo = Math.min(frames, Math.max(0, Math.round((a * rate) / 1000)));
            const hi = Math.min(frames, Math.max(lo, Math.round((b * rate) / 1000)));
            return {
              data: await bytes(f, start + lo * channels * 2, (hi - lo) * channels * 2),
              rate,
              channels,
            };
          },
        };
      }
      at = start + len + (len % 2);
    }
    throw new Error('missing-pcm-data');
  } catch (err) {
    await f.close();
    throw err;
  }
}

export function percentile(xs: readonly number[], p: number): number {
  const sorted = [...xs].sort((a, b) => a - b);
  const at = (sorted.length - 1) * p,
    lo = Math.floor(at),
    hi = Math.ceil(at);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (at - lo);
}

/** 40-ms mean-removed periodicity estimate, 65–450 Hz. Not a speaker or tone classifier. */
function pitch(x: Float64Array, at: number): number | undefined {
  const size = 160,
    minLag = 8,
    maxLag = 63;
  let mean = 0;
  for (let i = 0; i < size; i++) mean += x[at + i]!;
  mean /= size;
  const c = new Float64Array(maxLag + 1);
  let best = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let cross = 0,
      a = 0,
      b = 0;
    for (let i = 0; i < size - lag; i++) {
      const v = x[at + i]! - mean,
        w = x[at + i + lag]! - mean;
      cross += v * w;
      a += v * v;
      b += w * w;
    }
    c[lag] = cross / (Math.sqrt(a * b) || 1);
    best = Math.max(best, c[lag]!);
  }
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    const y = c[lag]!,
      left = c[lag - 1]!,
      right = c[lag + 1]!;
    if (y < 0.85 || y < best * 0.96 || y < left || y <= right) continue;
    const d = left - 2 * y + right,
      adj = d ? (0.5 * (left - right)) / d : 0;
    const hz = ANALYSIS_HZ / (lag + Math.max(-0.5, Math.min(0.5, adj)));
    if (hz >= 65 && hz <= 450) return hz;
  }
  return undefined;
}

export function analyseWindow({ data, rate, channels }: PcmWindow) {
  const n = Math.floor(data.length / (channels * 2)),
    durationMs = (n * 1000) / rate;
  const N = Math.ceil(durationMs / FRAME_MS),
    powers = new Float64Array(N),
    counts = new Uint32Array(N);
  const low = new Float64Array(Math.ceil((n * ANALYSIS_HZ) / rate)),
    lowCounts = new Uint16Array(low.length);
  let peak = 0;
  for (let i = 0; i < n; i++) {
    let mono = 0,
      energy = 0;
    for (let c = 0; c < channels; c++) {
      const a = data.readInt16LE((i * channels + c) * 2) / 32768;
      peak = Math.max(peak, Math.abs(a));
      mono += a;
      energy += a * a;
    }
    const frame = Math.floor((i * 1000) / (rate * FRAME_MS)),
      k = Math.floor((i * ANALYSIS_HZ) / rate);
    powers[frame]! += energy / channels;
    counts[frame]!++;
    low[k]! += mono / channels;
    lowCounts[k]!++;
  }
  for (let k = 0; k < low.length; k++) low[k]! /= lowCounts[k] || 1;
  const rms = Array.from(powers, (v, i) => Math.sqrt(v / (counts[i] || 1)));
  // Relative gate never below -50 dBFS. Quiet tails in a clean stem count as silence;
  // this is energy activity, not ASR/VAD or a judgement that a phoneme is absent.
  const gate = Math.max(
    10 ** (-50 / 20),
    (rms.length ? percentile(rms, 0.95) : 0) * 10 ** (-35 / 20),
  );
  let activeSamples = 0,
    activePower = 0,
    onset: number | null = null,
    offset: number | null = null;
  let lastEnd: number | null = null,
    pauses = 0,
    longestPauseMs = 0;
  for (let i = 0; i < N; i++) {
    if (rms[i]! < gate || !counts[i]) continue;
    const t = i * FRAME_MS;
    if (lastEnd !== null && t - lastEnd >= 100) {
      pauses++;
      longestPauseMs = Math.max(longestPauseMs, t - lastEnd);
    }
    onset ??= t;
    offset = Math.min(durationMs, t + FRAME_MS);
    lastEnd = offset;
    activeSamples += counts[i]!;
    activePower += powers[i]!;
  }
  const hz: number[] = [];
  let eligible = 0;
  for (let i = 0; i + 160 <= low.length; i += 80) {
    const center = Math.floor((i + 80) / 40);
    if ((rms[center] ?? 0) < gate) continue;
    eligible++;
    const f = pitch(low, i);
    if (f !== undefined) hz.push(f);
  }
  const reliable = hz.length >= 5 && hz.length >= 0.3 * eligible;
  const p10 = reliable ? percentile(hz, 0.1) : null,
    p90 = reliable ? percentile(hz, 0.9) : null;
  return {
    onsetMs: onset,
    offsetMs: offset === null ? null : round(offset, 1),
    activeMs: round((activeSamples * 1000) / rate, 1),
    internalPauses100ms: pauses,
    longestInternalPauseMs: round(longestPauseMs, 1),
    activeRmsDbfs: activeSamples ? db(Math.sqrt(activePower / activeSamples)) : null,
    samplePeakDbfs: db(peak),
    gateDbfs: db(gate),
    pitch: {
      eligibleFrames: eligible,
      voicedFrames: hz.length,
      voicedFraction: eligible ? round(hz.length / eligible, 3) : null,
      reliable,
      medianHz: reliable ? round(percentile(hz, 0.5)) : null,
      p10Hz: p10 === null ? null : round(p10),
      p90Hz: p90 === null ? null : round(p90),
      spanSemitones: p10 && p90 ? round(12 * Math.log2(p90 / p10)) : null,
    },
  };
}
