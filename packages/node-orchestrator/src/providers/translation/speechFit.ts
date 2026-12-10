/**
 * How long a dub line may be: the voice's real speaking rate and the window a
 * line may fill, turned into the "about N, never above M" budget every LLM
 * prompt (translation, review, auto-fit shortening, Tighten to fit) quotes.
 *
 * Why this exists. The budget used a fixed 4.6 Vietnamese syllables per second
 * of window and told models it was "a firm ceiling — shorter is BETTER". On
 * four real zh→vi dubs (2026-11) the VieNeu v3 voices actually spoke a median
 * 3.3–3.7 syllables per second of clip, so the ceiling was ~30% too generous
 * exactly where lines overflowed (10 of 13, 20 of 25 and 18 of 22 of the units
 * still needing more than a 1.25× stretch were INSIDE their budget), while the
 * "shorter is better" wording made models cut meaning on lines that had room
 * (median budget use 67–75%; 此乃上古至高道术 became "Đạo thuật thượng cổ.",
 * dropping 至高). So: measure the voice, budget the real window, and ask for
 * a target with a ceiling instead of "as short as possible".
 *
 * The language-level budget itself stays in @videodubber/shared
 * (`speechBudget`), the single source the editor and MCP server also read;
 * this module only supplies the rate and the window it is applied to.
 */
import fsp from 'node:fs/promises';
import path from 'node:path';
import {
  budgetUnitLabel,
  countSpeechUnits,
  fitBudget,
  fitWindowMs,
  isVoiceProfileId,
  languageSpeechRate,
  speechBudget,
  type BudgetUnit,
  type FitBudget,
} from '@videodubber/shared';
import { writeJsonAtomic } from '../../workspace/projectStore.js';

// The counting, the window and the budget range live in @videodubber/shared so
// the editor and the MCP server size lines exactly as these prompts do.
export {
  countSpeechUnits,
  fitBudget,
  fitWindowMs,
  FIT_COMFORT_RATIO,
  FIT_FLOOR_RATIO,
  GAP_BREATH_MS,
  MAX_GAP_CREDIT_MS,
} from '@videodubber/shared';
export type { FitBudget } from '@videodubber/shared';

const baseLanguage = (code: string): string => code.split('-')[0]!.toLowerCase();

/** Anything with a timed window that a prompt can budget. */
export interface FitTimed {
  startMs?: number;
  endMs?: number;
  /** Pre-computed window to budget (ms); wins over startMs/endMs. */
  fitMs?: number;
}

/**
 * Set `fitMs` on every timed segment from its successor (in list order — the
 * transcript order). Segments that already carry `fitMs` keep it. Pure: returns
 * new objects, so batching code downstream can split freely without losing the
 * neighbour each window was measured against.
 */
export function withFitWindows<T extends FitTimed>(segments: readonly T[]): T[] {
  return segments.map((s, i) => {
    if (typeof s.fitMs === 'number' || typeof s.startMs !== 'number' || typeof s.endMs !== 'number') return s;
    const next = segments[i + 1]?.startMs;
    return { ...s, fitMs: fitWindowMs({ startMs: s.startMs, endMs: s.endMs }, next) };
  });
}

/** The unit a language's budget counts in (Vietnamese syllables, Chinese characters, else words). */
export function budgetUnitFor(targetLanguage: string): BudgetUnit {
  return speechBudget(targetLanguage, 0, 1000)!.unit;
}

/** The budget of a prompt segment (its `fitMs`, else its own cue). */
export function segmentFitBudget(seg: FitTimed, targetLanguage: string, perSecond?: number): FitBudget | undefined {
  const windowMs =
    typeof seg.fitMs === 'number'
      ? seg.fitMs
      : typeof seg.startMs === 'number' && typeof seg.endMs === 'number'
        ? seg.endMs - seg.startMs
        : undefined;
  return fitBudget(targetLanguage, windowMs, perSecond);
}

/**
 * "about 9 syllables (âm tiết), at least 8, never more than 10" — the range
 * every prompt quotes. The floor is new (2026-12-07): with a ceiling alone the
 * models wrote short, the voice ended early and left a hole before every
 * next line (speechBudget.ts FIT_FLOOR_RATIO). `advisory: true` drops the
 * limits: continuous narration paces adjacent cues together. Preserve the
 * target as a pacing hint, not a reason to pad or truncate a source thought.
 */
export function budgetPhrase(budget: FitBudget, targetLanguage: string, opts: { advisory?: boolean } = {}): string {
  const unit = budgetUnitLabel(budget.unit, targetLanguage);
  if (opts.advisory) return `about ${budget.target} ${unit} (advisory)`;
  const floor = budget.min < budget.target ? `, at least ${budget.min}` : '';
  return budget.max > budget.target
    ? `about ${budget.target} ${unit}${floor}, never more than ${budget.max}`
    : `about ${budget.target} ${unit}${floor}, never more`;
}

// ---- Voice speaking rates -----------------------------------------------------

/**
 * Engine defaults (budget units per second of synthesized clip) used until a
 * voice has been measured. Keys are TTS provider ids, then target language.
 *
 *  - VieNeu v3 (`neural-tts`): per-voice medians of syllables ÷ clip length on
 *    four real zh→vi dubs (2026-11): 3.68 (xuan-vinh), 3.41 (duc-tri), 3.26
 *    (thai-son), 3.39 (trong-huu) → 3.5.
 *  - Piper `vi_VN-vais1000-medium` (`piper-local`): median 4.85, p25 4.66
 *    syllables/s over 175 clips of the same zh→vi dub (2026-11-17), so the
 *    p25-ish 4.6 is the conservative default: Piper really is ~40% faster
 *    than VieNeu, and one shared number fitted neither.
 */
export const PIPER_VI_RATE = 4.6;
export const ENGINE_DEFAULT_RATES: Readonly<Record<string, Readonly<Record<string, number>>>> = {
  'neural-tts': { vi: 3.5 },
  'neural-tts-v2': { vi: 3.5 },
  // The same v3-Turbo checkpoint as neural-tts; its own measured pace is
  // learned per voice from the first dub (speechFit's per-voice key).
  'vieneu-tts': { vi: 3.5 },
  'piper-local': { vi: PIPER_VI_RATE },
  // Phase 0 (2026-11-18), syllables ÷ clip length over the same Vietnamese
  // test lines, p25 as for Piper: ZeroTTS median 3.91 / p25 3.58 (200 clips,
  // all 8 voices); Supertonic median 2.10 / p25 1.93 (75 clips, 4 voices) —
  // it reads Vietnamese slowly, so its lines get fewer syllables.
  zerotts: { vi: 3.6 },
  supertonic: { vi: 1.9 },
};

/** The engine's default rate for a language, when known. */
export function defaultVoiceRate(ttsProviderId: string | undefined, targetLanguage: string): number | undefined {
  if (!ttsProviderId) return undefined;
  return ENGINE_DEFAULT_RATES[ttsProviderId]?.[baseLanguage(targetLanguage)];
}

/** A synthesized clip: what was said and how long the clip is. */
export interface VoiceRateSample {
  text: string;
  durationMs: number;
}

/**
 * Clips shorter than this many units say little about pace: VieNeu spends ~0.5 s
 * per syllable on 1–2-syllable clips (lead-in and release) against ~0.28 s on
 * 5+, so short clips would drag the median down.
 */
export const MIN_SAMPLE_UNITS = 4;
/** Rates outside this band are engine failures, not pace (VieNeu once read a 6-syllable line for 24 s). */
const PLAUSIBLE_RATE = { min: 1, max: 9 };

/** Per-clip rates (units/s) worth learning from; failures and short clips dropped. */
export function clipRates(samples: readonly VoiceRateSample[], targetLanguage: string): number[] {
  const rates: number[] = [];
  for (const s of samples) {
    const units = countSpeechUnits(s.text, targetLanguage);
    if (units < MIN_SAMPLE_UNITS || !(s.durationMs >= 800)) continue;
    const rate = units / (s.durationMs / 1000);
    if (rate >= PLAUSIBLE_RATE.min && rate <= PLAUSIBLE_RATE.max) rates.push(rate);
  }
  return rates;
}

/** Median (robust to the odd hallucinated clip); undefined for no values. */
export function robustMedian(values: readonly number[]): number | undefined {
  const sorted = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (sorted.length === 0) return undefined;
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/** Fewest samples before a measured rate replaces the engine default. */
export const MIN_SAMPLES_FOR_RATE = 12;
/** Most recent samples kept per voice (old ones age out as the voice/engine changes). */
export const MAX_SAMPLES_PER_VOICE = 300;

/** Identity of a voice for rate purposes: engine, voice, language. */
export function voiceRateKey(ttsProviderId: string, voiceId: string | undefined, targetLanguage: string): string {
  return `${ttsProviderId}|${voiceId ?? ''}|${baseLanguage(targetLanguage)}`;
}

/** Where measured voice rates live (per voice key). Injected; tests use memory. */
export interface VoiceRateBook {
  /** Robust median of the stored samples, once there are enough of them. */
  rate(key: string): Promise<number | undefined>;
  /** Append freshly measured per-clip rates. */
  record(key: string, rates: readonly number[]): Promise<void>;
}

/** Keep the newest samples, oldest dropped first. Pure. */
export function mergeSamples(existing: readonly number[], fresh: readonly number[], cap = MAX_SAMPLES_PER_VOICE): number[] {
  const all = [...existing, ...fresh].filter((v) => Number.isFinite(v) && v > 0);
  return all.slice(Math.max(0, all.length - cap));
}

/**
 * A rate measured on purpose, before a dub: the voice read a few calibration
 * lines (see {@link CALIBRATION_LINES}). Kept apart from the dub-clip samples:
 * it stands in only until those reach {@link MIN_SAMPLES_FOR_RATE}.
 */
export interface VoiceCalibration {
  /** Median units/s of the calibration clips. */
  perSecond: number;
  /** Per-clip rates it is the median of. */
  samples: number[];
  at: string;
}

/** Optional calibration side of a {@link VoiceRateBook} (the file book has it; test fakes may not). */
export interface CalibratingVoiceRateBook extends VoiceRateBook {
  calibration(key: string): Promise<VoiceCalibration | undefined>;
  recordCalibration(key: string, rates: readonly number[]): Promise<VoiceCalibration | undefined>;
}

/** Does this book keep calibrations? */
export function canCalibrate(book: VoiceRateBook | undefined): book is CalibratingVoiceRateBook {
  return (
    book !== undefined &&
    typeof (book as Partial<CalibratingVoiceRateBook>).calibration === 'function' &&
    typeof (book as Partial<CalibratingVoiceRateBook>).recordCalibration === 'function'
  );
}

/** Fewest calibration clips whose median is trusted. */
export const MIN_CALIBRATION_SAMPLES = 3;

interface VoiceRateFile {
  version: 1;
  voices: Record<string, { samples: number[]; updatedAt: string; calibration?: VoiceCalibration }>;
}

/**
 * {@link VoiceRateBook} persisted as one JSON file (`<configDir>/voice_rates.json`).
 * Writes are atomic (temp + renameReplacing) and serialized in-process, so two
 * dubs finishing alignment together cannot interleave a read-modify-write —
 * provided they share ONE book per file ({@link voiceRateBookFor}): each dub
 * used to get its own instance, whose queue ordered only its own writes.
 */
export class FileVoiceRateBook implements CalibratingVoiceRateBook {
  private queue: Promise<unknown> = Promise.resolve();

  constructor(private readonly filePath: string) {}

  /**
   * The file, or an empty book when it is missing or unparseable (it is a
   * cache of measurements). Any other read error throws: treated as empty, a
   * transient one (Defender holding the file) made the next write replace
   * every voice's history with one dub's samples.
   */
  private async load(): Promise<VoiceRateFile> {
    let raw: string;
    try {
      raw = await fsp.readFile(this.filePath, 'utf8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return { version: 1, voices: {} };
      throw err;
    }
    try {
      const parsed = JSON.parse(raw) as Partial<VoiceRateFile>;
      if (parsed && typeof parsed === 'object' && parsed.voices && typeof parsed.voices === 'object') {
        return { version: 1, voices: parsed.voices };
      }
    } catch {
      /* corrupt: start over */
    }
    return { version: 1, voices: {} };
  }

  async rate(key: string): Promise<number | undefined> {
    const file = await this.load();
    const samples = file.voices[key]?.samples ?? [];
    return samples.length >= MIN_SAMPLES_FOR_RATE ? robustMedian(samples) : undefined;
  }

  record(key: string, rates: readonly number[]): Promise<void> {
    if (rates.length === 0) return Promise.resolve();
    const run = this.queue.then(async () => {
      const file = await this.load();
      const samples = mergeSamples(file.voices[key]?.samples ?? [], rates);
      const calibration = file.voices[key]?.calibration;
      file.voices[key] = { samples, updatedAt: new Date().toISOString(), ...(calibration ? { calibration } : {}) };
      await writeJsonAtomic(this.filePath, file);
    });
    this.queue = run.catch(() => undefined);
    return run;
  }

  async calibration(key: string): Promise<VoiceCalibration | undefined> {
    const file = await this.load();
    const c = file.voices[key]?.calibration;
    return c && Number.isFinite(c.perSecond) && c.perSecond > 0 ? c : undefined;
  }

  /** Keep a calibration (its median), replacing an older one; undefined when the clips were too few. */
  recordCalibration(key: string, rates: readonly number[]): Promise<VoiceCalibration | undefined> {
    const clean = rates.filter((r) => Number.isFinite(r) && r > 0);
    const perSecond = clean.length >= MIN_CALIBRATION_SAMPLES ? robustMedian(clean) : undefined;
    if (perSecond === undefined) return Promise.resolve(undefined);
    const calibration: VoiceCalibration = { perSecond, samples: clean, at: new Date().toISOString() };
    const run = this.queue.then(async () => {
      const file = await this.load();
      const entry = file.voices[key];
      file.voices[key] = { samples: entry?.samples ?? [], updatedAt: new Date().toISOString(), calibration };
      await writeJsonAtomic(this.filePath, file);
      return calibration;
    });
    this.queue = run.catch(() => undefined);
    return run;
  }
}

/** File name of the measured-rate book under the app's config dir. */
export const VOICE_RATES_FILE = 'voice_rates.json';

const booksByFile = new Map<string, FileVoiceRateBook>();

/** The app's rate book, `<configDir>/voice_rates.json`: one instance per file, shared by every dub. */
export function voiceRateBookFor(configDir: string): FileVoiceRateBook {
  const file = path.resolve(configDir, VOICE_RATES_FILE);
  let book = booksByFile.get(file);
  if (!book) {
    book = new FileVoiceRateBook(file);
    booksByFile.set(file, book);
  }
  return book;
}

/** The rate to budget a voice with, and where it came from (for the log). */
export interface ResolvedVoiceRate {
  perSecond?: number;
  source: 'measured' | 'calibrated' | 'source-tempo' | 'engine-default' | 'language-default';
}

/**
 * The rate to budget a voice with, best evidence first:
 *  1. `measured` — the median of its dub clips, once there are
 *     {@link MIN_SAMPLES_FOR_RATE} of them;
 *  2. `calibrated` — the calibration lines it read before a dub
 *     (runner.calibrateVoiceRate);
 *  3. `source-tempo` — for a CLONED voice only, the engine default scaled by
 *     how fast the original speaker talks ({@link sourceTempoFactor}): a
 *     clone copies the pace of its reference, a stock voice does not;
 *  4. the engine default, else none (the language default).
 */
export async function resolveVoiceRate(
  book: VoiceRateBook | undefined,
  ttsProviderId: string | undefined,
  voiceId: string | undefined,
  targetLanguage: string,
  opts: { sourceTempo?: number } = {},
): Promise<ResolvedVoiceRate> {
  if (book && ttsProviderId) {
    const key = voiceRateKey(ttsProviderId, voiceId, targetLanguage);
    const measured = await book.rate(key).catch(() => undefined);
    if (measured !== undefined) return { perSecond: measured, source: 'measured' };
    if (canCalibrate(book)) {
      const calibrated = await book.calibration(key).catch(() => undefined);
      if (calibrated) return { perSecond: calibrated.perSecond, source: 'calibrated' };
    }
  }
  const engine = defaultVoiceRate(ttsProviderId, targetLanguage);
  if (engine !== undefined && opts.sourceTempo !== undefined && isVoiceProfileId(voiceId)) {
    return { perSecond: engine * opts.sourceTempo, source: 'source-tempo' };
  }
  if (engine !== undefined) return { perSecond: engine, source: 'engine-default' };
  return { source: 'language-default' };
}

// ---- The original speaker's tempo ------------------------------------------------

/** A transcript line with recognizer word timings (AssemblyAI, Whisper words, ...). */
export interface TimedWordsLine {
  words?: readonly { word: string; startMs: number; endMs: number; confidence?: number }[];
}

/** A pause inside a line longer than this is a breath, not speech. */
const TEMPO_PAUSE_MS = 250;
/** Fewest words and speech seconds a tempo is computed from. */
const MIN_TEMPO_WORDS = 20;
const MIN_TEMPO_SPEECH_MS = 5_000;
/**
 * How far the source tempo may move a clone's default rate. The two are in
 * different units (English words/s, Vietnamese syllables/s) and do not convert;
 * only the speaker's pace RELATIVE to the language's ordinary pace carries
 * over, and only partly, so the factor is clamped.
 */
export const SOURCE_TEMPO_CLAMP = { min: 0.85, max: 1.35 } as const;

/**
 * How fast the original speaker talks, from the recognizer's word timings:
 * units of the source language (words; Chinese/Japanese characters) per second
 * of SPEECH (pauses over {@link TEMPO_PAUSE_MS} inside a line and every gap
 * between lines left out). Undefined without enough timed words. Pure.
 */
export function sourceSpeechTempo(lines: readonly TimedWordsLine[], sourceLanguage: string): number | undefined {
  let units = 0;
  let speechMs = 0;
  for (const line of lines) {
    const words = (line.words ?? []).filter((w) => Number.isFinite(w.startMs) && Number.isFinite(w.endMs) && w.endMs >= w.startMs);
    if (words.length === 0) continue;
    units += countSpeechUnits(words.map((w) => w.word).join(' '), sourceLanguage);
    let at = words[0]!.startMs;
    let span = 0;
    for (const w of words) {
      const gap = w.startMs - at;
      span += (gap > TEMPO_PAUSE_MS ? 0 : Math.max(0, gap)) + (w.endMs - w.startMs);
      at = w.endMs;
    }
    speechMs += span;
  }
  if (units < MIN_TEMPO_WORDS || speechMs < MIN_TEMPO_SPEECH_MS) return undefined;
  return units / (speechMs / 1000);
}

/**
 * The speaker's pace relative to their language's ordinary pace
 * (@videodubber/shared languageSpeechRate), clamped to
 * {@link SOURCE_TEMPO_CLAMP}: the prior a cloned voice's rate is scaled by
 * until the voice has been calibrated. Undefined without a tempo. Pure.
 */
export function sourceTempoFactor(lines: readonly TimedWordsLine[], sourceLanguage: string): number | undefined {
  const tempo = sourceSpeechTempo(lines, sourceLanguage);
  if (tempo === undefined) return undefined;
  const ordinary = languageSpeechRate(sourceLanguage).perSecond;
  return Math.min(SOURCE_TEMPO_CLAMP.max, Math.max(SOURCE_TEMPO_CLAMP.min, tempo / ordinary));
}

// ---- Calibration lines -------------------------------------------------------------

/**
 * What a voice reads to be calibrated before its first dub: ordinary spoken
 * sentences of 12-16 units, narration and dialogue mixed, no names or numbers
 * (an engine reads those at its own pace). Measured on dub clips alone, a new
 * clone was budgeted at the engine default for its first 12 clips: on the
 * 2026-12-07 short (VieNeu clone of a fast narrator) that was every line of
 * the dub.
 */
export const CALIBRATION_LINES: Readonly<Record<string, readonly string[]>> = {
  vi: [
    'Sáng hôm ấy trời còn mờ sương, cả ngôi làng vẫn chìm trong im lặng.',
    'Anh ấy đứng lặng một lúc lâu rồi mới quay sang hỏi người bạn bên cạnh.',
    'Không ai ngờ rằng chỉ một quyết định nhỏ lại thay đổi mọi thứ về sau.',
    'Chúng ta phải đi ngay bây giờ, nếu chậm thêm chút nữa thì sẽ không kịp.',
    'Cô ấy mỉm cười, nhẹ nhàng đặt chiếc cốc xuống bàn rồi bắt đầu kể chuyện.',
  ],
  en: [
    'That morning the whole village was still quiet under a thin layer of fog.',
    'He stood there for a long moment before he finally turned to his friend.',
    'Nobody expected that one small decision would end up changing everything.',
    'We have to leave right now, because if we wait any longer we will be too late.',
    'She smiled, set the cup down on the table, and slowly began to tell the story.',
  ],
  ko: [
    '그날 아침에는 옅은 안개가 마을을 덮고 있어서 거리가 평소보다 훨씬 조용했습니다.',
    '우리는 지금 출발해야 해요. 여기서 조금만 더 기다리면 약속 시간에 늦을 거예요.',
    '그녀는 미소를 지으며 컵을 탁자 위에 내려놓고 지난 이야기를 천천히 들려주었습니다.',
  ],
  ja: [
    'その朝は村全体が薄い霧に包まれ、通りはいつもよりずっと静かでした。',
    'そろそろ出発しましょう。ここでもう少し待っていたら、約束の時間に遅れてしまいます。',
    '彼女はほほえみながらカップをテーブルに置き、ゆっくりと昔の話を始めました。',
  ],
  es: [
    'Aquella mañana el pueblo seguía en silencio, cubierto por una fina capa de niebla.',
    'Tenemos que salir ahora mismo, porque si esperamos un poco más llegaremos tarde.',
    'Ella sonrió, dejó la taza sobre la mesa y empezó a contar su historia.',
  ],
  fr: [
    'Ce matin-là, le village était encore silencieux sous une fine couche de brouillard.',
    'Il faut partir tout de suite, sinon nous allons arriver en retard au rendez-vous.',
    'Elle a souri, posé sa tasse sur la table et commencé à raconter son histoire.',
  ],
  de: [
    'An diesem Morgen lag das ganze Dorf noch ganz still unter einer dünnen Nebelschicht.',
    'Wir müssen jetzt los, sonst kommen wir zu spät, wenn wir noch länger warten.',
    'Sie lächelte, stellte die Tasse auf den Tisch und begann langsam zu erzählen.',
  ],
  it: [
    'Quella mattina il paese era ancora immerso nel silenzio, sotto un velo di nebbia.',
    'Dobbiamo partire subito, perché se aspettiamo ancora un po’ arriveremo in ritardo.',
    'Lei sorrise, posò la tazza sul tavolo e cominciò a raccontare la sua storia.',
  ],
  pt: [
    'Naquela manhã, a aldeia ainda estava em silêncio, coberta por uma fina camada de neblina.',
    'Temos de sair agora, porque se esperarmos mais um pouco vamos chegar atrasados.',
    'Ela sorriu, pousou a xícara na mesa e começou a contar a sua história.',
  ],
  ar: [
    'في ذلك الصباح كان الضباب يغطي القرية، وكانت الشوارع أهدأ من المعتاد.',
    'علينا أن نغادر الآن، لأننا إذا انتظرنا أكثر فسنتأخر عن الموعد.',
    'ابتسمت ووضعت الكوب على الطاولة، ثم بدأت تروي ما حدث بالأمس.',
  ],
  hi: [
    'उस सुबह गाँव पर हल्की धुंध छाई थी और गलियाँ रोज़ से ज़्यादा शांत थीं।',
    'हमें अभी निकलना होगा, क्योंकि थोड़ी देर और रुके तो समय पर नहीं पहुँच पाएँगे।',
    'उसने मुस्कराकर कप मेज़ पर रखा और धीरे-धीरे अपनी कहानी सुनाने लगी।',
  ],
  id: [
    'Pagi itu kabut tipis menyelimuti desa, dan jalanan lebih sepi dari biasanya.',
    'Kita harus berangkat sekarang, karena kalau menunggu lebih lama kita akan terlambat.',
    'Dia tersenyum, meletakkan cangkir di atas meja, lalu mulai bercerita dengan tenang.',
  ],
  nl: [
    'Die ochtend hing er een dunne mist over het dorp en waren de straten stiller dan anders.',
    'We moeten nu vertrekken, want als we nog even wachten komen we te laat.',
    'Ze glimlachte, zette haar kopje op tafel en begon rustig haar verhaal te vertellen.',
  ],
  pl: [
    'Tego ranka nad wioską unosiła się lekka mgła, a na ulicach było ciszej niż zwykle.',
    'Musimy już wychodzić, bo jeśli zaczekamy jeszcze chwilę, spóźnimy się na spotkanie.',
    'Uśmiechnęła się, postawiła filiżankę na stole i zaczęła spokojnie opowiadać swoją historię.',
  ],
  ru: [
    'В то утро над деревней стоял лёгкий туман, и на улицах было тише обычного.',
    'Нам надо выходить сейчас, иначе, если ещё немного подождём, мы опоздаем на встречу.',
    'Она улыбнулась, поставила чашку на стол и начала неторопливо рассказывать свою историю.',
  ],
  tr: [
    'O sabah köyün üstünde ince bir sis vardı ve sokaklar her zamankinden daha sessizdi.',
    'Şimdi yola çıkmalıyız, çünkü biraz daha beklersek buluşmaya geç kalacağız.',
    'Gülümsedi, fincanı masaya bıraktı ve başından geçenleri sakin bir sesle anlatmaya başladı.',
  ],
  zh: [
    '那天早晨，薄雾笼罩着整个村庄，街道比平时安静了许多。',
    '我们现在就得出发，再等一会儿的话，见面就要迟到了。',
    '她微微一笑，把杯子放到桌上，慢慢讲起了昨天发生的事。',
  ],
};

/** The calibration lines for a language, when there are any. */
export function calibrationLinesFor(targetLanguage: string): readonly string[] | undefined {
  return CALIBRATION_LINES[baseLanguage(targetLanguage)];
}
