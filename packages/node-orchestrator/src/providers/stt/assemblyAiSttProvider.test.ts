import { describe, expect, it } from 'vitest';
import { mapAssemblyAiSegments } from './assemblyAiSttProvider.js';

describe('mapAssemblyAiSegments', () => {
  it('maps utterances, speakers, confidence and word timestamps to the shared contract', () => {
    const result = mapAssemblyAiSegments({
      language_code: 'vi',
      audio_duration: 4.25,
      utterances: [
        {
          text: 'Xin chào.',
          start: 120,
          end: 1_840,
          speaker: 'A',
          confidence: 0.98,
          words: [
            { text: 'Xin', start: 120, end: 620, confidence: 0.99 },
            { text: 'chào.', start: 700, end: 1_840, confidence: 0.97 },
          ],
        },
      ],
    });

    expect(result).toEqual([
      {
        id: 'seg_0001',
        index: 0,
        startMs: 120,
        endMs: 1840,
        sourceText: 'Xin chào.',
        speakerId: 'speaker_A',
        confidence: 0.98,
        words: [
          { word: 'Xin', startMs: 120, endMs: 620, confidence: 0.99 },
          { word: 'chào.', startMs: 700, endMs: 1840, confidence: 0.97 },
        ],
      },
    ]);
  });

  it('falls back to one timed segment when utterances are unavailable', () => {
    expect(
      mapAssemblyAiSegments({
        words: [
          { text: 'Hello', start: 0, end: 500 },
          { text: 'world', start: 600, end: 1_200 },
        ],
      }),
    ).toMatchObject([{ sourceText: 'Hello world', startMs: 0, endMs: 1200 }]);
  });

  it('splits a long single-speaker utterance into timed subtitle-sized segments', () => {
    const words = Array.from({ length: 30 }, (_, index) => ({
      text: `word${index + 1}${index === 13 || index === 27 ? '.' : ''}`,
      start: index * 500,
      end: index * 500 + 350,
    }));
    const result = mapAssemblyAiSegments({
      utterances: [
        { text: words.map((word) => word.text).join(' '), start: 0, end: 14_850, words },
      ],
    });

    expect(result.length).toBeGreaterThan(2);
    expect(result.map((segment) => segment.sourceText)).toEqual([
      words
        .slice(0, 14)
        .map((word) => word.text)
        .join(' '),
      words
        .slice(14, 28)
        .map((word) => word.text)
        .join(' '),
      words
        .slice(28)
        .map((word) => word.text)
        .join(' '),
    ]);
    expect(result[0]).toMatchObject({ startMs: 0, endMs: 6_850 });
    expect(result.at(-1)).toMatchObject({ startMs: 14_000, endMs: 14_850 });
  });

  /** Words of `text` timed back to back from `startMs`, `msPerWord` each (gap 40 ms). */
  function timed(
    text: string,
    startMs = 0,
    msPerWord = 300,
  ): { text: string; start: number; end: number }[] {
    return text
      .split(' ')
      .map((w, i) => ({
        text: w,
        start: startMs + i * msPerWord,
        end: startMs + i * msPerWord + msPerWord - 40,
      }));
  }
  function pieces(text: string, msPerWord?: number): string[] {
    const words = timed(text, 0, msPerWord);
    return mapAssemblyAiSegments({
      utterances: [{ text, start: 0, end: words.at(-1)!.end, speaker: 'A', words }],
    }).map((s) => s.sourceText);
  }

  it('cuts a long sentence at its clause, not at the 14th word (narrated short, 2026-12-07)', () => {
    // The first version cut "…down the hill, an army is" | "marching straight for his fort."
    expect(
      pieces(
        'He drilled 82 holes into the wood because down the hill, an army is marching straight for his fort.',
      ),
    ).toEqual([
      'He drilled 82 holes into the wood because down the hill,',
      'an army is marching straight for his fort.',
    ]);
    // …and "…goes something long" | "and thin wrapped in paper": "long and thin" stays together.
    expect(
      pieces(
        'He bolts the wood onto a cart, and into every hole goes something long and thin wrapped in paper, each with a string.',
      ),
    ).toEqual([
      'He bolts the wood onto a cart,',
      'and into every hole goes something long and thin wrapped in paper,',
      'each with a string.',
    ]);
  });

  it('keeps a clause-less sentence whole up to the hard ceiling', () => {
    // 18 words, no comma: over the 14-word soft limit, within the 22-word ceiling.
    const text =
      'so he throws his coat over the cart and lies on top of it like a human umbrella tonight.';
    expect(pieces(text)).toEqual([text]);
  });

  it('never leaves a clause cut with fewer than three words on a side', () => {
    const out = pieces(
      'That night, it pours, so he throws his coat over the cart and lies on top of it like a human umbrella.',
    );
    expect(out[0]).toBe('That night, it pours,');
    expect(out.every((p) => p.split(' ').length >= 3)).toBe(true);
  });

  it('cuts a run-on past the ceiling at its longest pause', () => {
    const words = timed(Array.from({ length: 30 }, (_, i) => `w${i + 1}`).join(' '));
    // A 500 ms breath after w12.
    for (const w of words.slice(12)) {
      w.start += 500;
      w.end += 500;
    }
    const out = mapAssemblyAiSegments({
      utterances: [{ text: '', start: 0, end: words.at(-1)!.end, words }],
    });
    expect(out[0]!.sourceText.split(' ')).toHaveLength(12);
    expect(out.every((s) => (s.words?.length ?? 0) <= 22)).toBe(true);
  });
});
