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
});
