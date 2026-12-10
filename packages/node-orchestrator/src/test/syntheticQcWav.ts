/** Local generated signal only: no samples of real speech or external files. */
export function syntheticQcWav(
  durationMs: number,
  sample: (ms: number, channel: number) => number = () => 0,
  rate = 16000,
  channels = 1,
): Buffer {
  const frames = Math.round((durationMs * rate) / 1000);
  const data = Buffer.alloc(44 + frames * channels * 2);
  data.write('RIFF');
  data.writeUInt32LE(data.length - 8, 4);
  data.write('WAVEfmt ', 8);
  data.writeUInt32LE(16, 16);
  data.writeUInt16LE(1, 20);
  data.writeUInt16LE(channels, 22);
  data.writeUInt32LE(rate, 24);
  data.writeUInt32LE(rate * channels * 2, 28);
  data.writeUInt16LE(channels * 2, 32);
  data.writeUInt16LE(16, 34);
  data.write('data', 36);
  data.writeUInt32LE(data.length - 44, 40);
  for (let i = 0; i < frames; i++)
    for (let c = 0; c < channels; c++) {
      data.writeInt16LE(
        Math.round(Math.min(1, Math.max(-1, sample((i * 1000) / rate, c))) * 32767),
        44 + (i * channels + c) * 2,
      );
    }
  return data;
}
