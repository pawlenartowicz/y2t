import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readDuration, readRange } from '../audio.js';

/** A 48 kHz WAV: silence, then a tone in the given channels. */
function wav(silentSeconds, toneSeconds, { frequency = 440, channels = 2, playing = [0, 1] } = {}) {
  const rate = 48000;
  const frames = (silentSeconds + toneSeconds) * rate;
  const frameBytes = channels * 2;
  const view = new DataView(new ArrayBuffer(44 + frames * frameBytes));
  const ascii = (offset, text) => [...text].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  ascii(0, 'RIFF');
  view.setUint32(4, 36 + frames * frameBytes, true);
  ascii(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, channels, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * frameBytes, true);
  view.setUint16(32, frameBytes, true);
  view.setUint16(34, 16, true);
  ascii(36, 'data');
  view.setUint32(40, frames * frameBytes, true);
  for (let i = silentSeconds * rate; i < frames; i++) {
    const sample = Math.round(16000 * Math.sin((2 * Math.PI * frequency * i) / rate));
    for (const channel of playing) view.setInt16(44 + i * frameBytes + channel * 2, sample, true);
  }
  return new File([view.buffer], 'tone.wav');
}

const loudness = (samples) => Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length);
const TONE = 16000 / 32768 / Math.SQRT2;

test('reads only the range, as 16 kHz mono', async () => {
  const audio = await readRange(wav(10, 5), 9.5, 12.5);
  assert.equal(audio.length, 48000);
  assert.ok(loudness(audio.subarray(0, 7900)) < 0.001);
  assert.ok(Math.abs(loudness(audio.subarray(8100)) - TONE) < 0.01);
});
test('gives zeros after the end of the recording', async () => {
  const audio = await readRange(wav(0, 2), 1, 4);
  assert.equal(audio.length, 48000);
  assert.ok(Math.abs(loudness(audio.subarray(0, 15900)) - TONE) < 0.01);
  assert.equal(loudness(audio.subarray(16100)), 0);
});
test('hears every channel of a recording with many channels', async () => {
  for (const channels of [3, 8]) {
    const audio = await readRange(wav(0, 1, { channels, playing: [2] }), 0, 1);
    assert.ok(loudness(audio) > TONE / 3, `${channels} channels`);
  }
});
test('removes sound too high for 16 kHz instead of folding it into the speech', async () => {
  const audio = await readRange(wav(0, 1, { frequency: 10000 }), 0, 1);
  assert.ok(loudness(audio.subarray(800, 15200)) < TONE / 100);
});
test('keeps the high part of speech', async () => {
  const audio = await readRange(wav(0, 1, { frequency: 6000 }), 0, 1);
  assert.ok(Math.abs(loudness(audio) - TONE) < 0.02);
});
test('stops reading when told to', async () => {
  const stop = new AbortController();
  const reading = readRange(wav(0, 5), 0, 5, stop.signal);
  stop.abort();
  await assert.rejects(reading, { name: 'AbortError' });
});
test('gives only zeros for a range after the end', async () => {
  assert.equal(loudness(await readRange(wav(0, 2), 3, 4)), 0);
});
test('a file without audio gives a readable message', async () => {
  await assert.rejects(readRange(new File(['just text'], 'notes.mp3'), 0, 1), {
    message: 'This file has no audio that the browser can read.',
  });
});
test('readDuration gives the length in seconds', async () => {
  assert.equal(await readDuration(wav(1, 2)), 3);
});
