import assert from 'node:assert/strict';
import { test } from 'node:test';
import { transcribe } from '../transcribe.js';

const RATE = 16000;

/** Audio with sound everywhere except in the silent spans, given in seconds. */
function recording(seconds, ...silent) {
  const audio = new Float32Array(seconds * RATE).fill(0.1);
  for (const [from, to] of silent) audio.fill(0, from * RATE, to * RATE);
  return audio;
}

/** Runs `transcribe` with an engine that answers each call with the next list of [text, end]. */
async function run(audio, ...windows) {
  const heard = []; // where each window starts and ends, in seconds
  const words = [];
  const done = [];
  const engine = {
    async transcribe(samples) {
      heard.push([samples.byteOffset / 4 / RATE, (samples.byteOffset / 4 + samples.length) / RATE]);
      const list = windows[heard.length - 1] ?? [];
      return { words: list.map(([text, end]) => ({ text, timestamp: [end - 0.5, end] })) };
    },
  };
  await transcribe(engine, audio, 'en', (more, part) => {
    words.push(...more);
    done.push(part);
  });
  return { heard, words, done };
}

test('the next window starts after the last finished sentence', async () => {
  const { heard, words, done } = await run(recording(50), [[' One.', 20], [' Two', 29]], [[' Two.', 9]]);
  assert.deepEqual(heard, [[0, 30], [20, 50]]);
  assert.deepEqual(words, [{ text: ' One.', start: 19.5, end: 20 }, { text: ' Two.', start: 28.5, end: 29 }]);
  assert.deepEqual(done, [0.4, 1]);
});

test('silence before a window is skipped', async () => {
  const { heard } = await run(recording(80, [0, 10], [30, 45]), [[' One.', 21]]);
  assert.deepEqual(heard, [[9.9, 39.9], [44.9, 74.9], [74.9, 80]]);
});

test('silent audio is not transcribed', async () => {
  assert.deepEqual((await run(recording(40, [0, 40]))).heard, []);
});

test('a window that hardly advances counts as done', async () => {
  const { heard, words } = await run(recording(40), [[' Hm.', 0.5]]);
  assert.deepEqual(heard, [[0, 30], [30, 40]]);
  assert.equal(words.length, 1);
});
