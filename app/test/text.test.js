import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  checkRange,
  formatTime,
  parseTime,
  sameChoices,
  sameFile,
  skipSilence,
  speakerName,
  wordsToKeep,
  wordsToLines,
} from '../text.js';

const words = (...list) => list.map(([text, end]) => ({ text, timestamp: [end - 0.5, end] }));

test('keeps up to the last finished sentence', () => {
  assert.equal(wordsToKeep(words([' One.', 5], [' Two.', 20], [' Three', 29]), 30), 2);
  assert.equal(wordsToKeep(words([' "Two."', 20], [' Three', 29]), 30), 1);
});
test('a question ends a sentence in every language, a semicolon only in Greek', () => {
  for (const [first, kept] of [[' هنا؟', 1], [' «εδώ»;', 1], [' εδώ;', 1], [' here;', 2]]) {
    assert.equal(wordsToKeep(words([first, 20], [' b', 25], [' c', 30]), 30), kept, first);
  }
});
test('keeps everything when the window ends with a sentence', () => {
  assert.equal(wordsToKeep(words([' One', 3], [' two.', 4]), 30), 2);
});
test('drops only the last word when the last sentence ended early', () => {
  assert.equal(wordsToKeep(words([' One.', 5], [' two', 20], [' thr', 30]), 30), 2);
});
test('a sentence that ends with the window may be cut', () => {
  assert.equal(wordsToKeep(words([' One.', 20], [' Two.', 29.6]), 30), 1);
  assert.equal(wordsToKeep(words([' One', 20], [' two.', 29.6]), 30), 1);
});
test('silence keeps nothing', () => {
  assert.equal(wordsToKeep([], 30), 0);
});

test('parseTime reads seconds, minutes and hours', () => {
  assert.equal(parseTime('45'), 45);
  assert.equal(parseTime(' 1:05 '), 65);
  assert.equal(parseTime('90:00'), 5400);
  assert.equal(parseTime('1:12:40'), 4360);
});
test('parseTime gives NaN for anything else', () => {
  for (const text of ['', 'abc', '1:5', '1:75', '1:60:00', '1:2:3:4', '-5', '1.5']) {
    assert.ok(Number.isNaN(parseTime(text)), text);
  }
});
test('formatTime rounds down to a whole second', () => {
  assert.equal(formatTime(0), '0:00:00');
  assert.equal(formatTime(65.99), '0:01:05');
  assert.equal(formatTime(36000), '10:00:00');
});
test('checkRange accepts "to" up to the duration rounded up', () => {
  assert.equal(checkRange(0, 13, 12.3), null);
  assert.match(checkRange(0, 14, 12.3), /after the end.*0:00:13/);
});
test('checkRange rejects bad times and an empty range', () => {
  assert.match(checkRange(NaN, 5, 10), /time/);
  assert.match(checkRange(0, NaN, 10), /time/);
  assert.match(checkRange(5, 5, 10), /before/);
  assert.match(checkRange(6, 5, 10), /before/);
});

const RATE = 16000;
const tone = (seconds) => Float32Array.from({ length: seconds * RATE }, (_, i) => 0.1 * Math.sin(i / 5));

test('skipSilence stops 0.1 seconds before the sound', () => {
  const audio = new Float32Array(5 * RATE);
  audio.set(tone(2), 3 * RATE);
  assert.equal(skipSilence(audio, 0), 2.9 * RATE);
});
test('skipSilence does not skip quiet speech', () => {
  assert.equal(skipSilence(tone(2).map((v) => v / 100), 0), 0);
});
test('skipSilence never goes back when there is sound from the start', () => {
  assert.equal(skipSilence(tone(2), 0), 0);
  assert.equal(skipSilence(tone(2), 8000), 8000);
});
test('skipSilence goes to the end when there is only silence', () => {
  assert.equal(skipSilence(new Float32Array(20000), 100), 20000);
});

const word = (text, start, end, speaker) => ({ text, start, end, speaker });

test('wordsToLines starts a line after a sentence', () => {
  assert.deepEqual(wordsToLines([word(' One', 600, 601), word(' two.', 601, 602), word(' Three', 602, 603)]), [
    { start: 600, speaker: undefined, text: 'One two.' },
    { start: 602, speaker: undefined, text: 'Three' },
  ]);
});
test('wordsToLines starts a line after a pause of 1 second', () => {
  const lines = wordsToLines([word(' a', 0, 1), word(' b', 1.9, 2), word(' c', 3, 4)]);
  assert.deepEqual(lines.map((line) => line.text), ['a b', 'c']);
});
test('wordsToLines starts a line when the speaker changes', () => {
  const lines = wordsToLines([word(' a', 0, 1, 1), word(' b', 1, 2, 2), word(' c', 2, 3, 2)]);
  assert.deepEqual(lines.map((line) => [line.speaker, line.text]), [[1, 'a'], [2, 'b c']]);
});
test('wordsToLines by speaker starts a line only when the speaker changes', () => {
  const lines = wordsToLines([word(' One.', 0, 1, 1), word(' Two', 5, 6, 1), word(' three.', 6, 7, 2)], true);
  assert.deepEqual(lines, [
    { start: 0, speaker: 1, text: 'One. Two' },
    { start: 6, speaker: 2, text: 'three.' },
  ]);
});

test('speakerName uses the typed name, or the number when there is none', () => {
  assert.equal(speakerName(2, ['Anna', ' Marek ']), 'Marek');
  assert.equal(speakerName(1, ['  ']), 'Speaker 1');
  assert.equal(speakerName(3, ['Anna']), 'Speaker 3');
});

const file = (name) => ({ name, size: 10, lastModified: 5 });

test('sameFile knows a file that was chosen again', () => {
  assert.ok(sameFile(file('a.mp3'), file('a.mp3')));
  assert.ok(!sameFile(file('a.mp3'), file('b.mp3')));
  assert.ok(!sameFile(file('a.mp3'), { ...file('a.mp3'), lastModified: 6 }));
  assert.ok(!sameFile(undefined, file('a.mp3')));
});
test('sameChoices sees every choice that changes the text, and nothing else', () => {
  const choices = { file: file('a.mp3'), from: 0, to: 60, language: 'en', speakers: 2 };
  assert.ok(sameChoices(choices, { ...choices, file: file('a.mp3'), names: ['Anna'] }));
  const others = { file: file('b.mp3'), from: 1, to: NaN, language: 'pl', speakers: 3 };
  for (const [key, value] of Object.entries(others)) assert.ok(!sameChoices(choices, { ...choices, [key]: value }), key);
});
