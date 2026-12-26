import assert from 'node:assert/strict';
import { test } from 'node:test';
import { assignSpeakers, findTurns, groupSpeakers, labelWords } from '../speakers.js';

const segment = (id, start, end) => ({ id, start, end });

test('findTurns keeps a turn going through a short pause', () => {
  assert.deepEqual(findTurns([segment(1, 0, 2), segment(0, 2, 2.4), segment(1, 2.4, 5)]), [
    { start: 0, end: 5, clean: [[0, 2], [2.4, 5]] },
  ]);
});
test('findTurns ends a turn at a long pause, because the model can give the next speaker the same number', () => {
  assert.deepEqual(findTurns([segment(1, 0, 2), segment(0, 2, 4), segment(1, 4, 5)]), [
    { start: 0, end: 2, clean: [[0, 2]] },
    { start: 4, end: 5, clean: [[4, 5]] },
  ]);
});
test('findTurns ends a turn when somebody else speaks alone', () => {
  assert.deepEqual(findTurns([segment(1, 0, 2), segment(2, 2, 3), segment(1, 3, 5)]), [
    { start: 0, end: 2, clean: [[0, 2]] },
    { start: 2, end: 3, clean: [[2, 3]] },
    { start: 3, end: 5, clean: [[3, 5]] },
  ]);
});
test('findTurns leaves overlapping speech out of the clean parts', () => {
  // 5 means that speakers 1 and 3 talk at once
  assert.deepEqual(findTurns([segment(1, 0, 2), segment(5, 2, 3), segment(3, 3, 5)]), [
    { start: 0, end: 3, clean: [[0, 2]] },
    { start: 2, end: 5, clean: [[3, 5]] },
  ]);
});

/** A made-up fingerprint that points mostly along one axis. */
const print = (axis, noise = 0) => Float32Array.from({ length: 4 }, (_, i) => (i === axis ? 5 : noise * (i + 1)));

test('groupSpeakers numbers the groups in the order they first talk', () => {
  const prints = [print(2), print(0, 0.1), print(2, 0.2), print(1), print(0), print(1, 0.1)];
  assert.deepEqual(groupSpeakers(prints, 3), [1, 2, 1, 3, 2, 3]);
});
test('groupSpeakers finds a speaker who talks only once', () => {
  const prints = [print(0), print(0, 0.1), print(0, 0.2), print(0, 0.3), print(3)];
  assert.deepEqual(groupSpeakers(prints, 2), [1, 1, 1, 1, 2]);
});
test('groupSpeakers ignores how strong a fingerprint is', () => {
  const loud = print(0).map((x) => x * 100);
  assert.deepEqual(groupSpeakers([print(0), loud, print(1)], 2), [1, 1, 2]);
});
test('groupSpeakers with fewer fingerprints than speakers', () => {
  assert.deepEqual(groupSpeakers([print(0), print(1)], 3), [1, 2]);
  assert.deepEqual(groupSpeakers([], 2), []);
});

const turn = (start, seconds, fingerprint) => ({
  start,
  end: start + (seconds || 1),
  clean: seconds ? [[start, start + seconds]] : [],
  fingerprint,
});

test('assignSpeakers gives a short turn the most similar group', () => {
  const turns = [turn(0, 1, print(1, 0.3)), turn(1, 6, print(0)), turn(7, 6, print(1)), turn(13, 1, print(0, 0.3))];
  assert.deepEqual(assignSpeakers(turns, 2), [1, 2, 1, 2]);
});
test('assignSpeakers uses the longest turns when too few are long enough', () => {
  const turns = [turn(0, 6, print(0)), turn(6, 1, print(0, 0.2)), turn(7, 3, print(1)), turn(10, 2, print(1, 0.2))];
  assert.deepEqual(assignSpeakers(turns, 2), [1, 1, 2, 2]);
});
test('assignSpeakers gives a turn without clean audio the speaker of the nearest turn', () => {
  const turns = [turn(0, 5, print(0)), turn(20, 5, print(1)), turn(27, 0, null)];
  assert.deepEqual(assignSpeakers(turns, 2), [1, 2, 2]);
});
test('assignSpeakers copes with no speech at all', () => {
  assert.deepEqual(assignSpeakers([], 2), []);
  assert.deepEqual(assignSpeakers([turn(0, 0, null)], 2), [1]);
});

const word = (start, end) => ({ text: ' x', start, end });
const speakersOf = (words) => words.map((w) => w.speaker);

test('labelWords gives a word on a border to whoever talks at its middle', () => {
  const turns = [{ start: 0, end: 5, speaker: 1 }, { start: 5, end: 9, speaker: 2 }];
  assert.deepEqual(speakersOf(labelWords([word(1, 2), word(4.4, 5.2), word(4.8, 5.6)], turns)), [1, 1, 2]);
});
test('labelWords gives a word in a pause to the nearest turn', () => {
  const turns = [{ start: 0, end: 2, speaker: 1 }, { start: 6, end: 9, speaker: 2 }];
  assert.deepEqual(speakersOf(labelWords([word(2.5, 3), word(5, 5.5)], turns)), [1, 2]);
});
test('labelWords numbers the speakers by their first word, not by who makes the first sound', () => {
  const turns = [{ start: 0, end: 1, speaker: 1 }, { start: 2, end: 5, speaker: 2 }, { start: 5, end: 9, speaker: 1 }];
  assert.deepEqual(speakersOf(labelWords([word(2, 3), word(6, 7), word(4, 5)], turns)), [1, 2, 1]);
});
test('labelWords leaves the words alone when there are no turns', () => {
  assert.deepEqual(speakersOf(labelWords([word(0, 1)], [])), [undefined]);
});
