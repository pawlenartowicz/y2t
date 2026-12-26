import { skipSilence, wordsToKeep } from './text.js';

const RATE = 16000;
const WINDOW = 30 * RATE; // the most the speech engine takes in one call

/**
 * Transcribes 16 kHz mono audio window by window. After each window, `onWords(words, done)` gets its words as
 * `{ text, start, end }`, in seconds from the start of `audio`, and the part of the audio that is done, from 0 to 1.
 */
export async function transcribe(engine, audio, language, onWords) {
  let position = skipSilence(audio, 0);
  while (position < audio.length) {
    const heard = audio.subarray(position, position + WINDOW);
    const end = position + heard.length;
    const result = await engine.transcribe(heard, language);

    let { words } = result;
    let next = end;
    if (end < audio.length) {
      const kept = words.slice(0, wordsToKeep(words, WINDOW / RATE));
      const advance = Math.round((kept.at(-1)?.timestamp[1] ?? 0) * RATE);
      // Moving less than a second could repeat forever, so then the whole window counts as done.
      if (advance >= RATE) {
        words = kept;
        next = position + advance;
      }
    }

    const offset = position / RATE;
    onWords(
      words.map(({ text, timestamp: [from, to] }) => ({ text, start: from + offset, end: to + offset })),
      next / audio.length,
    );
    position = skipSilence(audio, next);
  }
}
