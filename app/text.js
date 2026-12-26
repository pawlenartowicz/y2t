import { t } from './i18n.js';

// In Greek the semicolon is the question mark.
const SENTENCE_END = /([.?!…。？！؟]|\p{Script=Greek}["'”’»)]*[;\u037e])["'”’»)]*$/u;

/**
 * How many words of a 30-second window to keep. The next window starts where the last kept word ends.
 * Keeps up to the last finished sentence. If that would throw away over half of the window,
 * drops only the last word, because the end of the window may have cut it.
 * A sentence that ends in the last second does not count as finished: the model puts a full stop after a cut one too.
 */
export function wordsToKeep(words, windowSeconds) {
  const last = words.findLastIndex(
    ({ text, timestamp }) => SENTENCE_END.test(text.trim()) && timestamp[1] <= windowSeconds - 1,
  );
  if (last >= 0 && (last === words.length - 1 || words[last].timestamp[1] >= windowSeconds / 2)) return last + 1;
  return Math.max(words.length - 1, 0);
}

/** Reads "SS", "M:SS" or "H:MM:SS" as seconds. Gives NaN for anything else. */
export function parseTime(text) {
  const match = /^(?:(?:(\d+):(?=\d+:))?(\d+):(?=\d\d$))?(\d+)$/.exec(text.trim());
  if (!match) return NaN;
  const [hours, minutes, seconds] = match.slice(1).map((part) => Number(part ?? 0));
  if ((match[2] && seconds > 59) || (match[1] && minutes > 59)) return NaN;
  return hours * 3600 + minutes * 60 + seconds;
}

/** Seconds as "H:MM:SS", rounded down. */
export function formatTime(seconds) {
  const whole = Math.floor(seconds);
  const pad = (number) => String(number).padStart(2, '0');
  return `${Math.floor(whole / 3600)}:${pad(Math.floor(whole / 60) % 60)}:${pad(whole % 60)}`;
}

/** What is wrong with the selection, or null. */
export function checkRange(from, to, duration) {
  if (Number.isNaN(from) || Number.isNaN(to)) return t('Write each time as 45, 1:05 or 0:10:00.');
  if (from >= to) return t('Start must be before Stop.');
  const end = Math.ceil(duration);
  if (to > end) return t('Stop is after the end of the recording, {time}.', { time: formatTime(end) });
  return null;
}

const BLOCK = 1600; // 0.1 seconds at 16 kHz
// Loudness (RMS). Far below quiet speech, whose loudest 0.1 seconds can be at 0.0008. The model writes nothing for noise.
const QUIET = 0.0002;

/** Where the next window starts: 0.1 seconds before the first sound, or the end of the audio. */
export function skipSilence(audio, position) {
  for (let start = position; start < audio.length; start += BLOCK) {
    const block = audio.subarray(start, start + BLOCK);
    const power = block.reduce((sum, sample) => sum + sample * sample, 0) / block.length;
    if (Math.sqrt(power) >= QUIET) return Math.max(position, start - BLOCK);
  }
  return audio.length;
}

/**
 * Joins words into lines. A new line starts at a change of speaker and, unless `bySpeaker`, after a sentence
 * or a pause of 1 second.
 */
export function wordsToLines(words, bySpeaker) {
  const lines = [];
  words.forEach((word, i) => {
    const before = words[i - 1];
    if (
      !before ||
      word.speaker !== before.speaker ||
      (!bySpeaker && (SENTENCE_END.test(before.text.trim()) || word.start - before.end >= 1))
    ) {
      lines.push({ start: word.start, speaker: word.speaker, text: '' });
    }
    lines.at(-1).text += word.text;
  });
  return lines.map((line) => ({ ...line, text: line.text.trim() }));
}

/** What a speaker is called in the text. `names` holds what the user typed, the first speaker first. */
export const speakerName = (speaker, names) => names[speaker - 1]?.trim() || t('Speaker {number}', { number: speaker });

/** Whether two files are the same recording. Choosing a file again gives a new object. */
export const sameFile = (a, b) => ['name', 'size', 'lastModified'].every((key) => a?.[key] === b?.[key]);

/** Whether two sets of choices give the same text. */
export const sameChoices = (a, b) =>
  sameFile(a.file, b.file) && ['from', 'to', 'language', 'speakers'].every((key) => a[key] === b[key]);
