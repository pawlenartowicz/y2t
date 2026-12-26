import { readDuration, readRange } from './audio.js';
import { fetchWithBackup } from './backup.js';
import { setLabel, setText, t } from './i18n.js';
import { labelWords } from './speakers.js';
import { checkRange, formatTime, parseTime, sameChoices, sameFile, speakerName, wordsToLines } from './text.js';
import { transcribe } from './transcribe.js';
import { checkBrowser, load } from './vendor/engine.js';

const MODEL =
  'https://huggingface.co/pawellenartowicz/cohere-transcribe-2-int8/resolve/b4e58739fb6cb626929ff816d282d0338e48b3ee/cohere-transcribe-2.bin';
const MODEL_SIZE = 2_200_146_880; // bytes
const ENDING = 3; // seconds played before Stop after it has moved

const icon = (path) => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${path}"/></svg>`;
const PLAY = icon('M5 3.2v9.6L12.5 8z');
const PAUSE = icon('M5.5 3.5v9M10.5 3.5v9');
const SCISSORS = icon('M6 5.6L13.5 12M6 10.4L13.5 4M6.2 4a2 2 0 1 1-4 0 2 2 0 0 1 4 0zM6.2 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0z');
const SQUARE = icon('M4.5 4.5h7v7h-7z');
const TICK = icon('M3 8.5l3.2 3.2L13 4.8');
const CROSS = icon('M4 4l8 8M12 4l-8 8');
const COMMANDS = {
  grey: () => PLAY + t('Run'),
  running: () => SQUARE + t('Stop the run'),
  green: () => TICK + t('Done'),
  yellow: () => icon('M13 8a5 5 0 1 1-1.6-3.7M13 2.5v3h-3') + t('Run again'),
  red: () => CROSS + t('Failed'),
};

const $ = (id) => document.getElementById(id);
const player = $('player');

let file;
let duration = null; // in seconds, null until the recording can be used
let from = 0; // the selection in seconds, NaN for a field that is not a time
let to = 0;
let names = []; // typed for the speakers of `file`
let job; // the running or the last transcription
let shown; // the transcription whose text is on the page
let running = false;

// Recording

let recordingMessage; // a function, so that the message can be written again in another language

function sayRecording(message, bad = false) {
  recordingMessage = message;
  $('recording').removeAttribute('data-t');
  $('recording').textContent = message();
  $('recording').classList.toggle('bad', bad);
}

$('choose').onclick = () => $('file').click();

$('file').onchange = () => {
  if (!$('file').files.length) return;
  const [chosen] = $('file').files;
  if (!sameFile(file, chosen)) names = shown && sameFile(shown.file, chosen) ? shown.names : [];
  file = chosen;
  duration = null;
  URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(file);
  sayRecording(() => file.name);
  $('choose').classList.remove('todo');
  setText($('ask'), 'Change');
  showNames();
  render();
};

player.onerror = () => sayRecording(() => t('{file}: the browser cannot play this file.', { file: file.name }), true);

player.onloadedmetadata = async () => {
  const loaded = file;
  let seconds = player.duration;
  if (seconds === Infinity) {
    try {
      seconds = await readDuration(loaded);
    } catch (error) {
      if (file === loaded) {
        const values = () => ({ file: file.name, error: t(error.message) });
        sayRecording(() => t('{file}: cannot find the length. {error}', values()), true);
      }
      return;
    }
    if (file !== loaded) return;
  }
  duration = seconds;
  sayRecording(() => `${file.name}, ${formatTime(duration)}`);
  // Rounded up, so that the end is not cut off.
  for (const id of ['position', 'start-handle', 'stop-handle']) $(id).max = Math.ceil(duration);
  $('start').value = formatTime(0);
  $('stop').value = formatTime(Math.ceil(duration));
  readSelection();
};

// Preview

/** Takes the times from the fields. Returns whether they are a selection. */
function readSelection() {
  from = parseTime($('start').value);
  to = parseTime($('stop').value);
  const problem = checkRange(from, to, duration);
  $('range-problem').textContent = problem ?? '';
  for (const id of ['start', 'stop']) $(id).setAttribute('aria-invalid', Boolean(problem));
  $('play').disabled = Boolean(problem);
  if (problem) {
    player.pause();
  } else {
    showTime('start', from);
    showTime('stop', to);
    drawPosition();
  }
  render();
  return !problem;
}

/** Shows a time in its field, on its handle and on the track. */
function showTime(id, seconds) {
  const handle = $(`${id}-handle`);
  $(id).value = formatTime(seconds);
  handle.value = seconds;
  handle.setAttribute('aria-valuetext', formatTime(seconds));
  $('timeline').style.setProperty(id === 'start' ? '--from' : '--to', seconds / handle.max);
}

const insideSelection = (seconds) => Math.min(Math.max(seconds, from), to);

function drawPosition() {
  const seconds = insideSelection(player.currentTime);
  $('position').value = seconds;
  $('position').setAttribute('aria-valuetext', formatTime(seconds));
  $('time').textContent = formatTime(seconds);
}

function playFrom(seconds) {
  player.currentTime = seconds;
  drawPosition();
  player.play().catch(() => {}); // a pause before the sound starts rejects; `onerror` reports a broken file
}
const playStart = () => playFrom(from);
const playEnding = () => playFrom(Math.max(from, Math.min(to, duration) - ENDING));

$('start').onchange = () => readSelection() && playStart();
$('stop').onchange = () => readSelection() && playEnding();

/** While a handle moves, its field follows. The sound starts when it is released. */
function moveHandle(id, limit) {
  player.pause();
  $(id).value = formatTime(limit($(`${id}-handle`).valueAsNumber));
  if (!readSelection()) $(`${id}-handle`).value = parseTime($(id).value);
}
$('start-handle').oninput = () => moveHandle('start', (at) => Math.min(at, $('stop-handle').valueAsNumber - 1));
$('stop-handle').oninput = () => moveHandle('stop', (at) => Math.max(at, $('start-handle').valueAsNumber + 1));
$('start-handle').onchange = () => readSelection() && playStart();
$('stop-handle').onchange = () => readSelection() && playEnding();

/** Copies the current position to Start or Stop, without playing. */
function cutHere(id, seconds) {
  $(`${id}-handle`).value = seconds;
  $(`${id}-handle`).oninput();
}
$('start-here').onclick = () => cutHere('start', Math.floor(player.currentTime));
// Rounded up, so that the word just heard is not cut off.
$('stop-here').onclick = () => cutHere('stop', Math.ceil(player.currentTime));

$('position').oninput = () => {
  if (Number.isFinite(from) && Number.isFinite(to)) player.currentTime = insideSelection($('position').valueAsNumber);
  drawPosition();
};

$('play').onclick = () => {
  if (!player.paused) return player.pause();
  // At the end, `play` alone would start again from the beginning of the recording.
  const outside = player.ended || player.currentTime < from || player.currentTime >= to;
  playFrom(outside ? from : player.currentTime);
};

function followPlayer() {
  drawPosition();
  if (player.paused) return;
  const left = to - player.currentTime;
  if (left <= 0) {
    player.pause();
    player.currentTime = to; // it has played a few milliseconds too far
  }
  // The browser reports the time only about 4 times a second, which would play too far.
  else if (left < 0.5) setTimeout(followPlayer, left * 1000);
}
player.ontimeupdate = followPlayer;

function showPlaying() {
  $('play').innerHTML = player.paused ? PLAY : PAUSE;
  setLabel($('play'), player.paused ? 'Play' : 'Pause');
}
player.onplay = player.onpause = showPlaying;

// Settings

const choices = () => ({ file, from, to, language: $('language').value, speakers: $('speakers').valueAsNumber });

$('language').onchange = render;
$('speakers').oninput = () => {
  showNames();
  render();
};

// The upper limit is the field's own. Without one, a slip of the hand would make a million name fields.
const canCount = (speakers) => Number.isInteger(speakers) && speakers >= 1 && speakers <= $('speakers').max;

function showNames() {
  const { speakers } = choices();
  const typed = names; // these fields keep writing to the names of this recording
  $('naming').hidden = !canCount(speakers) || speakers === 1;
  $('names').replaceChildren(
    ...Array.from({ length: $('naming').hidden ? 0 : speakers }, (_, i) => {
      const label = document.createElement('label');
      const input = Object.assign(document.createElement('input'), { value: typed[i] ?? '', autocomplete: 'off' });
      input.oninput = () => {
        typed[i] = input.value;
        if (shown?.names === typed) showTranscript();
      };
      label.append(t('Speaker {number}', { number: i + 1 }), input);
      return label;
    }),
  );
}

// Transcription

let unfit; // why this browser cannot run the speech engine, if it cannot
try {
  checkBrowser();
} catch (error) {
  unfit = error.message;
}

/** Why a transcription cannot start, or null. */
function findMissing() {
  const { language, speakers } = choices();
  if (unfit) return t(unfit);
  if (duration === null) return t('Choose a recording.');
  if (checkRange(from, to, duration)) return t('Correct Start and Stop.');
  if (!language) return t('Choose a language.');
  if (!canCount(speakers)) return t('Write the number of speakers.');
  return null;
}

function findState() {
  if (running) return 'running';
  if (job?.error) return 'red';
  if (!shown) return 'grey';
  return shown.finished && sameChoices(shown, choices()) ? 'green' : 'yellow';
}

function describe(state) {
  if (state === 'red') {
    const kept = shown === job ? t('The text so far is kept.') : shown ? t('The text is from the run before.') : '';
    return `${t(job.error).replace(/\.$/, '')}. ${kept}`.trim();
  }
  if (state === 'green') return shown.words.length ? t('The text matches the choices above.') : t('No speech was found.');
  if (state === 'yellow') return shown.finished ? t('Changed since the run.') : t('The run did not finish.');
  return t('{time} of the recording.', { time: formatTime(to - from) });
}

/** Shows what can be used now and how the text relates to the choices. A running step shows its parts instead. */
function render() {
  const state = findState();
  const missing = findMissing();
  $('preview').disabled = duration === null;
  $('settings').disabled = running || duration === null;
  $('cores').disabled = running;
  // Listening stays possible during a run, so of the preview only Start and Stop are locked.
  for (const id of ['start', 'stop', 'start-handle', 'stop-handle', 'start-here', 'stop-here']) $(id).disabled = running;
  $('command').className = `step ${state}`;
  $('go').innerHTML = COMMANDS[state]();
  // Green has nothing left to run: the same choices would give the same text.
  $('go').disabled = state === 'green' || (!running && missing !== null);
  const status = [state !== 'grey' && describe(state), missing].filter(Boolean).join(' ') || describe(state);
  $('status').textContent = running ? '' : status;
}

let part; // the elements of the part of the transcription that is going on

/** Adds a part to the list. It shows its progress later. The parts before it stay. */
function startPart(name) {
  if (part) endPart(TICK);
  const [line, sign, title, progress, amount] = ['li', 'span', 'span', 'progress', 'span'].map((tag) => document.createElement(tag));
  sign.innerHTML = PLAY;
  setText(title, name);
  setLabel(progress, name);
  line.append(sign, title, progress, amount);
  $('parts').append(line);
  part = { sign, progress, amount };
}

function showProgress(done, amount = `${Math.round(done * 100)} %`) {
  part.progress.value = done;
  part.amount.textContent = amount;
}

/** Leaves the part in the list with a sign, and with a word if it did not finish. */
function endPart(sign, word = '') {
  part.sign.innerHTML = sign;
  part.progress.remove();
  setText(part.amount, word);
  part = null;
}

/** Runs a worker until it is done. After "Stop" it never finishes, so nothing after it runs. */
async function runWorker(current, path, message, onMessage) {
  current.stop.signal.throwIfAborted();
  const worker = new Worker(path, { type: 'module' });
  current.worker = worker;
  try {
    return await new Promise((resolve, reject) => {
      worker.onerror = (event) => reject(new Error(event.message || 'A worker stopped unexpectedly.'));
      worker.onmessage = ({ data }) => {
        if (data.type === 'error') reject(new Error(data.message));
        else if (data.type === 'done') resolve(data);
        else onMessage(data);
      };
      worker.postMessage(message, [message.audio.buffer]);
    });
  } finally {
    worker.terminate();
  }
}

/** Says what a run downloads, until the model is in the browser. */
async function showDownload() {
  const kept = await caches.match(MODEL).catch(() => null); // refused in some private windows
  const { quota, usage } = await navigator.storage.estimate();
  // Set each time, because clearing the cache can make room.
  setText($('download-note'), 'The first run downloads the model, 2.2 GB. The browser keeps it for the next runs.');
  if (!kept && quota - usage < MODEL_SIZE) {
    setText($('download-note'), 'Each run downloads the model, 2.2 GB, because the browser has no space to keep it.');
  }
  $('download-note').hidden = Boolean(kept);
}

// Every cache of the site, so that the speaker models that Transformers.js keeps go too.
// A run goes on: a deleted cache still works for the code that has it open, but what the run stores there is lost.
$('forget').onclick = async () => {
  for (const name of await caches.keys()) await caches.delete(name);
  showDownload().catch(console.warn);
};

// One core stays free for the page.
const mostThreads = Math.max(1, navigator.hardwareConcurrency - 1);
// "All" gives the largest number, so the list keeps only the smaller ones.
for (const option of [...$('cores').options]) if (option.value >= mostThreads) option.remove();
const threads = () => Number($('cores').value) || mostThreads;

/** Loads the models. `showLoad` takes what `showProgress` takes. */
async function loadEngine(current, showLoad) {
  const { signal } = current.stop;
  const megabytes = (bytes) => (bytes / 1e6).toFixed(0);
  // Without audio the worker only loads its models, so a failed download ends the run here and not after the long part.
  if (current.speakers > 1) {
    const empty = { audio: new Float32Array(), count: current.speakers, threads: threads() };
    await runWorker(current, './speakers-worker.js', empty, () => {});
  }
  signal.throwIfAborted();
  const engine = await load({
    model: MODEL,
    threads: threads(),
    fetch: (url) => fetchWithBackup(url, { signal }),
    onProgress: (loaded, total) => {
      signal.throwIfAborted(); // ends a load from the browser cache, which `fetch` does not see
      showLoad(loaded / total, t('{loaded} of {total} MB', { loaded: megabytes(loaded), total: megabytes(total) }));
    },
  });
  if (signal.aborted) engine.stop(); // the run ended during the load, so nothing else would stop this engine
  signal.throwIfAborted();
  current.engine = engine;
  return engine;
}

async function transcribeSpeech(current, engine, audio) {
  try {
    startPart('Transcribing');
    await transcribe(engine, audio, current.language, (words, done) => {
      for (const { text, start, end } of words) {
        current.words.push({ text, start: start + current.from, end: end + current.from });
      }
      // Until there is new text, the text of the run before stays.
      if (current.words.length) shown = current;
      showTranscript();
      showProgress(done);
    });
  } finally {
    engine.stop(); // frees the model's memory
  }
}

async function labelSpeakers(current, audio) {
  startPart('Labelling speakers');
  const { turns } = await runWorker(
    current,
    './speakers-worker.js',
    { audio, count: current.speakers, threads: threads() },
    (data) => showProgress(data.done),
  );
  const { from } = current;
  current.words = labelWords(
    current.words,
    turns.map(({ start, end, speaker }) => ({ start: start + from, end: end + from, speaker })),
  );
  showTranscript();
}

async function runJob(current) {
  const { signal } = current.stop;
  try {
    startPart('Reading the recording');
    // The models load while the recording is read. The list shows one part at a time, so theirs starts after the reading.
    let showLoad = () => {};
    const loading = loadEngine(current, (...progress) => showLoad(...progress));
    loading.catch(() => {}); // a failure is shown where `loading` is awaited, in its own part
    const audio = await readRange(current.file, current.from, current.to, signal);
    signal.throwIfAborted();
    startPart('Loading the model');
    showLoad = showProgress;
    await transcribeSpeech(current, await loading, audio);
    if (current.speakers > 1 && current.words.length) await labelSpeakers(current, audio);
    current.finished = true;
    endPart(TICK);
    shown = current;
    showTranscript();
  } catch (error) {
    if (signal.aborted) return; // another transcription may be running by now
    // A reading that fails leaves the models loading, or loaded.
    current.stop.abort();
    current.engine?.stop();
    current.worker?.terminate();
    console.error(error);
    current.error = error.message;
    endPart(CROSS, '(failed)');
  }
  running = false;
  render();
  showDownload().catch(console.warn);
}

function start() {
  player.pause();
  // Asks the browser not to delete the models when the disk fills up. Firefox asks the user, and the run does not wait for that.
  navigator.storage?.persist().catch(console.warn);
  job = { ...choices(), names, words: [], stop: new AbortController() };
  running = true;
  $('parts').replaceChildren();
  render();
  runJob(job);
}

function stop() {
  job.stop.abort();
  job.engine?.stop();
  job.engine = null; // the waiting call would keep the audio in memory
  job.worker?.terminate();
  endPart(SQUARE, '(stopped)');
  running = false;
  render();
}

$('go').onclick = (event) => {
  if (event.detail > 1) return; // the second half of a double click would stop what the first one started
  if (running) stop();
  else start();
};

// A run and its text exist only on this page, so the browser asks before it is left.
addEventListener('beforeunload', (event) => {
  if (running || shown?.words.length) event.preventDefault();
});

// Text

/** The transcript as lines of [time, speaker, text]. A column that is off, or has no labels yet, is empty. */
const transcriptLines = () =>
  wordsToLines(shown?.words ?? [], $('by-speaker').checked).map(({ start, speaker, text }) => [
    $('with-times').checked && formatTime(start),
    $('with-speakers').checked && speaker && speakerName(speaker, shown.names),
    text,
  ]);

const transcriptText = () => transcriptLines().map((parts) => parts.filter(Boolean).join('  ')).join('\n');

function showTranscript() {
  const make = (tag, textContent) => Object.assign(document.createElement(tag), { textContent });
  $('transcript').replaceChildren(
    ...transcriptLines().map(([time, name, text]) => {
      const line = document.createElement('p');
      const spoken = make('span', text);
      spoken.lang = shown.language;
      spoken.dir = 'auto';
      line.append(...[time && make('time', time), name && make('b', name), spoken].filter(Boolean));
      return line;
    }),
  );
  $('transcript').hidden = $('copy').disabled = $('download').disabled = !shown?.words.length;
  $('copied').textContent = '';
}

for (const id of ['with-times', 'with-speakers', 'by-speaker', 'by-sentence']) $(id).onchange = showTranscript;

$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(transcriptText());
    $('copied').textContent = t('Copied');
  } catch (error) {
    $('copied').textContent = t('Cannot copy: {error}', { error: error.message });
  }
};

$('download').onclick = () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([transcriptText()], { type: 'text/plain' }));
  link.download = `${shown.file.name.replace(/\.[^.]+$/, '')}.txt`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

// Everything that has no `data-t` mark.
document.addEventListener('translated', () => {
  if (recordingMessage) $('recording').textContent = recordingMessage();
  if (duration !== null) $('range-problem').textContent = checkRange(from, to, duration) ?? '';
  showNames();
  showTranscript();
  render();
});

// The browser can keep what was typed when the page is loaded again.
$('language').value = '';
$('speakers').value = '';
$('cores').value = '';
$('choose').classList.add('todo');
$('start-here').innerHTML = $('stop-here').innerHTML = SCISSORS;
showPlaying();
render();
showDownload().catch(console.warn);
