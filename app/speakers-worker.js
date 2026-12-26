import { fetchWithBackup } from './backup.js';
import { assignSpeakers, findTurns } from './speakers.js';
import {
  AutoFeatureExtractor,
  AutoModel,
  AutoModelForAudioFrameClassification,
  AutoProcessor,
  env,
} from './vendor/transformers.min.js';

const SEGMENTATION = 'onnx-community/pyannote-segmentation-3.0';
const SEGMENTATION_REVISION = '733a93b6473d019a773298e08cefa686894b1854';
const FINGERPRINT = 'onnx-community/wespeaker-voxceleb-resnet34-LM';
const FINGERPRINT_REVISION = '6a61a1833ff2583aabeba044f5c8221f00b67ceb';
const RATE = 16000;
const WINDOW = 30 * RATE;

/** The clean parts of a turn joined together, or null if there are none. */
function cleanAudio(audio, turn) {
  const parts = turn.clean.map(([start, end]) => audio.subarray(Math.round(start * RATE), Math.round(end * RATE)));
  const joined = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
  let position = 0;
  for (const part of parts) {
    joined.set(part, position);
    position += part.length;
  }
  return joined.length ? joined : null;
}

async function run({ audio, count }) {
  env.fetch = (url, options) => fetchWithBackup(url, options);
  // The same rule as in app.js.
  env.backends.onnx.wasm.numThreads = Math.max(1, navigator.hardwareConcurrency - 1);

  const segmentation = { revision: SEGMENTATION_REVISION, dtype: 'uint8', device: 'wasm' };
  const fingerprint = { revision: FINGERPRINT_REVISION, dtype: 'uint8', device: 'wasm' };
  const processor = await AutoProcessor.from_pretrained(SEGMENTATION, segmentation);
  const segmenter = await AutoModelForAudioFrameClassification.from_pretrained(SEGMENTATION, segmentation);
  const extractor = await AutoFeatureExtractor.from_pretrained(FINGERPRINT, fingerprint);
  const fingerprinter = await AutoModel.from_pretrained(FINGERPRINT, fingerprint);

  const turns = [];
  for (let position = 0; position < audio.length; position += WINDOW) {
    const heard = new Float32Array(WINDOW); // the last window is filled up with silence
    heard.set(audio.subarray(position, position + WINDOW));
    const { logits } = await segmenter(await processor(heard));
    const [segments] = processor.post_process_speaker_diarization(logits, WINDOW);
    for (const turn of findTurns(segments)) {
      const samples = cleanAudio(heard, turn);
      const print = samples && (await fingerprinter(await extractor(samples))).last_hidden_state.data;
      const offset = position / RATE;
      turns.push({
        start: turn.start + offset,
        end: turn.end + offset,
        clean: turn.clean,
        fingerprint: print,
      });
    }
    postMessage({ type: 'progress', done: Math.min(1, (position + WINDOW) / audio.length) });
  }

  const speakers = assignSpeakers(turns, count);
  postMessage({ type: 'done', turns: turns.map(({ start, end }, i) => ({ start, end, speaker: speakers[i] })) });
}

onmessage = ({ data }) =>
  run(data).catch((error) => postMessage({ type: 'error', message: error?.message ?? String(error) }));
