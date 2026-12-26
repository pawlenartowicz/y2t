import { ALL_FORMATS, AudioSampleSink, BlobSource, Input, UnsupportedInputFormatError } from './vendor/mediabunny.min.mjs';

const RATE = 16000;
const NO_AUDIO = 'This file has no audio that the browser can read.';
const REACH = 16; // the filter spans this many samples on each side
const STEPS = 512; // filter values stored for each sample

async function withInput(file, read) {
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  try {
    return await read(input);
  } catch (error) {
    throw error instanceof UnsupportedInputFormatError ? new Error(NO_AUDIO, { cause: error }) : error;
  } finally {
    input.dispose();
  }
}

/** One side of a windowed sinc filter that removes what 16 kHz audio, or the source, cannot hold. */
function makeFilter(sourceRate) {
  const cutoff = Math.min(1, sourceRate / RATE);
  const reach = REACH / cutoff; // in samples at 16 kHz
  const scale = (cutoff * RATE) / sourceRate;
  const values = Float32Array.from({ length: Math.ceil(reach * STEPS) + 1 }, (_, i) => {
    const x = i / STEPS;
    if (x >= reach) return 0;
    const angle = Math.PI * cutoff * x;
    return scale * (x ? Math.sin(angle) / angle : 1) * (0.5 + 0.5 * Math.cos((Math.PI * x) / reach));
  });
  return { sourceRate, reach, values };
}

/** Adds samples at another rate to 16 kHz audio. `position` is where the first one belongs, in 16 kHz samples. */
function addResampled(audio, samples, position, { sourceRate, reach, values }) {
  const step = RATE / sourceRate;
  for (let i = 0; i < samples.length; i++) {
    const center = position + i * step;
    const last = Math.min(Math.floor(center + reach), audio.length - 1);
    for (let n = Math.max(Math.ceil(center - reach), 0); n <= last; n++) {
      audio[n] += samples[i] * values[Math.round(Math.abs(n - center) * STEPS)];
    }
  }
}

/** All channels as one. The mean of two, but louder than the mean of more, where most are often silent. */
function mixChannels(sample) {
  const mono = new Float32Array(sample.numberOfFrames);
  const channel = new Float32Array(sample.numberOfFrames);
  const share = 1 / Math.min(sample.numberOfChannels, 2);
  for (let planeIndex = 0; planeIndex < sample.numberOfChannels; planeIndex++) {
    sample.copyTo(channel, { planeIndex, format: 'f32-planar' });
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i] * share;
  }
  return mono;
}

/**
 * The part of a recording between two times, as 16 kHz mono. Zeros where the file has no audio.
 * Mediabunny can convert too, but it skips the filter and drops channels of files with 3 or 8 of them.
 */
export function readRange(file, from, to, signal) {
  return withInput(file, async (input) => {
    const track = await input.getPrimaryAudioTrack();
    if (!track || !(await track.canDecode())) throw new Error(NO_AUDIO);

    const audio = new Float32Array(Math.round((to - from) * RATE));
    let filter;
    let paused = performance.now();
    let end = -Infinity; // where the last piece of audio ended, in seconds
    for await (const sample of new AudioSampleSink(track).samples(from, to)) {
      try {
        signal?.throwIfAborted();
        if (filter?.sourceRate !== sample.sampleRate) filter = makeFilter(sample.sampleRate);
        // Some files round their times to a millisecond, which would leave a click between the pieces.
        const start = Math.abs(sample.timestamp - end) < 0.02 ? end : sample.timestamp;
        addResampled(audio, mixChannels(sample), (start - from) * RATE, filter);
        end = start + sample.numberOfFrames / sample.sampleRate;
      } finally {
        sample.close();
      }
      // Some formats, such as WAV, are decoded without any waiting, which would freeze the page.
      if (performance.now() - paused > 30) {
        await new Promise((resolve) => setTimeout(resolve));
        paused = performance.now();
      }
    }
    return audio;
  });
}

/** For files whose length the player does not know, such as some recorded WebM files. */
export function readDuration(file) {
  return withInput(file, (input) => input.computeDuration());
}
