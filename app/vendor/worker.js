// One thread of the engine. Number 0 answers the questions of engine.js. The others wait until the program starts a thread.

const NO_MEMORY = { error: 'there is not enough memory' };

let program;
let memory;
let starts; // [threads started so far, what thread 1 starts with, thread 2, ...]
let printed = ''; // after a panic, its message

// The memory can grow at any time, and then `memory.buffer` is another object. Addresses above 2 GiB arrive as negative numbers.
const view = () => new DataView(memory.buffer);
const bytes = (start, length) => new Uint8Array(memory.buffer, start >>> 0, length);

/** Copies first, because not every browser decodes shared memory. */
const readText = (start, length) => new TextDecoder().decode(bytes(start, length).slice());

// What the program needs from WASI. 0 means success.
const wasi = {
  clock_time_get(clock, precision, time) {
    view().setBigUint64(time >>> 0, BigInt(Math.round((performance.timeOrigin + performance.now()) * 1e6)), true);
    return 0;
  },
  environ_get: () => 0,
  environ_sizes_get(count, size) {
    view().setUint32(count >>> 0, 0, true);
    view().setUint32(size >>> 0, 0, true);
    return 0;
  },
  fd_write(fd, parts, count, written) {
    const list = parts >>> 0;
    let total = 0;
    for (let part = list; part < list + 8 * count; part += 8) {
      const length = view().getUint32(part + 4, true);
      printed += readText(view().getUint32(part, true), length);
      total += length;
    }
    view().setUint32(written >>> 0, total, true);
    return 0;
  },
  proc_exit(code) {
    throw new Error(`the program ended with code ${code}`);
  },
  random_get(start, length) {
    bytes(start, length).set(crypto.getRandomValues(new Uint8Array(length)));
    return 0;
  },
  sched_yield: () => 0,
};

/** Wakes a waiting worker through shared memory, because the calling one is blocked and may not get to send messages. */
function spawn(argument) {
  const number = Atomics.add(starts, 0, 1) + 1;
  if (number >= starts.length) return -1;
  Atomics.store(starts, number, argument);
  Atomics.notify(starts, number);
  return number;
}

function start({ module, number, ...shared }) {
  ({ memory, starts } = shared);
  // Number 0 has to be the first to make an instance: only the first gets thread-local memory of its own without starting a thread.
  if (number > 0) Atomics.wait(starts, number, 0);
  const imports = { env: { memory }, wasi: { 'thread-spawn': spawn }, wasi_snapshot_preview1: wasi };
  program = new WebAssembly.Instance(module, imports).exports;
  if (number === 0) {
    program._initialize();
  } else {
    program.wasi_thread_start(number, Atomics.load(starts, number));
  }
}

const readAnswer = () => readText(program.answer(), program.answer_length());

const answers = {
  reserve({ bytes: length }) {
    const address = program.model_space(length);
    return address ? { file: bytes(address, length) } : NO_MEMORY;
  },

  load: ({ file, threads }) => (program.load(file.byteOffset, file.length, threads) ? {} : { error: readAnswer() }),

  transcribe({ samples, language }) {
    const name = new TextEncoder().encode(language);
    const samplesAt = program.samples_space(samples.length);
    const nameAt = program.language_space(name.length);
    if (!samplesAt || !nameAt) return NO_MEMORY;
    new Float32Array(memory.buffer, samplesAt >>> 0, samples.length).set(samples);
    bytes(nameAt, name.length).set(name);
    return program.transcribe() ? JSON.parse(readAnswer()) : { error: readAnswer() };
  },
};

onmessage = ({ data }) => {
  try {
    if (data.type === 'start') start(data);
    else postMessage(answers[data.type](data));
  } catch (error) {
    postMessage({ crash: printed.trim() || error.message });
  }
};
