const CACHE = 'speech-engine';
const PIECE = 1 << 20; // bytes given to the cache at a time

// A module with one relaxed SIMD instruction, i8x16.relaxed_swizzle.
const RELAXED_SIMD = Uint8Array.of(
  ...[0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0],
  ...[10, 15, 1, 13, 0, 65, 0, 253, 15, 65, 0, 253, 15, 253, 128, 2, 11],
);

/** Throws an error that says why this browser cannot run the engine. `load` calls it too. */
export function checkBrowser() {
  if (!WebAssembly.validate(RELAXED_SIMD)) {
    throw new Error('This browser is too old for the speech engine: it has no relaxed SIMD.');
  }
  // False without the headers. Browsers that do not know the headers do not have the variable.
  if (globalThis.crossOriginIsolated === false) {
    throw new Error(
      'The speech engine needs a page served over HTTPS with the headers "Cross-Origin-Opener-Policy: same-origin" and "Cross-Origin-Embedder-Policy: require-corp".',
    );
  }
  if (!globalThis.SharedArrayBuffer) {
    throw new Error('This browser is too old for the speech engine: it has no shared memory.');
  }
}

async function compile() {
  const response = await fetch(new URL('./engine.wasm', import.meta.url));
  checkResponse(response);
  return WebAssembly.compile(await response.arrayBuffer());
}

function checkResponse({ ok, url, status }) {
  if (!ok) throw new Error(`the server answered ${status} for ${url}`);
}

/**
 * Starts one worker that runs the calls and `threads - 1` that wait to become threads. The page has to start them all: the first
 * one is blocked during a call, so it can neither start workers nor hear that one has crashed.
 */
function startWorkers(module, threads) {
  // In pages of 64 KB. engine.wasm was linked with this maximum, 3 GiB.
  const memory = new WebAssembly.Memory({ initial: 256, maximum: 49152, shared: true });
  const starts = new Int32Array(new SharedArrayBuffer(4 * threads));
  const workers = Array.from(
    { length: threads },
    () => new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }),
  );

  const waiting = []; // the first worker answers in the order of the questions
  let crash;
  const checkCrash = () => {
    if (crash) throw crash;
  };
  const end = (error) => {
    workers.forEach((worker) => worker.terminate());
    crash ??= error;
  };
  const stop = () => end(new Error('the speech engine was stopped'));
  const fail = (message) => {
    end(new Error(`the speech engine crashed: ${message}`));
    for (const { reject } of waiting) reject(crash);
  };
  for (const worker of workers) {
    worker.onerror = (event) => fail(event.message || 'a worker could not start');
    worker.onmessage = ({ data }) => {
      if ('crash' in data) return fail(data.crash);
      const { resolve, reject } = waiting.shift();
      if ('error' in data) reject(new Error(data.error));
      else resolve(data);
    };
  }

  // Not a closure: that would keep the memory for as long as `stop` exists.
  for (const [number, worker] of workers.entries()) {
    worker.postMessage({ type: 'start', module, memory, starts, number });
  }

  async function ask(message, transfer) {
    checkCrash();
    return new Promise((resolve, reject) => {
      workers[0].postMessage(message, transfer);
      waiting.push({ resolve, reject });
    });
  }

  return { ask, checkCrash, stop };
}

/** Writes the model into the engine's memory as it arrives, so that it is never there twice. */
async function receive(response, { ask, checkCrash }, onProgress) {
  const reader = response.body.getReader();
  try {
    checkResponse(response);
    const total = Number(response.headers.get('content-length'));
    if (!total) throw new Error('the server does not say how large the file is');
    const { file } = await ask({ type: 'reserve', bytes: total });
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      checkCrash(); // racing with a promise that stays pending would keep every piece in memory
      if (done) break;
      if (loaded + value.length > total) throw new Error(`the file is longer than ${total} bytes`);
      file.set(value, loaded);
      loaded += value.length;
      onProgress?.(loaded, total);
    }
    if (loaded < total) throw new Error(`the download ended after ${loaded} of ${total} bytes`);
    return file;
  } finally {
    reader.cancel().catch(() => {});
  }
}

function store(cache, url, file, onProgress) {
  let position = 0;
  const body = new ReadableStream({
    pull(controller) {
      onProgress?.(file.length, file.length); // so that a page can end this too, by throwing
      if (position === file.length) return controller.close();
      controller.enqueue(file.slice(position, position + PIECE));
      position = Math.min(position + PIECE, file.length);
    },
  });
  return cache.put(url, new Response(body, { headers: { 'content-length': file.length } }));
}

/**
 * Loads the engine and the model at the address `model`, from the browser cache if it is there. `onProgress(loaded, total)` counts bytes.
 * `transcribe(samples, language)` takes at most 30 seconds of 16 kHz mono sound as a Float32Array and resolves to `{ text, words }`, with
 * `words` as `[{ text, timestamp: [start, end] }]` in seconds. `stop()` ends it at once, and a waiting `transcribe` then never finishes.
 */
export async function load({ model, threads, fetch = globalThis.fetch, onProgress }) {
  checkBrowser();
  let workers;
  try {
    workers = startWorkers(await compile(), threads);
    const url = new URL(model, location.href).href;
    const cache = await caches.open(CACHE).catch(() => null); // refused in some private windows
    const cached = await cache?.match(url).catch(() => null);
    const file = await receive(cached ?? (await fetch(url)), workers, onProgress);
    try {
      await workers.ask({ type: 'load', file, threads });
    } catch (error) {
      if (cached) await cache.delete(url); // otherwise no later load would ever download a good one
      throw error;
    }
    // Only now is it certain that the file is a model. Without space for it the next load downloads again.
    if (cache && !cached) await store(cache, url, file, onProgress).catch(console.warn);
  } catch (error) {
    workers?.stop();
    throw new Error(`The speech model cannot be loaded: ${error.message}`, { cause: error });
  }
  const { ask, stop } = workers;
  return {
    transcribe(samples, language) {
      const copy = samples.slice();
      return ask({ type: 'transcribe', samples: copy, language }, [copy.buffer]);
    },
    stop,
  };
}
