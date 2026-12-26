// Runs a program built for wasm32-wasip1-threads: node run.mjs PROGRAM.wasm [ARGUMENT...]
// Every thread is a Node worker with an instance of its own on the shared memory.
import { readFileSync, writeSync } from 'node:fs';
import { WASI } from 'node:wasi';
import { Worker, isMainThread, workerData } from 'node:worker_threads';

const { module, memory, threads, id, start } = workerData ?? {
  module: new WebAssembly.Module(readFileSync(process.argv[2])),
  // Pages of 64 KB. The program was linked with this maximum, 3 GiB.
  memory: new WebAssembly.Memory({ initial: 256, maximum: 49152, shared: true }),
  threads: new Int32Array(new SharedArrayBuffer(4)),
};
const wasi = new WASI({ version: 'preview1', args: process.argv.slice(2), env: process.env });
const instance = new WebAssembly.Instance(module, {
  ...wasi.getImportObject(),
  env: { memory },
  wasi: {
    'thread-spawn'(start) {
      const id = Atomics.add(threads, 0, 1) + 1;
      new Worker(new URL(import.meta.url), { argv: process.argv.slice(2), workerData: { module, memory, threads, id, start } });
      return id;
    },
  },
});

if (isMainThread) {
  process.exit(wasi.start(instance));
} else {
  // Only connects the WASI functions to the memory; `_start` would run the program a second time.
  wasi.initialize({ exports: { memory } });
  try {
    instance.exports.wasi_thread_start(id, start);
  } catch (e) {
    // The main thread may be blocked waiting for this one and would never hear of the error.
    writeSync(2, `${e.stack}\n`);
    process.kill(process.pid, 'SIGKILL');
  }
}
