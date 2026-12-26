import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fetchWithBackup } from '../backup.js';

const MAIN = 'https://huggingface.co/someone/model/resolve/abc/model.bin';
const BACKUP = 'https://y2t-models.pawlenartowicz.pl/someone/model/resolve/abc/model.bin';

/** A response that sends the pieces one by one and then ends, or breaks with `error`. */
function send(pieces, error) {
  const left = [...pieces];
  const body = new ReadableStream({
    pull(controller) {
      if (left.length) controller.enqueue(Uint8Array.from(left.shift()));
      else if (error) controller.error(error);
      else controller.close();
    },
  });
  return new Response(body, { headers: { 'content-length': 6 } });
}

/** A `fetch` that gives each address its answer, an Error as a network error. It lists the addresses asked for. */
function answer(answers) {
  const asked = [];
  const fetch = async (url) => {
    asked.push(url);
    if (answers[url] instanceof Error) throw answers[url];
    return answers[url];
  };
  return { asked, fetch };
}

const bytes = async (response) => [...new Uint8Array(await response.arrayBuffer())];

test('a file that arrives is passed on without asking the backup', async () => {
  const { asked, fetch } = answer({ [MAIN]: send([[1, 2, 3], [4, 5, 6]]) });
  const response = await fetchWithBackup(MAIN, {}, fetch);
  assert.equal(response.headers.get('content-length'), '6');
  assert.deepEqual(await bytes(response), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(asked, [MAIN]);
});

test('an error status or a network error is answered by the backup', async () => {
  for (const failure of [new Response('', { status: 503 }), new TypeError('Failed to fetch')]) {
    const { fetch } = answer({ [MAIN]: failure, [BACKUP]: send([[1, 2]]) });
    assert.deepEqual(await bytes(await fetchWithBackup(MAIN, {}, fetch)), [1, 2]);
  }
});

test('after a break the backup sends only what is missing', async () => {
  const { fetch } = answer({
    [MAIN]: send([[1, 2, 3], [4]], new TypeError('network error')),
    [BACKUP]: send([[1, 2], [3, 4, 5], [6]]),
  });
  assert.deepEqual(await bytes(await fetchWithBackup(MAIN, {}, fetch)), [1, 2, 3, 4, 5, 6]);
});

test('when the backup fails too, the first failure is reported', async () => {
  const down = new TypeError('backup');
  const missing = new Response('', { status: 404 });
  assert.equal(await fetchWithBackup(MAIN, {}, answer({ [MAIN]: missing, [BACKUP]: down }).fetch), missing);

  const offline = new TypeError('main');
  const notFound = new Response('', { status: 404 });
  await assert.rejects(fetchWithBackup(MAIN, {}, answer({ [MAIN]: offline, [BACKUP]: notFound }).fetch), offline);

  const breaks = () => send([[1]], new TypeError('broke'));
  const twice = await fetchWithBackup(MAIN, {}, answer({ [MAIN]: breaks(), [BACKUP]: breaks() }).fetch);
  await assert.rejects(bytes(twice), /broke/);
});

test('a stopped download does not ask the backup', async () => {
  const stop = new AbortController();
  stop.abort();
  const { asked, fetch } = answer({ [MAIN]: stop.signal.reason });
  await assert.rejects(fetchWithBackup(MAIN, { signal: stop.signal }, fetch), { name: 'AbortError' });
  assert.deepEqual(asked, [MAIN]);
});

test('jsDelivr files are in the bucket without /npm', async () => {
  const main = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.0.0/dist/ort.wasm';
  const { asked, fetch } = answer({ [main]: new TypeError('blocked') });
  await assert.rejects(fetchWithBackup(main, undefined, fetch));
  assert.equal(asked[1], 'https://y2t-models.pawlenartowicz.pl/onnxruntime-web@1.0.0/dist/ort.wasm');
});
