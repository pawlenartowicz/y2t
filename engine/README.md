# y2t speech engine

Runs [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) in the browser, on several processor cores.

```js
import { load } from './vendor/engine.js';

const engine = await load({ model: './models/cohere-transcribe-2.bin', threads: 4 });
// samples: Float32Array, 16 kHz mono, at most 30 seconds
// words: [{ text, timestamp: [start, end] }], in seconds
const { text, words } = await engine.transcribe(samples, 'en');
engine.stop();
```

The page must be served over HTTPS or from `localhost`, with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. `checkBrowser()`, from the same file, throws an error that says why a browser cannot run the engine.

## Build

With [rustup](https://rustup.rs), run `./build.sh`. It writes the built files to `../app/vendor/`.

To convert the model, download `config.json`, `tokenizer.json`, `model.safetensors` and the folder `alignment_tokenizer` from [this version](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) into one folder. Then run this, which needs about 9 GB of RAM:

```
cargo run --release --bin pack -- FOLDER cohere-transcribe-2.bin
```

License: [GPL-3.0](../LICENSE). Based on [longhand](https://github.com/tirthpatell/longhand), [Apache-2.0](LICENSE), with [changes](NOTICE).

---
**Paweł Lenartowicz** — [Personal site](https://pawlenartowicz.pl) · [GitHub](https://github.com/pawlenartowicz/) · [ORCID](https://orcid.org/0000-0002-6906-7217)
