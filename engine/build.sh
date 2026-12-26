#!/bin/sh
# Builds the engine and copies what a page needs to app/vendor/.
set -eu
cd "$(dirname "$0")"
cargo build --release --lib --target wasm32-wasip1-threads
install -m 644 "${CARGO_TARGET_DIR:-target}/wasm32-wasip1-threads/release/engine.wasm" js/engine.js js/worker.js ../app/vendor/
install -m 644 LICENSE ../app/vendor/engine.LICENSE
install -m 644 NOTICE ../app/vendor/engine.NOTICE
