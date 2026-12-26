//! Speech recognition with [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) on the CPU, from one
//! file that the `pack` program makes out of the published ones.
#![deny(unsafe_code)]

#[cfg(all(test, not(target_family = "wasm")))]
extern crate self as engine;

mod align;
mod config;
mod decoder;
mod encoder;
mod error;
mod features;
pub mod file;
mod flow;
mod kernels;
mod model;
mod native;
#[cfg(all(test, not(target_family = "wasm")))]
#[allow(dead_code)]
#[path = "bin/pack.rs"]
mod pack;
mod parts;
mod subsample;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;
mod tokens;
#[cfg(target_arch = "wasm32")]
mod web;

pub use align::Word;
pub use error::{Error, Result};

use native::{Isa, Pool};
use serde::Serialize;
use std::borrow::Cow;
use std::sync::{Mutex, PoisonError};

/// A loaded model and its threads. Calls from several threads run one after another.
pub struct Engine {
    isa: Isa,
    pool: Mutex<Pool>,
    model: model::Model,
    tokens: tokens::Tokens,
    pieces: tokens::Pieces,
    mel: features::Mel,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Transcript {
    pub text: String,
    /// All words of the text, in its order.
    pub words: Vec<Word>,
}

const RATE: usize = 16000;
/// Shorter audio gives the convolutions nothing to work with.
const SHORTEST: usize = RATE / 20;
const LONGEST: usize = 30 * RATE;
/// Below -66 dB there is nothing to hear, and in half a second of it the model hears "Yeah."
const FAINTEST: f32 = 0.0005;

impl Engine {
    /// `file` is what `pack` wrote; the weights are used where they are, fastest if it starts at a multiple of 64. `threads` includes the
    /// calling one.
    pub fn new(file: &'static [u8], threads: usize) -> Result<Engine> {
        Self::read(file.into(), threads)
    }

    fn read(file: native::Bytes, threads: usize) -> Result<Engine> {
        let isa = Isa::available().pop().unwrap_or(Isa::PLAIN);
        let file = file::File::open(file)?;
        let model = model::Model::read(&file)?;
        let tokens = tokens::Tokens::parse(file.text("tokenizer.json")?, model.config.decoder.vocab)?;
        let pieces = tokens::Pieces::parse(file.text("alignment_tokenizer/tokenizer.json")?, model.config.pieces)?;
        let pool = Pool::new(threads).map_err(|e| Error::Io("cannot start threads".into(), e))?;
        Ok(Engine { isa, pool: Mutex::new(pool), model, tokens, pieces, mel: features::Mel::new() })
    }

    /// The words spoken in at most 30 s of 16 kHz mono samples between -1 and 1.
    pub fn transcribe(&self, samples: &[f32], language: &str) -> Result<Transcript> {
        let Some(prompt) = self.tokens.prompt(language) else {
            return Err(Error::Request(format!("the language is {language:?}, not one of {}", tokens::LANGUAGES.join(", "))));
        };
        if samples.len() > LONGEST {
            return Err(Error::Request("the sound is longer than 30 seconds".into()));
        }
        let samples = clean(samples);
        if samples.len() < SHORTEST || samples.iter().all(|v| v.abs() <= FAINTEST) {
            return Ok(Transcript::default());
        }
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        let encoded = self.encode(&mut pool, &samples)?;
        // Nobody says more than one token per encoder frame, 12 a second; a model that got stuck in a loop would.
        let out = decoder::write(self.isa, &mut pool, &self.model, &encoded, &prompt, encoded.rows + 8)?;
        let text = self.tokens.text(&out);
        let words = self.time(&text, &encoded, samples.len() as f64 / RATE as f64);
        Ok(Transcript { text, words })
    }

    /// `end` is the length of the sound in seconds.
    fn time(&self, text: &str, encoded: &encoder::Encoded, end: f64) -> Vec<align::Word> {
        let width = self.model.config.encoder.width;
        // Only the outputs that the text needs. A few channels are far larger than the others, and in steps of 1/127 of them the rest would
        // be too coarse to place words.
        let score = |row: usize, piece: u32| self.model.pieces.output(piece as usize, &encoded.for_pieces[row * width..][..width]);
        align::words(text, &self.pieces, encoded.rows, end, score)
    }

    fn encode(&self, pool: &mut Pool, samples: &[f32]) -> Result<encoder::Encoded> {
        let mut sound = flow::alloc(features::frames(samples.len()) * features::MELS)?;
        self.mel.compute(self.isa, pool, samples, &mut sound);
        encoder::encode(self.isa, pool, &self.model, &sound)
    }
}

/// Values no recording has would spread through the whole clip, so NaN counts as silence and the rest is limited.
fn clean(samples: &[f32]) -> Cow<'_, [f32]> {
    const LIMIT: f32 = 32768.0;
    if samples.iter().all(|v| v.abs() <= LIMIT) {
        return Cow::Borrowed(samples);
    }
    samples.iter().map(|v| if v.is_nan() { 0.0 } else { v.clamp(-LIMIT, LIMIT) }).collect()
}

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Engine>()
};
