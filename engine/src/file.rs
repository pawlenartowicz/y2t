//! The model file: a format number and the length of the list, both as `u32`, the list as JSON, then the parts. Numbers are little-endian.
//!
//! - `config.json`, `tokenizer.json` and `alignment_tokenizer/tokenizer.json` as published.
//! - Matrices, `[output, input]`: the weights as `i8` in the order `[output / 16][input / 4][output % 16][input % 4]`, then for every 16
//!   outputs their steps as `f32` and the sums of their weights as `i32`. A byte times its output's step is the weight. The outputs of
//!   `aux_ctc.heads`, and their bias, are padded with zeros to a multiple of 16.
//! - [`EMBED`], `[token][width]`: the embedding as brain floats, the upper halves of `f32`.
//! - All other weights as `f32`, in the published order. The batch normalisation is worked into the convolution before it.

use crate::error::{Error, Result, bad};
pub use crate::kernels::STRIP;
use crate::native::Bytes;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const EMBED: &str = "embed";
const FORMAT: u32 = 2;
/// Every part starts at a multiple of this, the size of a cache line, so that each group of 64 weights lies in one.
const ALIGN: usize = 64;

#[derive(Serialize, Deserialize)]
struct Place {
    /// Counted from the first multiple of `ALIGN` after the list.
    start: usize,
    bytes: usize,
    shape: Vec<usize>,
}

pub struct File {
    list: BTreeMap<String, Place>,
    file: Bytes,
    /// Where the parts begin.
    parts: usize,
}

impl File {
    pub fn open(file: Bytes) -> Result<File> {
        let number = |at| file.get(at, 4).and_then(|b| b.first_chunk()).map(|n| u32::from_le_bytes(*n));
        let Some(format) = number(0) else {
            return bad("the file is too short");
        };
        if format != FORMAT {
            return bad(format!("the file has format {format}, not {FORMAT}"));
        }
        let list = number(4).and_then(|length| file.get(8, length as usize));
        let Some(list) = list else {
            return bad("the file ends within its list");
        };
        let parts = (8 + list.len()).next_multiple_of(ALIGN);
        let list = serde_json::from_slice(list).map_err(|e| Error::Model(format!("the file's list: {e}")))?;
        Ok(File { list, file, parts })
    }

    fn find(&self, name: &str) -> Result<(&'static [u8], &[usize])> {
        let Some(place) = self.list.get(name) else {
            return bad(format!("{name} is missing"));
        };
        match self.parts.checked_add(place.start).and_then(|start| self.file.get(start, place.bytes)) {
            Some(part) => Ok((part, &place.shape)),
            None => bad(format!("{name} lies outside the file")),
        }
    }

    pub fn text(&self, name: &str) -> Result<&'static [u8]> {
        Ok(self.find(name)?.0)
    }

    /// Weights with exactly this shape and size.
    pub fn weights(&self, name: &str, shape: &[usize], bytes: usize) -> Result<&'static [u8]> {
        let (part, has) = self.find(name)?;
        if has != shape || part.len() != bytes {
            return bad(format!("{name} is {has:?} in {} bytes, not {shape:?} in {bytes}", part.len()));
        }
        Ok(part)
    }
}

pub struct Part {
    pub name: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

pub fn write(parts: &[Part]) -> Vec<u8> {
    let mut end = 0;
    let place = |p: &Part| {
        let start = end;
        end = (start + p.bytes.len()).next_multiple_of(ALIGN);
        (p.name.clone(), Place { start, bytes: p.bytes.len(), shape: p.shape.clone() })
    };
    let list: BTreeMap<String, Place> = parts.iter().map(place).collect();
    let list = serde_json::to_vec(&list).expect("names and numbers can always be written as JSON");
    let mut out = [&FORMAT.to_le_bytes()[..], &(list.len() as u32).to_le_bytes(), &list].concat();
    for p in parts {
        out.resize(out.len().next_multiple_of(ALIGN), 0);
        out.extend(&p.bytes);
    }
    out
}
