//! `pack MODEL_DIR OUT`: writes the engine's model file from the published `config.json`, `tokenizer.json`,
//! `alignment_tokenizer/tokenizer.json` and `model.safetensors`.

use engine::Engine;
use engine::file::{EMBED, Part, STRIP, write};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// The outputs that say which piece of a word is heard.
const PIECES: &str = "aux_ctc.heads.";

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, out] = &args[..] else { return Err("usage: pack MODEL_DIR OUT".into()) };
    let file: &'static [u8] = pack(Path::new(dir))?.leak();
    // The engine checks that everything it needs is there.
    Engine::new(file, 1)?;
    std::fs::write(out, file).map_err(|e| format!("cannot write {out}: {e}"))?;
    println!("{out}: {} bytes", file.len());
    Ok(())
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (usize, usize),
}

/// A `safetensors` file: the length of a list, the list of names, shapes and places as JSON, then the plain values.
struct Tensors<'a> {
    list: BTreeMap<String, Entry>,
    data: &'a [u8],
}

impl<'a> Tensors<'a> {
    fn open(file: &'a [u8]) -> Result<Self> {
        let (length, rest) = file.split_first_chunk().ok_or("the weights are too short")?;
        let (list, data) = rest.split_at_checked(usize::try_from(u64::from_le_bytes(*length))?).ok_or("the weights end within their list")?;
        let mut all: BTreeMap<String, serde_json::Value> = serde_json::from_slice(list)?;
        // The engine computes the features itself, and does without the head that refines word times.
        all.retain(|name, _| ["encoder.", "transf_decoder.", PIECES].iter().any(|start| name.starts_with(start)));
        let list = all.into_iter().map(|(name, e)| Ok((name, serde_json::from_value(e)?))).collect::<Result<_>>()?;
        Ok(Tensors { list, data })
    }

    /// The bytes of a tensor of brain floats.
    fn bytes(&self, name: &str) -> Result<&'a [u8]> {
        let e = self.list.get(name).ok_or_else(|| format!("{name} is missing"))?;
        if e.dtype != "BF16" {
            return Err(format!("{name} is {}, not BF16", e.dtype).into());
        }
        let bytes = self.data.get(e.data_offsets.0..e.data_offsets.1).ok_or_else(|| format!("{name} lies outside the file"))?;
        if bytes.len() != 2 * e.shape.iter().product::<usize>() {
            return Err(format!("{name} has {} bytes, too few or too many for {:?}", bytes.len(), e.shape).into());
        }
        Ok(bytes)
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let bytes = self.bytes(name)?.as_chunks().0;
        let out: Vec<f32> = bytes.iter().map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)).collect();
        if !out.iter().all(|v| v.is_finite()) {
            return Err(format!("{name} has values that are not numbers").into());
        }
        Ok(out)
    }
}

/// The model file made of the published files in `dir`.
pub fn pack(dir: &Path) -> Result<Vec<u8>> {
    let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("cannot read {}: {e}", dir.join(name).display()));
    let mut parts = Vec::new();
    for name in ["config.json", "tokenizer.json", "alignment_tokenizer/tokenizer.json"] {
        parts.push(Part { name: name.into(), shape: Vec::new(), bytes: read(name)? });
    }
    let file = read("model.safetensors")?;
    let t = Tensors::open(&file)?;
    for (name, entry) in &t.list {
        if name.contains(".batch_norm.") {
            continue;
        }
        let mut x = t.floats(name)?;
        let mut shape = entry.shape.clone();
        if name.starts_with(PIECES) {
            let padded = shape[0].next_multiple_of(STRIP);
            x.resize(x.len() / shape[0] * padded, 0.0);
            shape[0] = padded;
        }
        let bytes = if let [cols, deep] | [cols, deep, 1] = shape[..] {
            shape.truncate(2);
            matrix(&x, cols, deep).ok_or_else(|| format!("{name} is not made of whole strips: {shape:?}"))?
        } else {
            if let Some((layer, part)) = name.split_once(".depthwise_conv.") {
                normalise(&t, layer, part == "bias", &mut x)?;
            }
            x.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        if name.ends_with(".token_embedding.weight") {
            parts.push(Part { name: EMBED.into(), shape: shape.clone(), bytes: t.bytes(name)?.to_vec() });
        }
        parts.push(Part { name: name.clone(), shape, bytes });
    }
    Ok(write(&parts))
}

/// Works the batch normalisation into the bias or the weights, `[channel][tap]`, of the convolution before it.
fn normalise(t: &Tensors, layer: &str, is_bias: bool, x: &mut [f32]) -> Result<()> {
    let batch = |part: &str| t.floats(&format!("{layer}.batch_norm.{part}"));
    let (scale, shift, mean, var) = (batch("weight")?, batch("bias")?, batch("running_mean")?, batch("running_var")?);
    let channels = scale.len();
    if [shift.len(), mean.len(), var.len()] != [channels; 3] || channels == 0 || x.len() % channels != 0 {
        return Err(format!("{layer} has a batch normalisation of another size").into());
    }
    let taps = x.len() / channels;
    for (c, x) in x.chunks_exact_mut(taps).enumerate() {
        let factor = scale[c] / (var[c].max(0.0) + 1e-5).sqrt();
        if is_bias {
            x[0] = (x[0] - mean[c]) * factor + shift[c];
        } else {
            x.iter_mut().for_each(|w| *w *= factor);
        }
    }
    Ok(())
}

/// `[output][input]` rounded to bytes, laid out as `engine::file` describes.
fn matrix(x: &[f32], cols: usize, deep: usize) -> Option<Vec<u8>> {
    if cols % STRIP != 0 || deep % 4 != 0 || x.is_empty() {
        return None;
    }
    let step = |x: &[f32]| {
        let top = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        if top > 0.0 { top / 127.0 } else { 1.0 }
    };
    let steps: Vec<f32> = x.chunks_exact(deep).map(step).collect();
    let inverse: Vec<f32> = steps.iter().map(|s| 1.0 / s).collect();
    let mut sums = vec![0i32; cols];
    let mut out = Vec::with_capacity(cols * deep + 8 * cols);
    for strip in (0..cols).step_by(STRIP) {
        for quad in (0..deep).step_by(4) {
            for c in strip..strip + STRIP {
                for v in &x[c * deep + quad..][..4] {
                    let b = (v * inverse[c]).round_ties_even() as i8;
                    sums[c] += b as i32;
                    out.push(b as u8);
                }
            }
        }
    }
    for (steps, sums) in steps.chunks_exact(STRIP).zip(sums.chunks_exact(STRIP)) {
        out.extend(steps.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(sums.iter().flat_map(|v| v.to_le_bytes()));
    }
    Some(out)
}
