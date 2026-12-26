//! The weights. The matrices and the embedding stay in the model file's bytes.

use crate::config::{Config, INNER, KERNEL, SUB};
use crate::error::Result;
use crate::file::{EMBED, File};
use crate::kernels::{Finish, STRIP, Strip};
use crate::native::signed;

/// Little-endian numbers of four bytes, in strips.
type Words = &'static [[[u8; 4]; STRIP]];

/// A matrix of `deep` inputs and `cols` outputs, both in whole strips.
pub struct Mat {
    weights: &'static [i8],
    /// Every strip's steps, then the sums of its weights.
    steps: Words,
    /// Empty if there is none.
    bias: Words,
    pub deep: usize,
    pub cols: usize,
}

impl Mat {
    pub fn strips(&self) -> usize {
        self.cols / STRIP
    }

    /// One strip: `[input / 4][column][input % 4]`.
    pub fn quads(&self, strip: usize) -> &[[i8; 64]] {
        let size = self.deep * STRIP;
        self.weights[strip * size..][..size].as_chunks::<64>().0
    }

    pub fn finish(&self, strip: usize) -> Finish {
        Finish {
            scale: self.steps[2 * strip].map(f32::from_le_bytes),
            sums: self.steps[2 * strip + 1].map(i32::from_le_bytes),
            bias: self.bias.get(strip).map_or([0.0; STRIP], |b| b.map(f32::from_le_bytes)),
        }
    }

    /// A single output for a row that is not rounded to bytes.
    pub fn output(&self, col: usize, x: &[f32]) -> f32 {
        let (strip, c) = (col / STRIP, col % STRIP);
        let quads = self.quads(strip).iter().zip(x.as_chunks::<4>().0);
        let sum: f32 = quads.map(|(w, x)| (0..4).map(|i| w[4 * c + i] as f32 * x[i]).sum::<f32>()).sum();
        let finish = self.finish(strip);
        sum * finish.scale[c] + finish.bias[c]
    }
}

/// `down(silu(gate(x)) * up(x))`
pub struct FeedForward {
    pub norm: Vec<f32>,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

pub struct Attention {
    pub norm: Vec<f32>,
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub out: Mat,
}

pub struct EncoderLayer {
    pub ff1: FeedForward,
    pub attention: Attention,
    pub conv_norm: Vec<f32>,
    /// Twice as many outputs as inputs; the second half gates the first.
    pub point1: Mat,
    /// `[channel strip][tap][channel]`, with the batch normalisation that follows worked in.
    pub depth: Vec<[Strip; KERNEL]>,
    pub depth_bias: Vec<Strip>,
    pub point2: Mat,
    pub ff2: FeedForward,
}

pub struct DecoderLayer {
    pub own: Attention,
    pub cross: Attention,
    pub ff: FeedForward,
}

/// A 3x3 convolution with one input channel per output channel: `[channel strip][tap][channel]`.
pub struct Conv3 {
    pub weight: Vec<[Strip; 9]>,
    pub bias: Vec<Strip>,
}

/// A 1x1 convolution over 256 channels: `[output strip][input][output]`.
pub struct Conv1 {
    pub weight: Vec<Strip>,
    pub bias: Vec<Strip>,
}

pub struct Model {
    pub config: Config,
    pub conv0: Conv3,
    pub depth1: Conv3,
    pub point1: Conv1,
    pub depth2: Conv3,
    pub point2: Conv1,
    pub project: Mat,
    pub encoder: Vec<EncoderLayer>,
    pub encoder_norm: Vec<f32>,
    /// From `Encoded::for_pieces` to a score for each piece, padded to whole strips.
    pub pieces: Mat,
    pub bridge: Mat,
    /// `[token][width]` as brain floats.
    embed: &'static [[u8; 2]],
    pub decoder: Vec<DecoderLayer>,
    pub decoder_norm: Vec<f32>,
    /// The embedding once more, as a matrix from the decoder's width to the tokens.
    pub logits: Mat,
}

impl Model {
    pub fn read(file: &File) -> Result<Model> {
        let config = Config::parse(file.text("config.json")?)?;
        let (e, d) = (config.encoder, config.decoder);
        let conv = |i: usize, shape: &[usize]| -> Result<(Vec<f32>, Vec<Strip>)> {
            let name = format!("encoder.pre_encode.conv.{i}");
            Ok((floats(file, &format!("{name}.weight"), shape)?, strips(&floats(file, &format!("{name}.bias"), &[SUB])?)))
        };
        let conv3 = |i| conv(i, &[SUB, 1, 3, 3]).map(|(w, bias)| Conv3 { weight: taps(&w), bias });
        let conv1 = |i| conv(i, &[SUB, SUB, 1, 1]).map(|(w, bias)| Conv1 { weight: taps::<SUB>(&w).into_flattened(), bias });
        Ok(Model {
            config,
            conv0: conv3(0)?,
            depth1: conv3(2)?,
            point1: conv1(3)?,
            depth2: conv3(5)?,
            point2: conv1(6)?,
            project: mat(file, "encoder.pre_encode.out", INNER, e.width, true)?,
            encoder: (0..e.layers).map(|i| encoder_layer(file, i, &config)).collect::<Result<_>>()?,
            encoder_norm: floats(file, "encoder.final_norm.weight", &[e.width])?,
            pieces: mat(file, &format!("aux_ctc.heads.{}.net.1", config.piece_layer), e.width, config.pieces.next_multiple_of(STRIP), true)?,
            bridge: mat(file, "transf_decoder._decoder.encoder_bridge", e.width, d.width, false)?,
            embed: file.weights(EMBED, &[d.vocab, d.width], 2 * d.vocab * d.width)?.as_chunks().0,
            decoder: (0..d.layers).map(|i| decoder_layer(file, i, &config)).collect::<Result<_>>()?,
            decoder_norm: floats(file, "transf_decoder._decoder.final_norm.weight", &[d.width])?,
            logits: mat(file, "transf_decoder._decoder.embedding.token_embedding", d.width, d.vocab, false)?,
        })
    }

    pub fn embed(&self, token: u32, out: &mut [f32]) {
        for (o, h) in out.iter_mut().zip(&self.embed[token as usize * self.config.decoder.width..]) {
            *o = f32::from_bits((u16::from_le_bytes(*h) as u32) << 16);
        }
    }
}

fn strips(x: &[f32]) -> Vec<Strip> {
    x.as_chunks::<STRIP>().0.to_vec()
}

/// `[channel][tap]` turned into `[channel strip][tap][channel]`.
fn taps<const N: usize>(w: &[f32]) -> Vec<[Strip; N]> {
    w.chunks_exact(N * STRIP).map(|w| std::array::from_fn(|tap| std::array::from_fn(|c| w[c * N + tap]))).collect()
}

fn words(file: &File, name: &str, shape: &[usize]) -> Result<&'static [[u8; 4]]> {
    Ok(file.weights(name, shape, 4 * shape.iter().product::<usize>())?.as_chunks().0)
}

pub fn floats(file: &File, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    Ok(words(file, name, shape)?.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

pub fn mat(file: &File, name: &str, deep: usize, cols: usize, bias: bool) -> Result<Mat> {
    let (weights, steps) = file.weights(&format!("{name}.weight"), &[cols, deep], deep * cols + 8 * cols)?.split_at(deep * cols);
    let bias = if bias { words(file, &format!("{name}.bias"), &[cols])?.as_chunks().0 } else { &[] };
    Ok(Mat { weights: signed(weights), steps: steps.as_chunks().0.as_chunks().0, bias, deep, cols })
}

fn feed_forward(file: &File, name: &str, norm: &str, width: usize, inner: usize, bias: bool) -> Result<FeedForward> {
    Ok(FeedForward {
        norm: floats(file, norm, &[width])?,
        gate: mat(file, &format!("{name}.gate_proj"), width, inner, bias)?,
        up: mat(file, &format!("{name}.up_proj"), width, inner, bias)?,
        down: mat(file, &format!("{name}.down_proj"), inner, width, bias)?,
    })
}

fn encoder_layer(file: &File, i: usize, c: &Config) -> Result<EncoderLayer> {
    let (width, inner, head) = (c.encoder.width, c.encoder.inner, c.encoder.head());
    let at = |part: &str| format!("encoder.layers.{i}.{part}");
    Ok(EncoderLayer {
        ff1: feed_forward(file, &at("feed_forward1"), &at("norm_feed_forward1.weight"), width, inner, true)?,
        attention: Attention {
            norm: floats(file, &at("norm_self_att.weight"), &[width])?,
            q: mat(file, &at("self_attn.linear_q"), width, width, false)?,
            k: mat(file, &at("self_attn.linear_k"), width, width, false)?,
            v: mat(file, &at("self_attn.linear_v"), width, width, false)?,
            q_norm: floats(file, &at("self_attn.q_norm.weight"), &[head])?,
            k_norm: floats(file, &at("self_attn.k_norm.weight"), &[head])?,
            out: mat(file, &at("self_attn.linear_out"), width, width, true)?,
        },
        conv_norm: floats(file, &at("norm_conv.weight"), &[width])?,
        point1: mat(file, &at("conv.pointwise_conv1"), width, 2 * width, true)?,
        depth: taps(&floats(file, &at("conv.depthwise_conv.weight"), &[width, 1, KERNEL])?),
        depth_bias: strips(&floats(file, &at("conv.depthwise_conv.bias"), &[width])?),
        point2: mat(file, &at("conv.pointwise_conv2"), width, width, true)?,
        ff2: feed_forward(file, &at("feed_forward2"), &at("norm_feed_forward2.weight"), width, inner, true)?,
    })
}

fn attention(file: &File, name: &str, norm: &str, c: &Config, shared: usize) -> Result<Attention> {
    let d = c.decoder;
    let (all, keys) = (d.heads * d.head, shared * d.head);
    Ok(Attention {
        norm: floats(file, norm, &[d.width])?,
        q: mat(file, &format!("{name}.q_proj"), d.width, all, false)?,
        k: mat(file, &format!("{name}.k_proj"), d.width, keys, false)?,
        v: mat(file, &format!("{name}.v_proj"), d.width, keys, false)?,
        q_norm: floats(file, &format!("{name}.q_norm.weight"), &[d.head])?,
        k_norm: floats(file, &format!("{name}.k_norm.weight"), &[d.head])?,
        out: mat(file, &format!("{name}.o_proj"), all, d.width, false)?,
    })
}

fn decoder_layer(file: &File, i: usize, c: &Config) -> Result<DecoderLayer> {
    let at = |part: &str| format!("transf_decoder._decoder.layers.{i}.{part}");
    Ok(DecoderLayer {
        own: attention(file, &at("self_attention"), &at("self_norm.weight"), c, c.decoder.shared)?,
        cross: attention(file, &at("cross_attention"), &at("cross_norm.weight"), c, c.decoder.heads)?,
        ff: feed_forward(file, &at("ffn"), &at("ffn_norm.weight"), c.decoder.width, c.decoder.inner, false)?,
    })
}
