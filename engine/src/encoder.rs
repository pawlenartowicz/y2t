//! The Conformer layers.

use crate::config::{INNER, KERNEL, MOST_HEAD};
use crate::error::Result;
use crate::features::MELS;
use crate::flow::{Add, Attend, Feed, Product, ProductTo, Rows, Scratch, Take, alloc, gated_product, gather, product};
use crate::kernels::{ROWS, STRIP, Strip, Then, depthwise, rms_norm, rotate, turns};
use crate::model::{Attention, EncoderLayer, FeedForward, Mat, Model};
use crate::native::{Buf, Isa, Kernel, Pool, Simd};
use crate::parts::{Parts, guided};
use crate::subsample::{self, Subsample};

/// Rows per task in the passes over whole rows.
const LIGHT: usize = 32;

pub struct Encoded {
    /// Ready for the decoder's cross-attention.
    pub feed: Feed,
    /// What layer `Config::piece_layer` gives, `[row][width]`, without a normalisation.
    pub for_pieces: Buf<f32>,
    pub rows: usize,
}

struct Run<'a> {
    isa: Isa,
    pool: &'a mut Pool,
    model: &'a Model,
    rows: usize,
    /// Cosines and sines for every position.
    turns: Vec<f32>,
    scratch: Scratch,
}

struct Work {
    feed: Feed,
    /// Output of a matrix product, `[column strip][row][16]`.
    strips: Buf<f32>,
    /// `[head][row][head size]`
    queries: Buf<f32>,
    /// `[head][frame strip][head size][16]`
    keys: Buf<f32>,
    /// `[head][channel strip][row][16]`
    values: Buf<f32>,
}

/// `features` are `[frame][band]`.
pub fn encode(isa: Isa, pool: &mut Pool, model: &Model, features: &[f32]) -> Result<Encoded> {
    let size = model.config.encoder;
    let rows = subsample::frames(features.len() / MELS);
    let padded = rows.next_multiple_of(STRIP);
    let need = subsample::SCRATCH.max((rows + KERNEL) * STRIP).max(rows * size.head() + size.head()).max(ROWS * padded).max(size.inner);
    let scratch = Scratch::new(pool.threads(), need)?;
    let mut run = Run { isa, pool, model, rows, turns: turns(rows, size.head()), scratch };
    let mut x = alloc::<f32>(rows * size.width)?;
    let widest = size.width.max(size.inner).max(INNER).max(model.config.decoder.width);
    let mut w = Work {
        feed: Feed::new(rows, widest)?,
        strips: alloc(rows * widest)?,
        queries: alloc(rows * size.width)?,
        keys: alloc(padded * size.width)?,
        values: alloc(rows * size.width)?,
    };
    run.subsample(features, &mut w);
    let next = |i: usize| model.encoder.get(i).map_or(&model.encoder_norm, |l| &l.ff1.norm);
    run.add(&mut x, 1.0, next(0), &mut w);
    let mut for_pieces = alloc::<f32>(rows * size.width)?;
    for (i, layer) in model.encoder.iter().enumerate() {
        run.layer(layer, next(i + 1), &mut x, &mut w);
        if i == model.config.piece_layer {
            for_pieces.copy_from_slice(&x);
        }
    }
    run.product(&model.bridge, &mut w);
    run.take(model.bridge.cols, &mut w);
    Ok(Encoded { feed: w.feed, for_pieces, rows })
}

impl Run<'_> {
    fn subsample(&mut self, features: &[f32], w: &mut Work) {
        let (isa, model, scratch) = (self.isa, self.model, &self.scratch);
        let parts = w.feed.parts(self.rows, INNER, subsample::CHUNK);
        self.pool.run(self.rows.div_ceil(subsample::CHUNK), &|i, worker| {
            isa.run(Subsample { model, features, first: i * subsample::CHUNK, scratch: &mut scratch.get(worker), to: parts.take(i) });
        });
        drop(parts);
        self.product(&model.project, w);
    }

    fn layer(&mut self, l: &EncoderLayer, next: &[f32], x: &mut [f32], w: &mut Work) {
        self.feed_forward(&l.ff1, w);
        self.add(x, 0.5, &l.attention.norm, w);
        self.attention(&l.attention, w);
        self.add(x, 1.0, &l.conv_norm, w);
        self.convolution(l, w);
        self.add(x, 1.0, &l.ff2.norm, w);
        self.feed_forward(&l.ff2, w);
        self.add(x, 0.5, next, w);
    }

    fn feed_forward(&mut self, f: &FeedForward, w: &mut Work) {
        gated_product(self.isa, self.pool, w.feed.input(self.rows), &f.gate, &f.up, &mut w.strips);
        self.take(f.down.deep, w);
        self.product(&f.down, w);
    }

    fn product(&mut self, mat: &Mat, w: &mut Work) {
        product(self.isa, self.pool, w.feed.input(self.rows), mat, &mut w.strips);
    }

    /// The last product becomes the next one's input.
    fn take(&mut self, deep: usize, w: &mut Work) {
        let (isa, rows, scratch) = (self.isa, self.rows, &self.scratch);
        let strips = &w.strips.as_chunks::<STRIP>().0[..rows * deep / STRIP];
        let parts = w.feed.parts(rows, deep, LIGHT);
        self.pool.run(rows.div_ceil(LIGHT), &|i, worker| {
            isa.run(Take { strips, rows, first: i * LIGHT, tmp: &mut scratch.get(worker), to: parts.take(i) });
        });
    }

    /// Adds the last product to `x`, which, normalised, becomes the next one's input.
    fn add(&mut self, x: &mut [f32], factor: f32, norm: &[f32], w: &mut Work) {
        let (isa, rows, scratch, width) = (self.isa, self.rows, &self.scratch, norm.len());
        let strips = &w.strips.as_chunks::<STRIP>().0[..rows * width / STRIP];
        let parts = w.feed.parts(rows, width, LIGHT);
        let x = Parts::new(x, LIGHT * width);
        self.pool.run(rows.div_ceil(LIGHT), &|i, worker| {
            isa.run(Add { strips, rows, first: i * LIGHT, factor, x: x.take(i), norm, tmp: &mut scratch.get(worker), to: parts.take(i) });
        });
    }

    fn attention(&mut self, l: &Attention, w: &mut Work) {
        let (isa, scratch, rows, turns) = (self.isa, &self.scratch, self.rows, &self.turns);
        let (width, head) = (l.q.deep, l.q_norm.len());
        let heads = width / head;
        let padded = rows.next_multiple_of(STRIP);
        {
            let x = w.feed.input(rows);
            let queries = Parts::new(&mut w.queries, rows * head);
            let keys = Parts::new(&mut w.keys, padded * head);
            let values = Parts::new(&mut w.values, rows * head);
            self.pool.run(3 * heads, &|i, worker| {
                let of = |mat| Product { x, mat, first: i % heads * head / STRIP, then: Then::Keep };
                let mut scratch = scratch.get(worker);
                let (tmp, row) = scratch.split_at_mut(rows * head);
                let tmp = tmp.as_chunks_mut::<STRIP>().0;
                match i / heads {
                    0 => {
                        isa.run(ProductTo(of(&l.q), &mut *tmp));
                        let to = Placed::InRows(queries.take(i % heads));
                        isa.run(Heads { strips: tmp, rows, norm: &l.q_norm, scale: 1.0 / (head as f32).sqrt(), turns: Some(turns), row, to });
                    }
                    1 => {
                        isa.run(ProductTo(of(&l.k), &mut *tmp));
                        let to = Placed::Panels(keys.take(i % heads));
                        isa.run(Heads { strips: tmp, rows, norm: &l.k_norm, scale: 1.0, turns: Some(turns), row, to });
                    }
                    _ => isa.run(ProductTo(of(&l.v), values.take(i % heads).as_chunks_mut::<STRIP>().0)),
                }
            });
        }
        const BLOCK: usize = 8 * ROWS;
        let jobs: Vec<(usize, usize)> = (0..heads).flat_map(|h| (0..rows).step_by(BLOCK).map(move |first| (h, first))).collect();
        let joined = &mut w.strips[..rows * width];
        let parts = Parts::sizes(joined, jobs.iter().map(|(_, first)| BLOCK.min(rows - first) * head));
        self.pool.run(jobs.len(), &|i, worker| {
            let (h, first) = jobs[i];
            let out = parts.take(i);
            isa.run(Attend {
                len: rows,
                queries: &w.queries[(h * rows + first) * head..][..out.len()],
                keys: w.keys[h * padded * head..].as_chunks::<STRIP>().0,
                values: w.values[h * rows * head..].as_chunks::<STRIP>().0,
                stride: rows,
                dim: head,
                tmp: &mut scratch.get(worker),
                out,
            });
        });
        drop(parts);
        let joined = &w.strips[..rows * width];
        let parts = w.feed.parts(rows, width, LIGHT);
        self.pool.run(rows.div_ceil(LIGHT), &|i, worker| {
            isa.run(Join { heads: joined, head, rows, first: i * LIGHT, tmp: &mut scratch.get(worker), to: parts.take(i) });
        });
        drop(parts);
        self.product(&l.out, w);
    }

    fn convolution(&mut self, l: &EncoderLayer, w: &mut Work) {
        let (isa, scratch, rows) = (self.isa, &self.scratch, self.rows);
        let half = l.point1.strips() / 2;
        let runs = guided(half, self.pool.threads(), 4);
        let x = w.feed.input(rows);
        let parts = Parts::sizes(&mut w.strips, runs.iter().map(|r| r.1 * rows * STRIP));
        self.pool.run(runs.len(), &|i, worker| {
            let out = parts.take(i).as_chunks_mut::<STRIP>().0;
            let first = runs[i].0;
            isa.run(ProductTo(Product { x, mat: &l.point1, first, then: Then::Keep }, &mut *out));
            isa.run(ProductTo(Product { x, mat: &l.point1, first: half + first, then: Then::Gate }, &mut *out));
            for (k, out) in out.chunks_exact_mut(rows).enumerate() {
                isa.run(Depth { weight: &l.depth[first + k], bias: &l.depth_bias[first + k], tmp: &mut scratch.get(worker), x: out });
            }
        });
        drop(parts);
        self.take(l.point2.deep, w);
        self.product(&l.point2, w);
    }
}

pub enum Placed<'a> {
    /// `[row][head size]`
    InRows(&'a mut [f32]),
    /// `[frame strip][head size][16]`
    Panels(&'a mut [f32]),
}

/// One head's queries or keys: normalised, scaled and turned by their position.
pub struct Heads<'a> {
    pub strips: &'a [Strip],
    pub rows: usize,
    pub norm: &'a [f32],
    pub scale: f32,
    pub turns: Option<&'a [f32]>,
    pub row: &'a mut [f32],
    pub to: Placed<'a>,
}

impl Kernel for Heads<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Heads { strips, rows, norm, scale, turns, row, mut to } = self;
        let head = norm.len();
        let mut got = [0.0; MOST_HEAD];
        let (got, row) = (&mut got[..head], &mut row[..head]);
        for i in 0..rows {
            gather(strips, rows, i, got);
            rms_norm(s, norm, got, row);
            if scale != 1.0 {
                row.iter_mut().for_each(|v| *v *= scale);
            }
            if let Some(turns) = turns {
                rotate(s, &turns[i * head..][..head], row);
            }
            match &mut to {
                Placed::InRows(to) => to[i * head..][..head].copy_from_slice(row),
                Placed::Panels(to) => {
                    let to = to[i / STRIP * STRIP * head..].as_chunks_mut::<STRIP>().0;
                    to.iter_mut().zip(row.iter()).for_each(|(to, v)| to[i % STRIP] = *v);
                }
            }
        }
    }
}

/// `[head][row][head size]` back into whole rows.
pub struct Join<'a> {
    pub heads: &'a [f32],
    pub head: usize,
    pub rows: usize,
    pub first: usize,
    pub tmp: &'a mut [f32],
    pub to: Rows<'a>,
}

impl Kernel for Join<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Join { heads, head, rows, first, tmp, mut to } = self;
        let width = heads.len() / rows;
        for i in 0..to.len() {
            for (h, out) in tmp[..width].chunks_exact_mut(head).enumerate() {
                out.copy_from_slice(&heads[(h * rows + first + i) * head..][..head]);
            }
            to.put(s, i, &tmp[..width]);
        }
    }
}

struct Depth<'a> {
    weight: &'a [Strip; KERNEL],
    bias: &'a Strip,
    tmp: &'a mut [f32],
    x: &'a mut [Strip],
}

impl Kernel for Depth<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        const SIDE: usize = KERNEL / 2;
        let n = self.x.len();
        let padded = &mut self.tmp.as_chunks_mut::<STRIP>().0[..n + 2 * SIDE];
        padded[..SIDE].fill([0.0; STRIP]);
        padded[SIDE..SIDE + n].copy_from_slice(self.x);
        padded[SIDE + n..].fill([0.0; STRIP]);
        depthwise(s, padded, self.weight, self.bias, self.x);
    }
}
