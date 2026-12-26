//! Writes the text token by token, always the likeliest one.

use crate::config::MOST_HEAD;
use crate::encoder::{Encoded, Heads, Join, Placed};
use crate::error::Result;
use crate::flow::{Attend, Feed, Input, Product, ProductTo, Rows, Scratch, alloc, gather};
use crate::kernels::{ROWS, STRIP, Strip, Then, rms_norm, rotate, turns};
use crate::model::{Attention, DecoderLayer, FeedForward, Mat, Model};
use crate::native::{Buf, Isa, Kernel, Pool, Simd};
use crate::parts::Parts;
use std::sync::atomic::{AtomicBool, Ordering};

/// Keys and values of the self-attention.
struct Memory {
    /// `[layer][head][position / 16][head size][position % 16]`
    keys: Buf<f32>,
    /// `[layer][head][channel strip][position][channel]`
    values: Buf<f32>,
    /// Positions there is room for.
    room: usize,
}

/// Keys and values of the cross-attention.
struct Heard {
    /// `[layer][head][frame / 16][head size][frame % 16]`
    keys: Buf<f32>,
    /// `[layer][head][channel strip][frame][channel]`
    values: Buf<f32>,
    /// Size of a head's keys.
    padded: usize,
}

struct Run<'a> {
    isa: Isa,
    pool: &'a mut Pool,
    model: &'a Model,
    encoded: &'a Encoded,
    memory: Memory,
    heard: Heard,
    turns: Vec<f32>,
    feed: Feed,
    strips: Buf<f32>,
    /// An attention's results, `[head][row][head size]`.
    joined: Buf<f32>,
    row: Vec<f32>,
    scratch: Scratch,
    x: Vec<f32>,
    logits: Vec<Strip>,
}

/// At most `most` tokens.
pub fn write(isa: Isa, pool: &mut Pool, model: &Model, encoded: &Encoded, prompt: &[u32], most: usize) -> Result<Vec<u32>> {
    let mut run = Run::new(isa, pool, model, encoded, prompt.len() + most, prompt.len())?;
    let mut said = Vec::new();
    let mut next = run.step(prompt, 0);
    while next != model.config.end {
        said.push(next);
        if said.len() == most {
            break;
        }
        next = run.step(&[next], prompt.len() + said.len() - 1);
    }
    Ok(said)
}

/// Keys and values of the encoder's output for every decoder layer.
fn hear(isa: Isa, pool: &mut Pool, model: &Model, encoded: &Encoded) -> Result<Heard> {
    let size = model.config.decoder;
    let (rows, head) = (encoded.rows, size.head);
    let padded = rows.next_multiple_of(STRIP) * head;
    let heads = size.layers * size.heads;
    let mut heard = Heard { keys: alloc(heads * padded)?, values: alloc(heads * rows * head)?, padded };
    let scratch = Scratch::new(pool.threads(), rows * head + head)?;
    let keys = Parts::new(&mut heard.keys, padded);
    let values = Parts::new(&mut heard.values, rows * head);
    let x = encoded.feed.input(rows);
    pool.run(2 * heads, &|i, worker| {
        let (at, head_number) = (i / 2, i / 2 % size.heads);
        let l = &model.decoder[at / size.heads].cross;
        let of = |mat| Product { x, mat, first: head_number * head / STRIP, then: Then::Keep };
        if i % 2 == 0 {
            isa.run(ProductTo(of(&l.v), values.take(at).as_chunks_mut::<STRIP>().0));
            return;
        }
        let mut scratch = scratch.get(worker);
        let (strips, row) = scratch.split_at_mut(rows * head);
        let strips = strips.as_chunks_mut::<STRIP>().0;
        isa.run(ProductTo(of(&l.k), &mut *strips));
        let to = Placed::Panels(keys.take(at));
        isa.run(Heads { strips, rows, norm: &l.k_norm, scale: 1.0, turns: None, row, to });
    });
    drop((keys, values));
    Ok(heard)
}

impl<'a> Run<'a> {
    /// For at most `rows` tokens at a time.
    fn new(isa: Isa, pool: &'a mut Pool, model: &'a Model, encoded: &'a Encoded, room: usize, rows: usize) -> Result<Run<'a>> {
        let size = model.config.decoder;
        let room = room.next_multiple_of(STRIP);
        let frames = encoded.rows.next_multiple_of(STRIP);
        let widest = size.width.max(size.inner).max(size.heads * size.head);
        let own = size.layers * size.shared * room * size.head;
        let scratch = Scratch::new(pool.threads(), ROWS * frames.max(room) + (3 * rows + 2) * size.heads * size.head)?;
        let heard = hear(isa, pool, model, encoded)?;
        Ok(Run {
            isa,
            pool,
            model,
            encoded,
            memory: Memory { keys: alloc(own)?, values: alloc(own)?, room },
            heard,
            turns: turns(room, size.head),
            feed: Feed::new(rows, widest)?,
            strips: alloc(rows * widest)?,
            joined: alloc(rows * size.heads * size.head)?,
            row: vec![0.0; widest],
            scratch,
            x: vec![0.0; rows * size.width],
            logits: vec![[0.0; STRIP]; size.vocab / STRIP],
        })
    }

    /// Computes these tokens, of which the first is at position `first`, and returns the likeliest one after them.
    fn step(&mut self, tokens: &[u32], first: usize) -> u32 {
        let (isa, model) = (self.isa, self.model);
        let (rows, width) = (tokens.len(), model.config.decoder.width);
        for (&token, x) in tokens.iter().zip(self.x.chunks_exact_mut(width)) {
            model.embed(token, x);
        }
        for (i, layer) in model.decoder.iter().enumerate() {
            self.layer(i, layer, rows, first);
        }
        let to = &mut self.feed.parts(1, width, 1).take_all();
        isa.run(Normed { x: &self.x[(rows - 1) * width..][..width], norm: &model.decoder_norm, row: 0, tmp: &mut self.row, to });
        self.best()
    }

    fn best(&mut self) -> u32 {
        let (isa, mat) = (self.isa, &self.model.logits);
        let x = self.feed.input(1);
        let count = SHARES * self.pool.threads();
        let run = |i: usize| mat.strips() * i / count..mat.strips() * (i + 1) / count;
        let parts = Parts::sizes(&mut self.logits, (0..count).map(|i| run(i).len()));
        let mut top = vec![(f32::MIN, 0u32); count];
        let tops = Parts::new(&mut top, 1);
        shares(self.pool, count, &|i, _| {
            let (first, out, top) = (run(i).start, parts.take(i), tops.take(i));
            isa.run(ProductTo(Product { x, mat, first, then: Then::Keep }, &mut *out));
            for (k, out) in out.iter().enumerate() {
                if out.iter().fold(f32::MIN, |a, &b| if b > a { b } else { a }) > top[0].0 {
                    for (c, &v) in out.iter().enumerate() {
                        if v > top[0].0 {
                            top[0] = (v, ((first + k) * STRIP + c) as u32);
                        }
                    }
                }
            }
        });
        drop((parts, tops));
        top.into_iter().fold((f32::MIN, 0), |a, b| if b.0 > a.0 { b } else { a }).1
    }

    fn layer(&mut self, number: usize, l: &DecoderLayer, rows: usize, first: usize) {
        self.normed(&l.own.norm, rows);
        self.own_attention(number, &l.own, rows, first);
        self.add(rows, l.own.out.cols);
        self.normed(&l.cross.norm, rows);
        self.cross_attention(number, &l.cross, rows);
        self.add(rows, l.cross.out.cols);
        self.normed(&l.ff.norm, rows);
        self.feed_forward(&l.ff, rows);
        self.add(rows, l.ff.down.cols);
    }

    fn normed(&mut self, norm: &[f32], rows: usize) {
        let width = norm.len();
        let to = &mut self.feed.parts(rows, width, rows).take_all();
        for (row, x) in self.x.chunks_exact(width).take(rows).enumerate() {
            self.isa.run(Normed { x, norm, row, tmp: &mut self.row, to });
        }
    }

    /// `x += strips`
    fn add(&mut self, rows: usize, width: usize) {
        let strips = self.strips.as_chunks::<STRIP>().0;
        for (row, x) in self.x.chunks_exact_mut(width).take(rows).enumerate() {
            for (k, x) in x.as_chunks_mut::<STRIP>().0.iter_mut().enumerate() {
                x.iter_mut().zip(&strips[k * rows + row]).for_each(|(x, a)| *x += a);
            }
        }
    }

    /// The product of the first `rows` rows; that with `over` goes into its results.
    fn product(&mut self, rows: usize, mat: &Mat, over: Option<&Mat>) {
        product(self.isa, self.pool, self.feed.input(rows), mat, over, &mut self.strips);
    }

    fn feed_forward(&mut self, f: &FeedForward, rows: usize) {
        self.product(rows, &f.gate, Some(&f.up));
        let to = &mut self.feed.parts(rows, f.down.deep, rows).take_all();
        let strips = self.strips.as_chunks::<STRIP>().0;
        for row in 0..rows {
            self.isa.run(Gathered { strips, rows, row, tmp: &mut self.row, to });
        }
        self.product(rows, &f.down, None);
    }

    /// The heads' results are in `joined`; multiplies them by the attention's last matrix.
    fn finish_attention(&mut self, l: &Attention, rows: usize) {
        let to = self.feed.parts(rows, l.out.deep, rows).take_all();
        let heads = &self.joined[..rows * l.out.deep];
        self.isa.run(Join { heads, head: l.q_norm.len(), rows, first: 0, tmp: &mut self.row, to });
        self.product(rows, &l.out, None);
    }

    fn own_attention(&mut self, number: usize, l: &Attention, rows: usize, first: usize) {
        let (isa, turns, scratch) = (self.isa, &self.turns, &self.scratch);
        let size = self.model.config.decoder;
        let (head, room, each) = (size.head, self.memory.room, size.heads / size.shared);
        let x = self.feed.input(rows);
        let layer = size.shared * room * head;
        let keys = Parts::new(&mut self.memory.keys[number * layer..][..layer], room * head);
        let values = Parts::new(&mut self.memory.values[number * layer..][..layer], room * head);
        let joined = Parts::new(&mut self.joined, each * rows * head);
        shares(self.pool, size.shared, &|h, worker| {
            let (keys, values, joined) = (keys.take(h), values.take(h), joined.take(h));
            let mut scratch = scratch.get(worker);
            let (q, rest) = scratch.split_at_mut(each * rows * head);
            let (k, rest) = rest.split_at_mut(rows * head);
            let (v, rest) = rest.split_at_mut(rows * head);
            let (queries, rest) = rest.split_at_mut(each * head);
            let (q, k, v) = (q.as_chunks_mut::<STRIP>().0, k.as_chunks_mut::<STRIP>().0, v.as_chunks_mut::<STRIP>().0);
            let of = |mat, h: usize| Product { x, mat, first: h * head / STRIP, then: Then::Keep };
            isa.run(ProductTo(of(&l.q, h * each), &mut *q));
            isa.run(ProductTo(of(&l.k, h), &mut *k));
            isa.run(ProductTo(of(&l.v, h), &mut *v));
            for row in 0..rows {
                let position = first + row;
                let turn = Some(&turns[position * head..][..head]);
                let key = &mut queries[..head];
                isa.run(Turned { strips: k, rows, row, norm: &l.k_norm, turn, scale: 1.0, out: &mut *key });
                let panel = keys[position / STRIP * STRIP * head..].as_chunks_mut::<STRIP>().0;
                panel.iter_mut().zip(&*key).for_each(|(to, v)| to[position % STRIP] = *v);
                let channels = values.as_chunks_mut::<STRIP>().0;
                (0..head / STRIP).for_each(|c| channels[c * room + position] = v[c * rows + row]);
            }
            for row in 0..rows {
                let position = first + row;
                let turn = Some(&turns[position * head..][..head]);
                for (i, out) in queries.chunks_exact_mut(head).enumerate() {
                    let strips = &q[i * rows * head / STRIP..];
                    isa.run(Turned { strips, rows, row, norm: &l.q_norm, turn, scale: 1.0 / (head as f32).sqrt(), out });
                }
                let (out, tmp) = rest.split_at_mut(each * head);
                isa.run(Attend {
                    len: position + 1,
                    queries,
                    keys: keys.as_chunks::<STRIP>().0,
                    values: values.as_chunks::<STRIP>().0,
                    stride: room,
                    dim: head,
                    tmp,
                    out: &mut *out,
                });
                for (i, out) in out.chunks_exact(head).enumerate() {
                    joined[(i * rows + row) * head..][..head].copy_from_slice(out);
                }
            }
        });
        drop((keys, values, joined));
        self.finish_attention(l, rows);
    }

    fn cross_attention(&mut self, number: usize, l: &Attention, rows: usize) {
        let (isa, scratch, heard, frames) = (self.isa, &self.scratch, &self.heard, self.encoded.rows);
        let size = self.model.config.decoder;
        let head = size.head;
        let x = self.feed.input(rows);
        let joined = Parts::new(&mut self.joined, rows * head);
        shares(self.pool, size.heads, &|h, worker| {
            let joined = joined.take(h);
            let mut scratch = scratch.get(worker);
            let (q, rest) = scratch.split_at_mut(rows * head);
            let (query, tmp) = rest.split_at_mut(head);
            let q = q.as_chunks_mut::<STRIP>().0;
            isa.run(ProductTo(Product { x, mat: &l.q, first: h * head / STRIP, then: Then::Keep }, &mut *q));
            let at = number * size.heads + h;
            for (row, out) in joined.chunks_exact_mut(head).enumerate() {
                isa.run(Turned { strips: q, rows, row, norm: &l.q_norm, turn: None, scale: 1.0 / (head as f32).sqrt(), out: &mut *query });
                isa.run(Attend {
                    len: frames,
                    queries: query,
                    keys: heard.keys[at * heard.padded..].as_chunks::<STRIP>().0,
                    values: heard.values[at * frames * head..].as_chunks::<STRIP>().0,
                    stride: frames,
                    dim: head,
                    tmp: &mut *tmp,
                    out,
                });
            }
        });
        drop(joined);
        self.finish_attention(l, rows);
    }
}

/// Shares per thread, so that others can take over most of what a thread without a CPU has left.
const SHARES: usize = 3;

/// Calls `task` once for each of `total` shares. A thread first takes those it always takes, whose weights may still be in its cache, then
/// what is left of the others': one that has to wait for a CPU would otherwise hold up all.
fn shares(pool: &mut Pool, total: usize, task: &(dyn Fn(usize, usize) + Sync)) {
    let taken: Vec<AtomicBool> = (0..total).map(|_| AtomicBool::new(false)).collect();
    let threads = pool.threads();
    pool.run(total, &|_, worker| {
        // As many calls as shares, so each call finds one.
        let free = |i: &usize| !taken[*i].swap(true, Ordering::Relaxed);
        let own = total * worker / threads..total * (worker + 1) / threads;
        if let Some(i) = own.chain((0..total).rev()).find(free) {
            task(i, worker);
        }
    });
}

/// Few rows, so the threads share the columns.
fn product(isa: Isa, pool: &mut Pool, x: Input<'_>, mat: &Mat, over: Option<&Mat>, out: &mut [f32]) {
    let count = SHARES * pool.threads();
    let run = |i: usize| mat.strips() * i / count..mat.strips() * (i + 1) / count;
    let parts = Parts::sizes(out, (0..count).map(|i| run(i).len() * x.rows * STRIP));
    shares(pool, count, &|i, _| {
        let first = run(i).start;
        let out = parts.take(i).as_chunks_mut::<STRIP>().0;
        let then = if over.is_some() { Then::Silu } else { Then::Keep };
        isa.run(ProductTo(Product { x, mat, first, then }, &mut *out));
        if let Some(mat) = over {
            isa.run(ProductTo(Product { x, mat, first, then: Then::Times }, out));
        }
    });
}

struct Normed<'a, 'b> {
    x: &'a [f32],
    norm: &'a [f32],
    row: usize,
    tmp: &'a mut [f32],
    to: &'a mut Rows<'b>,
}

impl Kernel for Normed<'_, '_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let tmp = &mut self.tmp[..self.x.len()];
        rms_norm(s, self.norm, self.x, tmp);
        self.to.put(s, self.row, tmp);
    }
}

struct Gathered<'a, 'b> {
    strips: &'a [Strip],
    rows: usize,
    row: usize,
    tmp: &'a mut [f32],
    to: &'a mut Rows<'b>,
}

impl Kernel for Gathered<'_, '_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let tmp = &mut self.tmp[..self.to.deep()];
        gather(self.strips, self.rows, self.row, tmp);
        self.to.put(s, self.row, tmp);
    }
}

/// One head of one row of `[strip][row][column]`, normalised, scaled and turned by its position.
struct Turned<'a> {
    strips: &'a [Strip],
    rows: usize,
    row: usize,
    norm: &'a [f32],
    turn: Option<&'a [f32]>,
    scale: f32,
    out: &'a mut [f32],
}

impl Kernel for Turned<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let mut x = [0.0; MOST_HEAD];
        let x = &mut x[..self.norm.len()];
        gather(self.strips, self.rows, self.row, x);
        rms_norm(s, self.norm, x, self.out);
        if self.scale != 1.0 {
            self.out.iter_mut().for_each(|v| *v *= self.scale);
        }
        if let Some(turn) = self.turn {
            rotate(s, turn, self.out);
        }
    }
}

/// The bits of the scores after 20 tokens, of which the first `together` are computed at once and the others one by one.
#[cfg(all(test, not(target_family = "wasm")))]
pub fn scores(isa: Isa, pool: &mut Pool, model: &Model, encoded: &Encoded, together: usize) -> Vec<u32> {
    let tokens: Vec<u32> = (0..20).map(|i| i * 7 % 50).collect();
    let mut run = Run::new(isa, pool, model, encoded, tokens.len(), together).unwrap();
    run.step(&tokens[..together], 0);
    for i in together..tokens.len() {
        run.step(&tokens[i..=i], i);
    }
    run.logits.as_flattened().iter().map(|v| v.to_bits()).collect()
}
