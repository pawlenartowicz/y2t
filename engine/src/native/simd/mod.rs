#[cfg(target_arch = "wasm32")]
mod wasm;

use std::array::from_fn;

/// Eight-lane operations. Every implementation gives the same bits, except that `fma` may round once or twice.
pub trait Simd: Copy {
    type F: Copy;
    type I: Copy;
    fn splat(self, v: f32) -> Self::F;
    fn load(self, a: &[f32; 8]) -> Self::F;
    fn store(self, a: &mut [f32; 8], v: Self::F);
    fn add(self, a: Self::F, b: Self::F) -> Self::F;
    fn sub(self, a: Self::F, b: Self::F) -> Self::F;
    fn mul(self, a: Self::F, b: Self::F) -> Self::F;
    fn div(self, a: Self::F, b: Self::F) -> Self::F;
    /// `a * b + c`; whether the product is rounded before the sum depends on the implementation and the CPU.
    fn fma(self, a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    /// `if a < b { a } else { b }`, so a NaN in `a` yields `b`.
    fn min(self, a: Self::F, b: Self::F) -> Self::F;
    /// `if a > b { a } else { b }`, so a NaN in `a` yields `b`.
    fn max(self, a: Self::F, b: Self::F) -> Self::F;
    /// Nearest even; NaN and out of range become `i32::MIN`.
    fn round(self, a: Self::F) -> Self::I;
    fn to_f32(self, a: Self::I) -> Self::F;
    fn isplat(self, v: i32) -> Self::I;
    fn iload(self, a: &[i32; 8]) -> Self::I;
    fn iadd(self, a: Self::I, b: Self::I) -> Self::I;
    fn isub(self, a: Self::I, b: Self::I) -> Self::I;
    fn imul(self, a: Self::I, b: Self::I) -> Self::I;
    /// `2^n` for `n` in -126..=127.
    fn pow2(self, n: Self::I) -> Self::F;
    /// Adds `a[0]*b[4i] + a[1]*b[4i+1] + a[2]*b[4i+2] + a[3]*b[4i+3]` to lane `i`; `a` are the bytes of `quad`, 0..=127.
    /// Above 127 the result would depend on the CPU.
    fn dot4(self, acc: Self::I, quad: [u8; 4], b: &[i8; 32]) -> Self::I;
    /// Lanes clamped to 0..=255.
    fn store_u8(self, out: &mut [u8; 32], v: [Self::I; 4]);
}

/// Work that can run at any level.
pub trait Kernel {
    type Out;
    fn run<S: Simd>(self, s: S) -> Self::Out;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Plain,
    #[cfg(target_arch = "wasm32")]
    Wasm,
}

/// An implementation of `Simd` that this program contains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Isa(Level);

impl Isa {
    pub const PLAIN: Isa = Isa(Level::Plain);

    /// Every level of this program, slowest first.
    pub fn available() -> Vec<Isa> {
        vec![
            Isa::PLAIN,
            #[cfg(target_arch = "wasm32")]
            Isa(Level::Wasm),
        ]
    }

    #[cfg(test)]
    pub fn name(self) -> &'static str {
        match self.0 {
            Level::Plain => "plain",
            #[cfg(target_arch = "wasm32")]
            Level::Wasm => "wasm",
        }
    }

    #[inline]
    pub fn run<K: Kernel>(self, k: K) -> K::Out {
        match self.0 {
            Level::Plain => k.run(Plain),
            #[cfg(target_arch = "wasm32")]
            Level::Wasm => k.run(wasm::Wasm),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Plain;

/// Fused multiply-add through `f64`: the product is exact there, and rounding the sum to odd avoids rounding twice.
#[inline(always)]
fn fma32(a: f32, b: f32, c: f32) -> f32 {
    let p = a as f64 * b as f64;
    let c = c as f64;
    let s = p + c;
    let t = s - p;
    let err = (p - (s - t)) + (c - t);
    let bits = s.to_bits();
    let inexact = err != 0.0 && bits & 1 == 0 && s.is_finite();
    let toward = if (err > 0.0) == (s > 0.0) { 1i64 } else { -1 };
    let odd = bits.wrapping_add_signed(if inexact { toward } else { 0 });
    f64::from_bits(odd) as f32
}

impl Simd for Plain {
    type F = [f32; 8];
    type I = [i32; 8];
    #[inline(always)]
    fn splat(self, v: f32) -> [f32; 8] {
        [v; 8]
    }
    #[inline(always)]
    fn load(self, a: &[f32; 8]) -> [f32; 8] {
        *a
    }
    #[inline(always)]
    fn store(self, a: &mut [f32; 8], v: [f32; 8]) {
        *a = v;
    }
    #[inline(always)]
    fn add(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    fn sub(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] - b[i])
    }
    #[inline(always)]
    fn mul(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] * b[i])
    }
    #[inline(always)]
    fn div(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] / b[i])
    }
    #[inline(always)]
    fn fma(self, a: [f32; 8], b: [f32; 8], c: [f32; 8]) -> [f32; 8] {
        from_fn(|i| fma32(a[i], b[i], c[i]))
    }
    #[inline(always)]
    fn min(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| if a[i] < b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    fn max(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| if a[i] > b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    fn round(self, a: [f32; 8]) -> [i32; 8] {
        a.map(|v| if (-2147483648.0..2147483648.0).contains(&v) { v.round_ties_even() as i32 } else { i32::MIN })
    }
    #[inline(always)]
    fn to_f32(self, a: [i32; 8]) -> [f32; 8] {
        a.map(|v| v as f32)
    }
    #[inline(always)]
    fn isplat(self, v: i32) -> [i32; 8] {
        [v; 8]
    }
    #[inline(always)]
    fn iload(self, a: &[i32; 8]) -> [i32; 8] {
        *a
    }
    #[inline(always)]
    fn iadd(self, a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        from_fn(|i| a[i].wrapping_add(b[i]))
    }
    #[inline(always)]
    fn isub(self, a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        from_fn(|i| a[i].wrapping_sub(b[i]))
    }
    #[inline(always)]
    fn imul(self, a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        from_fn(|i| a[i].wrapping_mul(b[i]))
    }
    #[inline(always)]
    fn pow2(self, n: [i32; 8]) -> [f32; 8] {
        n.map(|v| f32::from_bits((v.wrapping_add(127) as u32) << 23))
    }
    #[inline(always)]
    fn dot4(self, acc: [i32; 8], q: [u8; 4], b: &[i8; 32]) -> [i32; 8] {
        from_fn(|i| (0..4).fold(acc[i], |s, j| s.wrapping_add(q[j] as i32 * b[4 * i + j] as i32)))
    }
    #[inline(always)]
    fn store_u8(self, out: &mut [u8; 32], v: [[i32; 8]; 4]) {
        for (o, x) in out.iter_mut().zip(v.as_flattened()) {
            *o = (*x).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 16) as u32
    }

    #[test]
    fn plain_fma_rounds_once() {
        let mut r = 0x1234_5678_9abc_def1u64;
        for i in 0..4_000_000u32 {
            let mut v = || {
                let b = noise(&mut r);
                // Exponents close together make cancellation and halfway cases common.
                f32::from_bits(b & 0x807f_ffff | ((115 + (b >> 23) % 24) << 23))
            };
            let (a, b, mut c) = (v(), v(), v());
            if i % 3 == 0 {
                c = -(a * b);
            } else if i % 3 == 1 {
                c = f32::from_bits((a * b).to_bits() & 0xff80_0000 | (0x80_0000 * (i % 26)));
            }
            assert_eq!(fma32(a, b, c).to_bits(), a.mul_add(b, c).to_bits(), "{a} {b} {c}");
        }
    }

    fn same_nan(x: f32) -> u32 {
        if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() }
    }

    struct All<'a>(&'a [u32; 8], &'a [u32; 8], &'a [u32; 8]);
    impl Kernel for All<'_> {
        /// The results of `fma`, then all others.
        type Out = ([u32; 8], Vec<u32>);
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let f = |x: &[u32; 8]| s.load(&x.map(f32::from_bits));
            let (a, b, c) = (f(self.0), f(self.1), f(self.2));
            let bits = |v: S::F| {
                let mut t = [0.0f32; 8];
                s.store(&mut t, v);
                t.map(same_nan)
            };
            let mut out = Vec::new();
            let mut put = |v: S::F| out.extend(bits(v));
            for v in [s.add(a, b), s.sub(a, b), s.mul(a, b), s.div(a, b), s.min(a, b), s.max(a, b)] {
                put(v);
            }
            let i = s.round(a);
            put(s.to_f32(i));
            put(s.to_f32(s.iadd(i, s.isplat(77))));
            put(s.to_f32(s.isub(i, s.iload(&self.1.map(|x| x as i32)))));
            put(s.to_f32(s.imul(i, s.iload(&self.1.map(|x| x as i32)))));
            put(s.pow2(s.iload(&self.0.map(|x| (x as i8).max(-126) as i32))));
            let bytes: [i8; 32] = from_fn(|k| (self.1[k / 4] >> (8 * (k % 4))) as i8);
            put(s.to_f32(s.dot4(i, self.2[0].to_le_bytes().map(|q| q & 127), &bytes)));
            for weight in [-128, -127, 127] {
                put(s.to_f32(s.dot4(s.isplat(0), [127; 4], &[weight; 32])));
            }
            let mut u = [0u8; 32];
            s.store_u8(&mut u, [i, s.round(b), s.round(c), s.isplat(i32::MIN)]);
            out.extend(u.map(u32::from));
            (bits(s.fma(a, b, c)), out)
        }
    }

    #[test]
    fn every_level_gives_the_same_bits_but_for_fma() {
        let mut r = 99u64;
        let special = [0, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 1, 0x4f00_0000, 0xcf00_0000, 0x3f00_0000, 0x4020_0000];
        for round in 0..20_000 {
            let mut v = |wild: bool| -> [u32; 8] {
                from_fn(|_| {
                    let x = noise(&mut r);
                    match x % 16 {
                        0 if wild => special[(x >> 8) as usize % special.len()],
                        1..8 => x & 0x807f_ffff | ((120 + (x >> 23) % 16) << 23),
                        _ if wild => x,
                        _ => x & 0x807f_ffff | (130 << 23),
                    }
                })
            };
            let (a, b, c) = (v(round % 2 == 0), v(round % 2 == 0), v(false));
            let (once, plain) = Isa::PLAIN.run(All(&a, &b, &c));
            let twice: [u32; 8] = from_fn(|i| same_nan(f32::from_bits(a[i]) * f32::from_bits(b[i]) + f32::from_bits(c[i])));
            for isa in Isa::available() {
                let (fma, others) = isa.run(All(&a, &b, &c));
                assert_eq!(plain, others, "{} {a:x?} {b:x?} {c:x?}", isa.name());
                assert!((0..8).all(|i| fma[i] == once[i] || fma[i] == twice[i]), "{} {fma:x?} {a:x?} {b:x?} {c:x?}", isa.name());
            }
        }
    }
}
