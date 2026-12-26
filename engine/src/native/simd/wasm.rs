use super::Simd;
use std::arch::wasm32::*;

/// 128-bit SIMD with the relaxed instructions, which the whole program is compiled for.
#[derive(Clone, Copy)]
pub struct Wasm;

/// Two registers of four lanes.
type V = (v128, v128);

macro_rules! ops {
    ($(fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? $body:block)*) => { $(
        #[inline(always)]
        fn $name(self, $($a: $t),*) $(-> $r)? $body
    )* };
}

/// Any 32 bytes as two registers.
#[inline(always)]
fn read<T: Copy, const N: usize>(a: &[T; N]) -> V {
    const { assert!(size_of::<[T; N]>() == 32) };
    let a = a.as_ptr().cast::<v128>();
    // SAFETY: the reference covers exactly these 32 bytes, and `v128_load` needs no alignment.
    unsafe { (v128_load(a), v128_load(a.add(1))) }
}

#[inline(always)]
fn write<T: Copy, const N: usize>(a: &mut [T; N], v: V) {
    const { assert!(size_of::<[T; N]>() == 32) };
    let a = a.as_mut_ptr().cast::<v128>();
    // SAFETY: as in `read`, and the reference is exclusive.
    unsafe {
        v128_store(a, v.0);
        v128_store(a.add(1), v.1)
    }
}

/// The relaxed conversion is exact in range and depends on the computer outside, where its result is not used.
#[inline(always)]
fn round(a: v128) -> v128 {
    let fits = f32x4_lt(f32x4_abs(a), f32x4_splat(2147483648.0));
    v128_bitselect(i32x4_relaxed_trunc_f32x4(f32x4_nearest(a)), i32x4_splat(i32::MIN), fits)
}

impl Simd for Wasm {
    type F = V;
    type I = V;
    ops! {
        fn splat(v: f32) -> V { (f32x4_splat(v), f32x4_splat(v)) }
        fn load(a: &[f32; 8]) -> V { read(a) }
        fn store(a: &mut [f32; 8], v: V) { write(a, v) }
        fn add(a: V, b: V) -> V { (f32x4_add(a.0, b.0), f32x4_add(a.1, b.1)) }
        fn sub(a: V, b: V) -> V { (f32x4_sub(a.0, b.0), f32x4_sub(a.1, b.1)) }
        fn mul(a: V, b: V) -> V { (f32x4_mul(a.0, b.0), f32x4_mul(a.1, b.1)) }
        fn div(a: V, b: V) -> V { (f32x4_div(a.0, b.0), f32x4_div(a.1, b.1)) }
        fn fma(a: V, b: V, c: V) -> V { (f32x4_relaxed_madd(a.0, b.0, c.0), f32x4_relaxed_madd(a.1, b.1, c.1)) }
        // `f32x4_pmin(x, y)` is `if y < x { y } else { x }`, so the operands change places; `f32x4_min` would hand on a NaN from either side.
        fn min(a: V, b: V) -> V { (f32x4_pmin(b.0, a.0), f32x4_pmin(b.1, a.1)) }
        fn max(a: V, b: V) -> V { (f32x4_pmax(b.0, a.0), f32x4_pmax(b.1, a.1)) }
        fn round(a: V) -> V { (round(a.0), round(a.1)) }
        fn to_f32(a: V) -> V { (f32x4_convert_i32x4(a.0), f32x4_convert_i32x4(a.1)) }
        fn isplat(v: i32) -> V { (i32x4_splat(v), i32x4_splat(v)) }
        fn iload(a: &[i32; 8]) -> V { read(a) }
        fn iadd(a: V, b: V) -> V { (i32x4_add(a.0, b.0), i32x4_add(a.1, b.1)) }
        fn isub(a: V, b: V) -> V { (i32x4_sub(a.0, b.0), i32x4_sub(a.1, b.1)) }
        fn imul(a: V, b: V) -> V { (i32x4_mul(a.0, b.0), i32x4_mul(a.1, b.1)) }
        fn pow2(n: V) -> V {
            let one = |n| i32x4_shl(i32x4_add(n, i32x4_splat(127)), 23);
            (one(n.0), one(n.1))
        }
        fn dot4(acc: V, quad: [u8; 4], b: &[i8; 32]) -> V {
            let (a, b) = (i32x4_splat(i32::from_le_bytes(quad)), read(b));
            // The second operand is the one limited to 7 bits.
            (i32x4_relaxed_dot_i8x16_i7x16_add(b.0, a, acc.0), i32x4_relaxed_dot_i8x16_i7x16_add(b.1, a, acc.1))
        }
        fn store_u8(out: &mut [u8; 32], v: [V; 4]) {
            let half = |a: V, b: V| u8x16_narrow_i16x8(i16x8_narrow_i32x4(a.0, a.1), i16x8_narrow_i32x4(b.0, b.1));
            write(out, (half(v[0], v[1]), half(v[2], v[3])))
        }
    }
}
