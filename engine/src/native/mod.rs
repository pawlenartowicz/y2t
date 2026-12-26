//! The only module with `unsafe` besides `web`: CPU intrinsics, zeroed memory, bytes as signed numbers, and lending a borrowed closure to pool threads.
#![allow(unsafe_code)]

mod mem;
mod pool;
mod simd;

pub use mem::{Buf, Bytes, Pod, signed};
pub use pool::Pool;
pub use simd::{Isa, Kernel, Simd};
