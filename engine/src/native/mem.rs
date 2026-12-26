use std::io;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

mod sealed {
    pub trait Sealed {}
}

/// Element types for which any bit pattern, including zero, is a valid value.
pub trait Pod: Copy + Send + Sync + sealed::Sealed + 'static {}
macro_rules! pod {
    ($($t:ty)*) => { $(impl sealed::Sealed for $t {} impl Pod for $t {})* };
}
pod!(u8 f32);

/// Zeroed memory at a multiple of 4096. A lack of it is an error instead of a crash.
pub struct Buf<T: Pod> {
    data: *mut T,
    len: usize,
    _own: PhantomData<T>,
}

// SAFETY: the memory is owned by exactly one `Buf`, and `T` itself is `Send + Sync`.
unsafe impl<T: Pod> Send for Buf<T> {}
// SAFETY: shared access only hands out `&[T]`.
unsafe impl<T: Pod> Sync for Buf<T> {}

impl<T: Pod> Buf<T> {
    pub fn new(len: usize) -> io::Result<Self> {
        if len == 0 {
            return Ok(Buf::default());
        }
        let bytes = len.checked_mul(size_of::<T>()).filter(|&b| b <= isize::MAX as usize);
        let bytes = bytes.ok_or_else(|| io::Error::from(io::ErrorKind::OutOfMemory))?;
        let data = map(bytes)?;
        Ok(Buf { data: data.cast(), len, _own: PhantomData })
    }
}

impl<T: Pod> Default for Buf<T> {
    fn default() -> Self {
        Buf { data: std::ptr::NonNull::dangling().as_ptr(), len: 0, _own: PhantomData }
    }
}

impl<T: Pod> Deref for Buf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `data` is aligned and valid for `len` initialised (zeroed) elements while `self` lives.
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }
}

impl<T: Pod> DerefMut for Buf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.data, self.len) }
    }
}

impl<T: Pod> Drop for Buf<T> {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: exactly the memory `new` got from `map`, given back once.
            unsafe { unmap(self.data.cast(), self.len * size_of::<T>()) };
        }
    }
}

fn layout(bytes: usize) -> io::Result<std::alloc::Layout> {
    std::alloc::Layout::from_size_align(bytes, 4096).map_err(|_| io::ErrorKind::OutOfMemory.into())
}

fn map(bytes: usize) -> io::Result<*mut u8> {
    // SAFETY: `Buf::new` never asks for zero bytes.
    let data = unsafe { std::alloc::alloc_zeroed(layout(bytes)?) };
    if data.is_null() { Err(io::ErrorKind::OutOfMemory.into()) } else { Ok(data) }
}

/// # Safety
/// `data` and `bytes` are from one call of `map`, and nothing uses that memory any more.
unsafe fn unmap(data: *mut u8, bytes: usize) {
    if let Ok(layout) = layout(bytes) {
        // SAFETY: as this function's own, with the layout `map` used.
        unsafe { std::alloc::dealloc(data, layout) };
    }
}

/// The same bytes as signed numbers.
pub fn signed(bytes: &[u8]) -> &[i8] {
    // SAFETY: both types have the same size and alignment, and any bit pattern is valid for both.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
}

/// Bytes that stay as they are until the program ends. In 32 bits a slice ends at 2 GiB; this does not.
#[derive(Clone, Copy)]
pub struct Bytes {
    start: *const u8,
    length: usize,
}

impl Bytes {
    /// # Safety
    /// The `length` bytes from `start` are written, and are never changed or given back.
    #[cfg(target_arch = "wasm32")]
    pub unsafe fn new(start: *const u8, length: usize) -> Bytes {
        Bytes { start, length }
    }

    pub fn get(self, from: usize, length: usize) -> Option<&'static [u8]> {
        if from.checked_add(length)? > self.length || length > isize::MAX as usize {
            return None;
        }
        // SAFETY: the range lies within the bytes, is no longer than a slice may be, and nothing ever changes it.
        Some(unsafe { std::slice::from_raw_parts(self.start.wrapping_add(from), length) })
    }
}

impl From<&'static [u8]> for Bytes {
    fn from(bytes: &'static [u8]) -> Bytes {
        Bytes { start: bytes.as_ptr(), length: bytes.len() }
    }
}
