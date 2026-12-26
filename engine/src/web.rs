//! The functions that JavaScript calls, all from the same thread. Two of them give out an address where JavaScript writes the input of the
//! next call. `answer` and `answer_length` say where the answer is: after `transcribe` the text and its words as JSON, and the error message
//! if `load` or `transcribe` gave `false`.
#![allow(unsafe_code)]

use crate::native::Bytes;
use crate::{Engine, Result};
use std::arch::wasm32::memory_grow;
use std::sync::{Mutex, OnceLock, PoisonError};

static ENGINE: OnceLock<Engine> = OnceLock::new();
static SAMPLES: Mutex<Vec<f32>> = Mutex::new(Vec::new());
static LANGUAGE: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static ANSWER: Mutex<String> = Mutex::new(String::new());

/// Replaces what is in `list` by `length` zeros. The address is 0 if memory runs out.
fn space<T: Clone + Default>(list: &Mutex<Vec<T>>, length: usize) -> *mut T {
    let mut list = list.lock().unwrap_or_else(PoisonError::into_inner);
    list.clear();
    if list.try_reserve_exact(length).is_err() {
        return std::ptr::null_mut();
    }
    list.resize(length, T::default());
    list.as_mut_ptr()
}

fn keep(result: Result<String>) -> bool {
    let ok = result.is_ok();
    *ANSWER.lock().unwrap_or_else(PoisonError::into_inner) = result.unwrap_or_else(|e| e.to_string());
    ok
}

/// Straight from the browser in pages of 64 KB, because the allocator gives at most 2 GiB at once. The address is 0 if memory runs out.
#[unsafe(no_mangle)]
extern "C" fn model_space(bytes: usize) -> *mut u8 {
    match memory_grow::<0>(bytes.div_ceil(1 << 16)) {
        usize::MAX => std::ptr::null_mut(),
        page => std::ptr::with_exposed_provenance_mut(page << 16),
    }
}

/// # Safety
/// `file` is from `model_space(bytes)`, JavaScript has written all of it, and nothing changes it any more.
#[unsafe(no_mangle)]
unsafe extern "C" fn load(file: *const u8, bytes: usize, threads: usize) -> bool {
    // SAFETY: as this function's own; the memory is never given back.
    let file = unsafe { Bytes::new(file, bytes) };
    keep(Engine::read(file, threads).map(|engine| {
        ENGINE.get_or_init(|| engine);
        String::new()
    }))
}

#[unsafe(no_mangle)]
extern "C" fn samples_space(count: usize) -> *mut f32 {
    space(&SAMPLES, count)
}

/// For the language as UTF-8.
#[unsafe(no_mangle)]
extern "C" fn language_space(bytes: usize) -> *mut u8 {
    space(&LANGUAGE, bytes)
}

#[unsafe(no_mangle)]
extern "C" fn transcribe() -> bool {
    let engine = ENGINE.get().expect("load comes first");
    let samples = SAMPLES.lock().unwrap_or_else(PoisonError::into_inner);
    let language = LANGUAGE.lock().unwrap_or_else(PoisonError::into_inner);
    let transcript = engine.transcribe(&samples, &String::from_utf8_lossy(&language));
    keep(transcript.map(|t| serde_json::to_string(&t).expect("text and numbers can always be written as JSON")))
}

#[unsafe(no_mangle)]
extern "C" fn answer() -> *const u8 {
    ANSWER.lock().unwrap_or_else(PoisonError::into_inner).as_ptr()
}

#[unsafe(no_mangle)]
extern "C" fn answer_length() -> usize {
    ANSWER.lock().unwrap_or_else(PoisonError::into_inner).len()
}
