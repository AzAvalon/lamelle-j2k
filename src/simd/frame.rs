//! The alignment of a kernel's stack frame.

use core::{hint::black_box, mem::MaybeUninit};

/// Aligns the stack frame of the AVX2 or AVX-512 function that inlines it to 64 bytes, a cache
/// line. The compiler keeps there the vectors it has no register for, and by itself aligns the
/// frame to 16 bytes only: such a vector may then cross a page, which costs many cycles at each
/// access. Where it lands depends on what the callers and the libraries put on the stack, so the
/// same code is fast in one program and slow in another. The aligned frame takes a general
/// register, so call this only where it is measured to help.
#[inline(always)]
pub(crate) fn align_frame() {
    #[repr(align(64))]
    struct Line(MaybeUninit<[u8; 64]>);
    // The compiler must give the place to `black_box`, so it aligns the frame.
    black_box(&Line(MaybeUninit::uninit()).0);
}
