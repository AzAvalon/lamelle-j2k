// SPDX-License-Identifier: MIT OR Apache-2.0

//! Where the decisions of the coding passes come from: the MQ decoder, or raw bits (selective
//! arithmetic coding bypass, T.800 D.6).

use core::hint::select_unpredictable as select;

use super::super::arithmetic_decoder::{ArithmeticDecoder, ArithmeticDecoderContext};
use super::bypass::RawBits;
use super::neighbours::{Contexts, REFINEMENT, RUN_LENGTH, UNIFORM};
use super::passes::{RunSymbols, Symbols};

/// The MQ decoder and its contexts, by value: a pass keeps the registers in registers.
pub(super) struct Arithmetic<'a> {
    pub(super) decoder: ArithmeticDecoder<'a>,
    pub(super) contexts: Contexts,
}

impl Arithmetic<'_> {
    #[allow(clippy::inline_always, reason = "per-symbol MQ decode")]
    #[inline(always)]
    fn decode(&mut self, context: usize) -> u32 {
        self.decoder.read_bit(&mut self.contexts[context % 32])
    }

    /// The four decisions of a segmentation symbol (D.5).
    pub(super) fn segmentation_symbol(&mut self) -> u32 {
        (0..4).fold(0, |symbol, _| symbol << 1 | self.decode(UNIFORM))
    }
}

impl Symbols for Arithmetic<'_> {
    const USES_CONTEXTS: bool = true;

    #[inline(always)]
    fn significance(&mut self, context: usize) -> bool {
        self.decode(context) != 0
    }

    #[inline(always)]
    fn sign(&mut self, rule: impl FnOnce() -> (usize, u32)) -> u64 {
        let (context, xor_bit) = rule();
        u64::from(self.decode(context) ^ xor_bit)
    }

    #[inline(always)]
    fn refinement(&mut self, mut todo: u64, near: u64, later: u64) -> u64 {
        // With only three contexts, all can stay in registers.
        let [mut alone, mut some, mut again] = [0, 1, 2].map(|at| self.contexts[REFINEMENT + at]);
        let mut ones = 0;
        while todo != 0 {
            let bit = todo.isolate_lowest_one();
            todo &= todo - 1;
            let (is_later, is_near) = (later & bit != 0, near & bit != 0);
            let mut context: ArithmeticDecoderContext =
                select(is_later, again, select(is_near, some, alone));
            let one = self.decoder.read_bit(&mut context);
            again = select(is_later, context, again);
            some = select(is_near, context, some);
            alone = select(is_later | is_near, alone, context);
            ones |= bit & u64::from(one).wrapping_neg();
        }
        for (at, context) in [alone, some, again].into_iter().enumerate() {
            self.contexts[REFINEMENT + at] = context;
        }
        ones
    }
}

impl RunSymbols for Arithmetic<'_> {
    #[inline(always)]
    fn zero_columns(&mut self, columns: u32) -> (u32, Option<u32>) {
        let context = self.contexts[RUN_LENGTH];
        let mut zero = 0;
        // As long as 0 is the MPS, many columns can be decoded at once.
        if context.mps() == 0 {
            let run = self.decoder.mps_run(context);
            // Usually all of them. Asking first lets the CPU carry on with that assumption.
            if run >= columns {
                self.decoder.skip_mps_run(context, columns);
                return (columns, None);
            }
            zero = run;
            self.decoder.skip_mps_run(context, run);
        }
        if self.decode(RUN_LENGTH) == 0 {
            return (zero + 1, None);
        }
        let high = self.decode(UNIFORM);
        (zero, Some(high << 1 | self.decode(UNIFORM)))
    }
}

/// Raw bits. A pass has no way to stop in its middle: after a bit that cannot be read, all the
/// others read as zeros, and `failed` tells.
pub(super) struct Raw<'a> {
    bits: RawBits<'a>,
    pub(super) failed: bool,
}

impl<'a> Raw<'a> {
    pub(super) fn new(data: &'a [u8], strict: bool) -> Self {
        Self {
            bits: RawBits::new(data, strict),
            failed: false,
        }
    }

    #[allow(clippy::inline_always, reason = "per-bit raw decode")]
    #[inline(always)]
    fn bit(&mut self) -> u32 {
        if self.failed {
            return 0;
        }
        self.bits.read().unwrap_or_else(|| {
            self.failed = true;
            0
        })
    }

    /// The four bits of a segmentation symbol (D.5).
    pub(super) fn segmentation_symbol(&mut self) -> u32 {
        (0..4).fold(0, |symbol, _| symbol << 1 | self.bit())
    }
}

impl Symbols for Raw<'_> {
    const USES_CONTEXTS: bool = false;

    #[inline(always)]
    fn significance(&mut self, _context: usize) -> bool {
        self.bit() != 0
    }

    #[inline(always)]
    fn sign(&mut self, _rule: impl FnOnce() -> (usize, u32)) -> u64 {
        u64::from(self.bit())
    }

    #[inline(always)]
    fn refinement(&mut self, mut todo: u64, _near: u64, _later: u64) -> u64 {
        let mut ones = 0;
        while todo != 0 {
            ones |= u64::from(self.bit()) << todo.trailing_zeros();
            todo &= todo - 1;
        }
        ones
    }
}

/// Selective bypass codes cleanup passes with the MQ coder; a raw segment only reaches one when
/// its pass counts say so.
impl RunSymbols for Raw<'_> {
    #[inline(always)]
    fn zero_columns(&mut self, _columns: u32) -> (u32, Option<u32>) {
        if self.bit() == 0 {
            return (1, None);
        }
        let high = self.bit();
        (0, Some(high << 1 | self.bit()))
    }
}
