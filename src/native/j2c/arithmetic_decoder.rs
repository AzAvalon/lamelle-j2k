//! The arithmetic decoder, described in Annex C.
//!
//! The arithmetic decoder keeps track of some state and continuously receives
//! context labels as input, each time yielding a new bit from the original data
//! as output.

use super::mq::{NEXT_CONTEXT_WORDS, context_word};

/// Tier-1 passes copy the decoder into a local, decode, and write it back so
/// the MQ registers stay in machine registers; `Clone` (not `Copy`) keeps
/// those copies explicit.
#[derive(Clone)]
pub(crate) struct ArithmeticDecoder<'a> {
    /// The underlying encoded data.
    data: &'a [u8],
    /// The C-register (see Table C.1) in bits 32-63: its upper half, which
    /// DECODE compares with A, in bits 48-63, followed by `shift_count` bits
    /// of code bytes read ahead.
    c: u64,
    /// The A-register (see Table C.1).
    a: u32,
    /// The pointer to the current byte.
    base_pointer: u32,
    /// The number of read-ahead bits below the upper half of C.
    shift_count: u32,
}

impl<'a> ArithmeticDecoder<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut decoder = ArithmeticDecoder {
            data,
            c: 0,
            a: 0,
            base_pointer: 0,
            shift_count: 0,
        };

        decoder.initialize();

        decoder
    }

    /// Read the next bit using the given context label.
    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    pub(crate) fn read_bit(&mut self, context: &mut ArithmeticDecoderContext) -> u32 {
        self.decode(context)
    }

    /// The INITDEC procedure from C.3.5.
    ///
    /// We use the version from Annex G in <https://www.itu.int/rec/T-REC-T.88-201808-I>.
    pub(crate) fn initialize(&mut self) {
        self.c = u64::from(self.current_byte() ^ 0xff) << 48;
        self.read_bytes();

        self.c <<= 7;
        self.shift_count -= 7;
        self.a = 0x8000;
    }

    /// The BYTEIN procedure from C.3.4, repeated while another byte fits
    /// below the upper half of C.
    ///
    /// We use the version from Annex G from <https://www.itu.int/rec/T-REC-T.88-201808-I>.
    /// A byte after 0xFF may carry into the bits above it, so it is only read
    /// once no read-ahead bits remain, as in the procedure; any other byte
    /// lands on zero bits, so reading it early changes nothing DECODE sees.
    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    fn read_bytes(&mut self) {
        while self.shift_count <= 40 {
            if self.current_byte() == 0xff {
                let b1 = self.next_byte();

                if b1 > 0x8f {
                    self.shift_count += 8;
                } else if self.shift_count == 0 {
                    self.base_pointer += 1;
                    self.c = self
                        .c
                        .wrapping_add(0x7f << 41)
                        .wrapping_sub(u64::from(b1) << 41);
                    self.shift_count = 7;
                } else {
                    break;
                }
            } else {
                self.base_pointer += 1;
                self.c += u64::from(self.current_byte() ^ 0xff) << (40 - self.shift_count);
                self.shift_count += 8;
            }
        }
    }

    /// The RENORMD procedure from C.3.3.
    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    fn renormalize(&mut self) {
        // Original code:
        // loop {
        //     if self.shift_count == 0 {
        //         BYTEIN
        //     }
        //
        //     self.a <<= 1;
        //     self.c <<= 1;
        //     self.shift_count -= 1;
        //
        //     if self.a & 0x8000 != 0 {
        //         break;
        //     }
        // }

        // Optimization: Batch shifts over several bytes read ahead.
        while self.a & 0x8000 == 0 {
            self.read_bytes();

            let shifts_needed = self.a.leading_zeros() - 16;
            let batch = shifts_needed.min(self.shift_count);
            self.a <<= batch;
            self.c <<= batch;
            self.shift_count -= batch;
        }
    }

    /// The DECODE procedure from C.3.2.
    ///
    /// We use the version from Annex G from <https://www.itu.int/rec/T-REC-T.88-201808-I>.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "packed MQ fields are explicitly bounded on a measured per-symbol hot path"
    )]
    #[inline(always)]
    pub(crate) fn decode(&mut self, context: &mut ArithmeticDecoderContext) -> u32 {
        let word = context.0;
        let qe = word & 0xffff;
        let mps = (word >> 16) & 1;

        let a = self.a - qe;

        // Branchless: whether the symbol is the MPS and whether A needs
        // renormalizing are data-dependent and poorly predicted, and the
        // caller already branches on the decoded bit. The formulas below
        // reduce to "return the MPS, change nothing" in the fast case.
        //
        // In the Annex C.3.2 procedures, the only difference between
        // MPS_EXCHANGE and LPS_EXCHANGE is that LPS flips the role of cond:
        //   exchange_mps: d = mps ^ cond,       flip when cond,      index = cond*nlps + inv*nmps
        //   exchange_lps: d = mps ^ inv_cond,   flip when inv_cond,  index = cond*nmps + inv*nlps
        // so both are handled by XOR-ing cond with is_lps.
        // C_high >= A is C >= A << 48, whose subtraction gives both the test and the new C.
        let (reduced, mps_side) = self.c.overflowing_sub(u64::from(a) << 48);
        let is_lps = u32::from(!mps_side);
        // A probability-state transition happens exactly when A renormalizes:
        // on every LPS, and on an MPS that leaves A below 0x8000.
        let transition = is_lps | u32::from(a < 0x8000);

        // LPS: C -= A << 16 and A = Qe; MPS: A stays A - Qe.
        let lps_mask = is_lps.wrapping_neg();
        self.c = if mps_side { self.c } else { reduced };
        self.a = (a & !lps_mask) | (qe & lps_mask);

        // Same condition as in exchange_mps / exchange_lps. Without a
        // transition, A >= 0x8000 > Qe, so this is zero and d is the MPS.
        let cond = u32::from(a < qe);
        let pick_nlps = cond ^ is_lps;
        let d = mps ^ pick_nlps;

        // The next context word after an MPS is the low half of the row's
        // entry, after an LPS the high half; only the context update waits
        // for this load, not the next decision's A and C.
        let next = (NEXT_CONTEXT_WORDS[((word >> 16) & 127) as usize] >> (32 * pick_nlps)) as u32;
        // A mask, not a select: LLVM turns the select into a branch on
        // `transition`, which the predictor misses on mixed data.
        context.0 = word ^ ((word ^ next) & transition.wrapping_neg());

        // Shift A back to at least 0x8000 in one step when the buffered bits
        // suffice (zero shift in the fast case); otherwise take the byte-in
        // loop.
        let shifts_needed = self.a.leading_zeros() - 16;
        if shifts_needed <= self.shift_count {
            self.a <<= shifts_needed;
            self.c <<= shifts_needed;
            self.shift_count -= shifts_needed;
        } else {
            self.renormalize();
        }

        d
    }

    /// How many decisions in `context`, from the current registers, take the
    /// MPS path of C.3.2 without renormalizing: each leaves C and the
    /// context's state as they are and lowers A by Qe, which holds while
    /// A - k * Qe stays at least 0x8000 and above the upper half of C.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "the upper half of C is 16 bits; checked on a measured per-column hot path"
    )]
    #[inline(always)]
    pub(crate) fn mps_run(&self, context: ArithmeticDecoderContext) -> u32 {
        let qe = context.0 & 0xffff;
        let floor = ((self.c >> 48) as u32 + 1).max(0x8000);
        self.a.saturating_sub(floor) / qe
    }

    /// Decode `count` decisions in `context` that [`Self::mps_run`] covers:
    /// all of them yield the MPS and only A changes.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Qe is the low 16 bits of the packed state; per-column hot path"
    )]
    #[inline(always)]
    pub(crate) fn skip_mps_run(&mut self, context: ArithmeticDecoderContext, count: u32) {
        debug_assert!(count <= self.mps_run(context));
        let qe = context.0 & 0xffff;
        self.a -= count * qe;
    }

    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    fn current_byte(&self) -> u8 {
        self.data
            .get(self.base_pointer as usize)
            .copied()
            // "The number of bytes corresponding to the coding passes is
            // specified in the packet header. Often at that point there are
            // more symbols to be decoded. Therefore, the decoder shall extend
            // the input bit stream to the arithmetic coder with 0xFF bytes,
            // as necessary, until all symbols have been decoded."
            .unwrap_or(0xFF)
    }

    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    fn next_byte(&self) -> u8 {
        self.data
            .get((self.base_pointer + 1) as usize)
            .copied()
            .unwrap_or(0xFF)
    }
}

/// A context's state as a word: Qe in bits 0-15 and the table row
/// `index << 1 | mps` in bits 16-23 (see [`context_word`]).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ArithmeticDecoderContext(u32);

impl Default for ArithmeticDecoderContext {
    fn default() -> Self {
        Self::empty()
    }
}

impl ArithmeticDecoderContext {
    pub(crate) const fn empty() -> Self {
        Self(context_word(0, 0))
    }

    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    pub(crate) fn mps(self) -> u32 {
        (self.0 >> 16) & 1
    }

    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        *self = Self::empty();
    }

    #[allow(
        clippy::inline_always,
        reason = "MQ state transitions are measured per-symbol hot paths"
    )]
    #[inline(always)]
    pub(crate) fn reset_with_index(&mut self, index: u8) {
        self.0 = context_word(usize::from(index), 0);
    }
}
