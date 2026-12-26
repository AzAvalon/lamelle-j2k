//! What the lanes read of each code-block, prepared in scalar code, and the state they write.
//!
//! A block is cut in stripes of four rows and, along a stripe, in units of 30 columns. A unit's
//! state is one `u32` a row and quantity, its columns in bits 1 to 30; bits 0 and 31 hold the
//! neighbour columns while the unit is decoded.

use alloc::vec::Vec;
use core::arch::x86_64::*;
use core::mem::size_of;

/// Columns of a unit.
pub(super) const UNIT: usize = 30;
/// The bits of a unit's columns.
pub(super) const COLUMNS: u32 = 0x7FFF_FFFE;

/// The sub-band orientation, as far as the zero-coding contexts go.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Band {
    LowLow,
    HighLow,
    HighHigh,
}

/// A code-block of one codeword segment, plain code-block style.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) bitplanes: u8,
    pub(super) passes: u8,
    pub(super) band: Band,
    /// Register values after INITDEC.
    pub(super) c: u32,
    pub(super) ct: u32,
    /// The first token after INITDEC.
    pub(super) token: u32,
    /// Coefficients of the block in [`Batch::output`].
    pub(super) output: usize,
    /// The lanes finished it.
    pub(super) decoded: bool,
}

/// A token is one BYTEIN: what it adds to C when no read-ahead bit is left (bits 8 up), the
/// bits it brings (bits 0 to 3) and whether the next token follows (bit 4).
const fn token(value: i32, bits: u32) -> u32 {
    (value << 8).cast_unsigned() | 16 | bits
}

/// A marker: eight bits that add nothing, again and again.
const MARKER: u32 = 8;

/// The code-blocks to decode together.
#[derive(Default)]
pub(crate) struct Batch {
    pub(super) blocks: Vec<Block>,
    pub(super) tokens: Vec<u32>,
    /// Sign in bit 31, magnitude below.
    pub(crate) output: Vec<u32>,
}

impl Batch {
    pub(crate) fn clear(&mut self) {
        self.blocks.clear();
        self.tokens.clear();
        self.output.clear();
    }

    /// Adds a block of at most 31 bit-planes, `passes` at most `3 * bitplanes - 2`.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "`fits` refuses a batch of more tokens before anything reads the index"
    )]
    pub(crate) fn push(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        bitplanes: u8,
        passes: u8,
        band: Band,
    ) {
        assert!((1..=31).contains(&bitplanes));
        assert!((1..=3 * bitplanes - 2).contains(&passes));
        assert!(width >= 1 && height >= 1);
        let first = self.tokens.len();
        let byte = |at: usize| data.get(at).copied().unwrap_or(0xFF);
        let mut at = 0;
        loop {
            if byte(at) == 0xFF {
                let next = byte(at + 1);
                if next > 0x8F {
                    self.tokens.push(MARKER);
                    break;
                }
                self.tokens.push(token(2 * (0x7F - i32::from(next)), 7));
            } else {
                // past the data: 0xFF, which adds nothing
                self.tokens.push(token(i32::from(byte(at + 1) ^ 0xFF), 8));
            }
            at += 1;
        }
        // INITDEC: C, one BYTEIN, then seven shifts.
        let init = self.tokens[first];
        let c = (u32::from(byte(0) ^ 0xFF) << 16).wrapping_add(init & !0xFF) << 7;
        let ct = (init & 15) - 7;
        let output = self.output.len();
        self.output.resize(output + (width * height) as usize, 0);
        self.blocks.push(Block {
            width,
            height,
            bitplanes,
            passes,
            band,
            c,
            ct,
            token: first as u32 + ((init >> 4) & 1),
            output,
            decoded: false,
        });
    }

    /// Room for `blocks` blocks of `bytes` bytes and `samples` samples in all; false when the
    /// lanes cannot index the tokens or the allocator has no room.
    pub(crate) fn reserve(&mut self, blocks: usize, bytes: usize, samples: usize) -> bool {
        self.clear();
        let tokens = Self::tokens(blocks, bytes);
        Self::fits(tokens)
            && self.blocks.try_reserve_exact(blocks).is_ok()
            && self.tokens.try_reserve_exact(tokens).is_ok()
            && self.output.try_reserve_exact(samples).is_ok()
    }

    /// The most tokens `blocks` blocks of `bytes` bytes make: one a byte, and two after each
    /// block's end.
    const fn tokens(blocks: usize, bytes: usize) -> usize {
        bytes + 2 * blocks
    }

    /// Whether the lanes can index `tokens` tokens: a gather takes its indices as `i32`.
    pub(super) const fn fits(tokens: usize) -> bool {
        tokens <= i32::MAX as usize
    }

    /// Bytes that [`Self::reserve`] asks for.
    pub(crate) fn reserved_bytes(blocks: usize, bytes: usize, samples: usize) -> usize {
        blocks * size_of::<Block>() + 4 * (Self::tokens(blocks, bytes) + samples)
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<Block>()
            + 4 * (self.tokens.capacity() + self.output.capacity())
    }

    /// The state a lane needs for a `width` x `height` block: its units and magnitude words.
    pub(crate) fn lane_state(width: u32, height: u32, bitplanes: u8) -> (usize, usize) {
        let across = (width as usize).div_ceil(UNIT);
        let stripes = (height as usize).div_ceil(4);
        (
            (across + 2) * (stripes + 2),
            across * stripes * usize::from(bitplanes),
        )
    }

    /// The coefficients of a block, if the lanes finished it.
    pub(crate) fn coefficients(&self, block: usize) -> Option<&[u32]> {
        let block = &self.blocks[block];
        let len = (block.width * block.height) as usize;
        block.decoded.then(|| &self.output[block.output..][..len])
    }
}

/// The state of a unit between passes.
#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
pub(super) struct Unit {
    pub(super) sig: [u32; 4],
    pub(super) sgn: [u32; 4],
    /// Coded in this bit-plane's significance propagation pass.
    pub(super) pi: [u32; 4],
    /// Refined once.
    pub(super) mu: [u32; 4],
}

/// The state of the block in one lane.
#[derive(Default)]
pub(super) struct Work {
    pub(super) block: usize,
    /// `stripes + 2` rows of `units + 2`, the outer ones empty.
    pub(super) units: Vec<Unit>,
    /// The magnitude bits, `bitplanes` of them for each of the units inside.
    pub(super) planes: Vec<[u32; 4]>,
    pub(super) across: usize,
    pub(super) stripes: usize,
    pub(super) stripe: usize,
    pub(super) unit: usize,
    pub(super) pass: u8,
    /// The registers hold the unit.
    pub(super) loaded: bool,
    /// The step at which the lane took the block.
    pub(super) since: u64,
}

impl Work {
    pub(super) fn start(&mut self, index: usize, block: &Block) {
        self.block = index;
        self.across = (block.width as usize).div_ceil(UNIT);
        self.stripes = (block.height as usize).div_ceil(4);
        self.units.clear();
        self.units
            .resize((self.across + 2) * (self.stripes + 2), Unit::default());
        self.planes.clear();
        self.planes.resize(
            self.across * self.stripes * usize::from(block.bitplanes),
            [0; 4],
        );
        self.stripe = 0;
        self.unit = 0;
        self.pass = 0;
        self.loaded = false;
    }

    /// Writes the block's coefficients.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) fn finish(&self, block: &Block, output: &mut [u32]) {
        let width = block.width as usize;
        let output = &mut output[block.output..][..width * block.height as usize];
        let planes = usize::from(block.bitplanes);
        let zero = _mm512_setzero_si512();
        for stripe in 0..self.stripes {
            for u in 0..self.across {
                let inner = stripe * self.across + u;
                let bits = &self.planes[inner * planes..][..planes];
                let unit = &self.units[(stripe + 1) * (self.across + 2) + u + 1];
                let count = (width - UNIT * u).min(UNIT);
                for row in 0..(block.height as usize - 4 * stripe).min(4) {
                    let (mut low, mut high) = (zero, zero);
                    for (plane, mask) in bits.iter().enumerate() {
                        let value = _mm512_set1_epi32(1 << plane);
                        let mask = mask[row] >> 1;
                        low = _mm512_mask_or_epi32(low, mask as u16, low, value);
                        high = _mm512_mask_or_epi32(high, (mask >> 16) as u16, high, value);
                    }
                    let sign = unit.sgn[row] >> 1;
                    let value = _mm512_set1_epi32(i32::MIN);
                    low = _mm512_mask_or_epi32(low, sign as u16, low, value);
                    high = _mm512_mask_or_epi32(high, (sign >> 16) as u16, high, value);
                    let at = (4 * stripe + row) * width + UNIT * u;
                    let out = &mut output[at..at + count];
                    let first = count.min(16);
                    let keep = u64::from((1u32 << count) - 1);
                    // SAFETY: the mask keeps the first `count` words, which `out` holds.
                    unsafe {
                        _mm512_mask_storeu_epi32(out.as_mut_ptr().cast(), keep as u16, low);
                    }
                    if count > first {
                        let rest = &mut out[16..];
                        // SAFETY: the mask keeps the words from 16 to `count`, which `rest` holds.
                        unsafe {
                            _mm512_mask_storeu_epi32(
                                rest.as_mut_ptr().cast(),
                                (keep >> 16) as u16,
                                high,
                            );
                        }
                    }
                }
            }
        }
    }
}
