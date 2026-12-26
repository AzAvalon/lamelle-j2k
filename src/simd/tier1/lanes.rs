//! The lanes. Every lane is a state machine over the passes, stripes and columns of its own
//! block; one step decodes one decision in every lane. Its state for the current unit of 30
//! columns is one bit a column in a `u32` a row, so a step loads no flags and stores no
//! magnitudes: it only reads and writes the lane's context. Changing unit, pass or block is
//! scalar code.
//!
//! A step costs the same however few lanes still have a block, so a batch whose last blocks
//! outlast the others may cost more than in scalar code. Once its steps have cost more than the
//! scalar code would have, with those last blocks started over, the lanes leave them: the batch
//! then costs about three times the scalar code at most, plus one unit, by this estimate
//! (`STEP_COST`), and a batch that keeps the lanes busy never gets there.

use alloc::boxed::Box;
use core::arch::x86_64::*;
use core::mem::size_of;

use super::block::{Band, Batch, Block, COLUMNS, UNIT, Unit, Work};
use crate::math::classic::{
    MQ_STATES, SIGN_CONTEXT_LOOKUP, ZERO_CTX_HH_LOOKUP, ZERO_CTX_LL_LH_LOOKUP,
};

/// What a step costs, in decisions of the scalar code: 5.0 to 5.8 for blocks of 64x64 on a
/// Xeon 6975P-C.
const STEP_COST: u64 = 6;

pub(crate) fn available() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512cd")
        && std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512vbmi2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
        && std::is_x86_feature_detected!("popcnt")
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct V([u32; 16]);

#[repr(C, align(64))]
struct Bytes([u8; 128]);

/// The tables, in the layout the permutes read.
struct Tables {
    /// Qe by state index.
    qe: [u16; 64],
    /// `2^16 / qe`, rounded down.
    reciprocal: [u16; 64],
    /// The context row after an MPS and after an LPS, by row (`index << 1 | mps`).
    after_mps: Bytes,
    after_lps: Bytes,
    /// `h + 3 v + 9 d` of window bits 0 to 3 (16 more for HL, `h` and `v` swapped) and of bits
    /// 4 to 8 (32 more for HL).
    above: [u16; 32],
    below: [u16; 64],
    /// Zero-coding label by `h + 3 v + 9 d`, 64 more for HH.
    zero: Bytes,
    /// Sign label (bits 0 to 6) and XOR bit (bit 7) by the neighbours' significance (bits 1,
    /// 3, 5, 7: north, west, east, south) and signs (the bit below each).
    sign: [u8; 256],
}

impl Tables {
    fn new() -> Self {
        let mut tables = Tables {
            qe: [0; 64],
            reciprocal: [0; 64],
            after_mps: Bytes([0; 128]),
            after_lps: Bytes([0; 128]),
            above: [0; 32],
            below: [0; 64],
            zero: Bytes([0; 128]),
            sign: [0; 256],
        };
        for (index, state) in MQ_STATES.iter().enumerate() {
            tables.qe[index] = state.qe as u16;
            tables.reciprocal[index] = (0x1_0000 / state.qe).min(0xFFFF) as u16;
            for mps in 0..2 {
                let row = index << 1 | mps;
                tables.after_mps.0[row] = state.nmps << 1 | mps as u8;
                tables.after_lps.0[row] = state.nlps << 1 | (mps as u8 ^ u8::from(state.switch));
            }
        }
        // window bits: TL, T, TR, L, centre, R, BL, B, BR
        const WEIGHTS: [[u16; 9]; 2] = [[9, 3, 9, 1, 0, 1, 9, 3, 9], [9, 1, 9, 3, 0, 3, 9, 1, 9]];
        for (hl, weights) in WEIGHTS.iter().enumerate() {
            let sum = |bits: usize, from: usize| -> u16 {
                (0..5)
                    .filter(|i| bits >> i & 1 != 0)
                    .map(|i| weights[from + i])
                    .sum()
            };
            for bits in 0..16 {
                tables.above[16 * hl + bits] = sum(bits, 0);
            }
            for bits in 0..32 {
                tables.below[32 * hl + bits] = sum(bits, 4);
            }
        }
        for h in 0..3usize {
            for v in 0..3usize {
                for d in 0..5usize {
                    // Neighbour byte, MSB to LSB: TL, T, TR, L, BL, R, BR, B.
                    let horizontal = [0, 0x10, 0x14][h];
                    let vertical = [0, 0x40, 0x41][v];
                    let diagonal = [0, 0x80, 0xA0, 0xA8, 0xAA][d];
                    let byte = horizontal | vertical | diagonal;
                    let at = h + 3 * v + 9 * d;
                    tables.zero.0[at] = ZERO_CTX_LL_LH_LOOKUP[byte];
                    tables.zero.0[at + 64] = ZERO_CTX_HH_LOOKUP[byte];
                }
            }
        }
        for (index, entry) in tables.sign.iter_mut().enumerate() {
            let mut merged = 0usize;
            // (bit of the significance here, bit in the lookup's index)
            for (from, to) in [(1, 6), (3, 4), (5, 2), (7, 0)] {
                if index >> from & 1 != 0 {
                    let negative = index >> (from - 1) & 1;
                    merged |= 1 << (to + negative);
                }
            }
            let (label, xor) = SIGN_CONTEXT_LOOKUP[merged];
            *entry = label | xor << 7;
        }
        tables
    }
}

/// The vector state of the lanes.
#[derive(Default)]
#[repr(C, align(64))]
struct Registers {
    /// Rows -1 to 4 of the unit.
    sig: [V; 6],
    sgn: [V; 6],
    /// Positions of the pass still to decode, rows 0 to 3.
    cand: [V; 4],
    /// Positions that have been candidates.
    seen: [V; 4],
    /// Magnitude bits of the current plane.
    ones: [V; 4],
    /// Refined before this pass.
    mu: [V; 4],
    a: V,
    c: V,
    ct: V,
    at: V,
    /// The columns of the unit, at bits 1 up.
    columns: V,
    /// Contexts by label and lane, as rows.
    contexts: [V; 19],
}

/// The scalar state: one bit a lane.
#[derive(Default, Clone, Copy)]
struct Masks {
    alive: u16,
    cleanup: u16,
    propagation: u16,
    refinement: u16,
    /// The position's sign is next.
    sign: u16,
    /// The first, then the second uniform decision of a run is next.
    uniform1: u16,
    uniform2: u16,
    uniform_high: u16,
    hl: u16,
    hh: u16,
    /// Stripes of four rows.
    four: u16,
    /// Lanes with row `q`.
    rows: [u16; 4],
}

struct Group {
    registers: Registers,
    masks: Masks,
    work: [Work; 16],
    /// Steps of this batch.
    steps: u64,
}

impl Default for Group {
    fn default() -> Self {
        Self {
            registers: Registers::default(),
            masks: Masks::default(),
            work: core::array::from_fn(|_| Work::default()),
            steps: 0,
        }
    }
}

pub(crate) struct Engine {
    tables: Box<Tables>,
    group: Box<Group>,
}

impl Engine {
    pub(crate) fn new() -> Self {
        Self {
            tables: Box::new(Tables::new()),
            group: Box::default(),
        }
    }

    /// Room in each lane for the state of `batch`'s largest blocks, so that `decode` allocates
    /// nothing; false when the allocator has none.
    pub(crate) fn reserve(&mut self, units: usize, planes: usize) -> bool {
        self.group.work.iter_mut().all(|work| {
            work.units.clear();
            work.planes.clear();
            work.units.try_reserve_exact(units).is_ok()
                && work.planes.try_reserve_exact(planes).is_ok()
        })
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        let lanes: usize = self
            .group
            .work
            .iter()
            .map(|work| {
                work.units.capacity() * size_of::<Unit>()
                    + work.planes.capacity() * size_of::<[u32; 4]>()
            })
            .sum();
        lanes + size_of::<Tables>() + size_of::<Group>()
    }

    /// Decodes the blocks of `batch` into its output, but for the last ones when they would keep
    /// too few lanes busy: see [`Batch::coefficients`]. Returns false without touching it on a
    /// processor without the instructions, or when the batch has more tokens than they index.
    pub(crate) fn decode(&mut self, batch: &mut Batch) -> bool {
        if !available() || !Batch::fits(batch.tokens.len()) {
            return false;
        }
        // SAFETY: the processor has the features of `run`.
        unsafe { run(self, batch) };
        true
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load(v: &V) -> __m512i {
    // SAFETY: `V` is 64 bytes, aligned to 64.
    unsafe { _mm512_load_si512(v.0.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn store(v: &mut V, value: __m512i) {
    // SAFETY: `V` is 64 bytes, aligned to 64.
    unsafe { _mm512_store_si512(v.0.as_mut_ptr().cast(), value) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load_bytes<const N: usize>(bytes: &[u8; N], at: usize) -> __m512i {
    let part: &[u8; 64] = bytes[at..].first_chunk().expect("a table of whole vectors");
    // SAFETY: 64 bytes are read from a 64-byte array.
    unsafe { _mm512_loadu_si512(part.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load_words(words: &[u16; 64], at: usize) -> __m512i {
    let part: &[u16; 32] = words[at..].first_chunk().expect("a table of whole vectors");
    // SAFETY: 64 bytes are read from 32 words.
    unsafe { _mm512_loadu_si512(part.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load_words32(words: &[u16; 32]) -> __m512i {
    // SAFETY: 64 bytes are read from 32 words.
    unsafe { _mm512_loadu_si512(words.as_ptr().cast()) }
}

#[target_feature(
    enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt"
)]
fn run(engine: &mut Engine, batch: &mut Batch) {
    let Engine { tables, group } = engine;
    let Batch {
        blocks,
        tokens,
        output,
    } = batch;
    let group: &mut Group = group;
    let mut next = 0;
    group.masks = Masks::default();
    group.steps = 0;
    // the decisions of all the lanes, and up to which step
    let (mut decisions, mut counted) = (0, 0);
    for lane in 0..16 {
        group.park(lane);
    }
    for lane in 0..16 {
        if next < blocks.len() {
            group.start(lane, next, &blocks[next]);
            next += 1;
        }
    }
    let t = Constants {
        qe: [load_words(&tables.qe, 0), load_words(&tables.qe, 32)],
        reciprocal: [
            load_words(&tables.reciprocal, 0),
            load_words(&tables.reciprocal, 32),
        ],
        after_mps: [
            load_bytes(&tables.after_mps.0, 0),
            load_bytes(&tables.after_mps.0, 64),
        ],
        after_lps: [
            load_bytes(&tables.after_lps.0, 0),
            load_bytes(&tables.after_lps.0, 64),
        ],
        above: load_words32(&tables.above),
        below: [load_words(&tables.below, 0), load_words(&tables.below, 32)],
        zero: [
            load_bytes(&tables.zero.0, 0),
            load_bytes(&tables.zero.0, 64),
        ],
        sign: [
            load_bytes(&tables.sign, 0),
            load_bytes(&tables.sign, 64),
            load_bytes(&tables.sign, 128),
            load_bytes(&tables.sign, 192),
        ],
    };
    while group.masks.alive != 0 {
        let cand = &group.registers.cand;
        let any = _mm512_or_si512(
            _mm512_ternarylogic_epi32::<0xFE>(load(&cand[0]), load(&cand[1]), load(&cand[2])),
            load(&cand[3]),
        );
        let mut need = group.masks.alive & _mm512_testn_epi32_mask(any, any);
        if need != 0 {
            let lanes = u64::from(group.masks.alive.count_ones());
            decisions += lanes * (group.steps - counted);
            counted = group.steps;
            // with more lanes, going on costs twice the scalar code at most
            if next == blocks.len()
                && 2 * lanes < STEP_COST
                && STEP_COST * group.steps > decisions + group.unfinished()
            {
                break;
            }
            while need != 0 {
                let lane = need.trailing_zeros() as usize;
                need &= need - 1;
                group.advance(lane, blocks, output, &mut next);
            }
            if group.masks.alive == 0 {
                break;
            }
        }
        step(group, &t, tokens);
        group.steps += 1;
    }
}

struct Constants {
    qe: [__m512i; 2],
    reciprocal: [__m512i; 2],
    after_mps: [__m512i; 2],
    after_lps: [__m512i; 2],
    above: __m512i,
    below: [__m512i; 2],
    zero: [__m512i; 2],
    sign: [__m512i; 4],
}

impl Group {
    /// The decisions of the blocks that the lanes hold, so far.
    fn unfinished(&self) -> u64 {
        (0..16)
            .filter(|lane| self.masks.alive >> lane & 1 != 0)
            .map(|lane| self.steps - self.work[lane].since)
            .sum()
    }

    /// A lane with no block: it steps along, changing nothing that is read.
    fn park(&mut self, lane: usize) {
        let r = &mut self.registers;
        r.a.0[lane] = 0x8000;
        r.c.0[lane] = 0;
        r.ct.0[lane] = 16;
        r.at.0[lane] = 0;
        r.columns.0[lane] = 0;
        for q in 0..4 {
            r.cand[q].0[lane] = 0;
            r.ones[q].0[lane] = 0;
        }
        let bit = !(1u16 << lane);
        let m = &mut self.masks;
        m.alive &= bit;
        m.cleanup &= bit;
        m.propagation &= bit;
        m.refinement &= bit;
        m.sign &= bit;
        m.uniform1 &= bit;
        m.uniform2 &= bit;
    }

    #[target_feature(
        enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt"
    )]
    fn start(&mut self, lane: usize, index: usize, block: &Block) {
        let r = &mut self.registers;
        r.a.0[lane] = 0x8000;
        r.c.0[lane] = block.c;
        r.ct.0[lane] = block.ct;
        r.at.0[lane] = block.token;
        for (label, contexts) in r.contexts.iter_mut().enumerate() {
            let index: u32 = match label {
                0 => 4,
                17 => 3,
                18 => 46,
                _ => 0,
            };
            contexts.0[lane] = index << 1;
        }
        for q in 0..4 {
            r.cand[q].0[lane] = 0;
            r.ones[q].0[lane] = 0;
        }
        self.work[lane].start(index, block);
        self.work[lane].since = self.steps;
        let bit = 1u16 << lane;
        let m = &mut self.masks;
        m.alive |= bit;
        m.hl &= !bit;
        m.hh &= !bit;
        match block.band {
            Band::HighLow => m.hl |= bit,
            Band::HighHigh => m.hh |= bit,
            Band::LowLow => {}
        }
        m.cleanup |= bit;
        m.propagation &= !bit;
        m.refinement &= !bit;
        // `advance` takes the first unit: none is loaded yet.
        self.work[lane].unit = usize::MAX;
    }

    /// Puts the unit of `lane` away and loads the next one with something to decode.
    #[inline(never)]
    #[target_feature(
        enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt"
    )]
    fn advance(&mut self, lane: usize, blocks: &mut [Block], output: &mut [u32], next: &mut usize) {
        loop {
            let block = &blocks[self.work[lane].block];
            let work = &mut self.work[lane];
            if work.unit == usize::MAX {
                work.unit = 0;
            } else {
                if core::mem::take(&mut work.loaded) {
                    self.put(lane, block.bitplanes);
                }
                let work = &mut self.work[lane];
                work.unit += 1;
                if work.unit == work.across {
                    work.unit = 0;
                    work.stripe += 1;
                    if work.stripe == work.stripes {
                        work.stripe = 0;
                        work.pass += 1;
                        if work.pass == block.passes {
                            work.finish(block, output);
                            blocks[work.block].decoded = true;
                            if *next < blocks.len() {
                                self.start(lane, *next, &blocks[*next]);
                                *next += 1;
                                continue;
                            }
                            self.park(lane);
                            return;
                        }
                        let bit = 1u16 << lane;
                        let m = &mut self.masks;
                        m.cleanup &= !bit;
                        m.propagation &= !bit;
                        m.refinement &= !bit;
                        match work.pass % 3 {
                            0 => m.cleanup |= bit,
                            1 => m.propagation |= bit,
                            _ => m.refinement |= bit,
                        }
                    }
                }
            }
            if self.take(lane, &blocks[self.work[lane].block]) {
                self.work[lane].loaded = true;
                return;
            }
        }
    }

    /// Stores the state of the lane's unit.
    #[inline]
    #[target_feature(
        enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt"
    )]
    fn put(&mut self, lane: usize, bitplanes: u8) {
        let r = &mut self.registers;
        let work = &mut self.work[lane];
        let at = (work.stripe + 1) * (work.across + 2) + work.unit + 1;
        let unit = &mut work.units[at];
        for q in 0..4 {
            unit.sig[q] = r.sig[q + 1].0[lane] & COLUMNS;
            unit.sgn[q] = r.sgn[q + 1].0[lane] & COLUMNS;
        }
        if self.masks.propagation >> lane & 1 != 0 {
            for q in 0..4 {
                unit.pi[q] = r.seen[q].0[lane];
            }
        }
        let plane = usize::from(bitplanes - 1 - work.pass.div_ceil(3));
        let inner = work.stripe * work.across + work.unit;
        let planes = &mut work.planes[inner * usize::from(bitplanes) + plane];
        for (bits, ones) in planes.iter_mut().zip(&mut r.ones) {
            *bits |= core::mem::take(&mut ones.0[lane]);
        }
    }

    /// Loads the lane's unit and the candidates of its pass; false, loading nothing but the
    /// refinement marks, when there is none.
    #[inline]
    #[target_feature(
        enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt"
    )]
    fn take(&mut self, lane: usize, block: &Block) -> bool {
        let m = self.masks;
        let work = &mut self.work[lane];
        let (across, stripe, u) = (work.across + 2, work.stripe, work.unit);
        let at = (stripe + 1) * across + u + 1;
        let rows = (block.height as usize - 4 * stripe).min(4);
        let width = (block.width as usize - UNIT * u).min(UNIT);
        let columns = ((1u32 << width) - 1) << 1;
        let units = &mut work.units[..];
        let sig = surround(units, at, across, |unit| &unit.sig);
        let mut cand = [0u32; 4];
        let bit = 1u16 << lane;
        let unit = &mut units[at];
        if m.cleanup & bit != 0 {
            for (q, cand) in cand.iter_mut().enumerate().take(rows) {
                *cand = !sig[q + 1] & !unit.pi[q] & columns;
            }
            unit.pi = [0; 4];
        } else if m.propagation & bit != 0 {
            for (q, cand) in cand.iter_mut().enumerate().take(rows) {
                let n = sig[q] | sig[q + 1] | sig[q + 2];
                *cand = (n | n << 1 | n >> 1) & !sig[q + 1] & columns;
            }
        } else {
            for (q, cand) in cand.iter_mut().enumerate().take(rows) {
                *cand = sig[q + 1] & !unit.pi[q] & columns;
            }
        }
        if cand == [0; 4] {
            return false;
        }
        let r = &mut self.registers;
        if m.refinement & bit != 0 {
            for ((mu, seen), cand) in r.mu.iter_mut().zip(&mut unit.mu).zip(cand) {
                mu.0[lane] = *seen;
                *seen |= cand;
            }
        }
        let sgn = surround(&work.units, at, across, |unit| &unit.sgn);
        for q in 0..6 {
            r.sig[q].0[lane] = sig[q];
            r.sgn[q].0[lane] = sgn[q];
        }
        for ((now, seen), cand) in r.cand.iter_mut().zip(&mut r.seen).zip(cand) {
            now.0[lane] = cand;
            seen.0[lane] = cand;
        }
        r.columns.0[lane] = columns;
        let set = |mask: &mut u16, on: bool| {
            *mask = if on { *mask | bit } else { *mask & !bit };
        };
        set(&mut self.masks.four, rows == 4);
        for q in 0..4 {
            set(&mut self.masks.rows[q], q < rows);
        }
        true
    }
}

/// Rows -1 to 4 of the unit at `at` and, in bits 0 and 31, of the columns beside it.
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
fn surround(
    units: &[Unit],
    at: usize,
    across: usize,
    pick: impl Fn(&Unit) -> &[u32; 4],
) -> [u32; 6] {
    let load = |i: usize| {
        // SAFETY: four words are read from four.
        unsafe { _mm_loadu_si128(pick(&units[i]).as_ptr().cast()) }
    };
    let left = _mm_and_si128(_mm_srli_epi32::<30>(load(at - 1)), _mm_set1_epi32(1));
    let right = _mm_and_si128(_mm_slli_epi32::<30>(load(at + 1)), _mm_set1_epi32(i32::MIN));
    let here = _mm_ternarylogic_epi32::<0xFE>(load(at), left, right);
    let mut out = [0u32; 6];
    // SAFETY: rows 1 to 4 of `out` are four words.
    unsafe { _mm_storeu_si128(out[1..5].as_mut_ptr().cast(), here) };
    let halo = |i: usize, q: usize| {
        pick(&units[i])[q]
            | (pick(&units[i - 1])[q] >> 30 & 1)
            | (pick(&units[i + 1])[q] << 30 & 0x8000_0000)
    };
    out[0] = halo(at - across, 3);
    out[5] = halo(at + across, 0);
    out
}

/// One decision in every lane.
#[inline]
#[target_feature(
    enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512cd,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt"
)]
fn step(group: &mut Group, t: &Constants, tokens: &[u32]) {
    let m = group.masks;
    let r = &mut group.registers;
    let set = |x: i32| _mm512_set1_epi32(x);
    let zero = _mm512_setzero_si512();
    let one = set(1);

    let cand: [__m512i; 4] = [
        load(&r.cand[0]),
        load(&r.cand[1]),
        load(&r.cand[2]),
        load(&r.cand[3]),
    ];
    let any = _mm512_or_si512(
        _mm512_ternarylogic_epi32::<0xFE>(cand[0], cand[1], cand[2]),
        cand[3],
    );
    // the first column with a candidate, and its first row
    let low = _mm512_and_si512(any, _mm512_sub_epi32(zero, any));
    let k0 = _mm512_test_epi32_mask(cand[0], low);
    let k1 = _mm512_test_epi32_mask(cand[1], low) & !k0;
    let k2 = _mm512_test_epi32_mask(cand[2], low) & !(k0 | k1);
    let k3 = !(k0 | k1 | k2);
    let at_row = [k0, k1, k2, k3];
    // bit index of the column, less one: its window starts there
    let shift = _mm512_sub_epi32(set(30), _mm512_lzcnt_epi32(low));

    let window = |rows: &[V; 6]| {
        let rows: [__m512i; 6] = [
            load(&rows[0]),
            load(&rows[1]),
            load(&rows[2]),
            load(&rows[3]),
            load(&rows[4]),
            load(&rows[5]),
        ];
        let pick = |base: usize| {
            let v = _mm512_mask_mov_epi32(rows[base + 3], k0, rows[base]);
            let v = _mm512_mask_mov_epi32(v, k1, rows[base + 1]);
            _mm512_mask_mov_epi32(v, k2, rows[base + 2])
        };
        let up = _mm512_srlv_epi32(pick(0), shift);
        let mid = _mm512_slli_epi32::<3>(_mm512_srlv_epi32(pick(1), shift));
        let down = _mm512_slli_epi32::<6>(_mm512_srlv_epi32(pick(2), shift));
        // mask ? b : c
        let w = _mm512_ternarylogic_epi32::<0xCA>(set(7), up, mid);
        let w = _mm512_ternarylogic_epi32::<0xCA>(set(0x3F), w, down);
        (_mm512_and_si512(w, set(0x1FF)), rows)
    };
    let (w, sig) = window(&r.sig);
    let (sw, sgn) = window(&r.sgn);

    // zero coding
    let upper = _mm512_and_si512(w, set(0xF));
    let upper = _mm512_mask_or_epi32(upper, m.hl, upper, set(16));
    let lower = _mm512_srli_epi32::<4>(w);
    let lower = _mm512_mask_or_epi32(lower, m.hl, lower, set(32));
    // entry 0 is 0, which the upper halves of the indices read
    let at = _mm512_add_epi32(
        _mm512_permutexvar_epi16(upper, t.above),
        _mm512_permutex2var_epi16(t.below[0], lower, t.below[1]),
    );
    let at = _mm512_mask_add_epi32(at, m.hh, at, set(64));
    let byte0: __mmask64 = 0x1111_1111_1111_1111;
    let zc_label = _mm512_maskz_permutex2var_epi8(byte0, t.zero[0], at, t.zero[1]);

    // sign coding
    let index = _mm512_and_si512(
        _mm512_ternarylogic_epi32::<0xCA>(set(0xAA), w, _mm512_srli_epi32::<1>(sw)),
        set(0xFF),
    );
    let lo = _mm512_maskz_permutex2var_epi8(byte0, t.sign[0], index, t.sign[1]);
    let hi = _mm512_maskz_permutex2var_epi8(byte0, t.sign[2], index, t.sign[3]);
    let entry = _mm512_mask_mov_epi32(lo, _mm512_test_epi32_mask(index, set(128)), hi);
    let sc_label = _mm512_and_si512(entry, set(0x7F));
    let xor = _mm512_test_epi32_mask(entry, set(0x80));

    // refinement
    let mu = _mm512_mask_mov_epi32(load(&r.mu[3]), k0, load(&r.mu[0]));
    let mu = _mm512_mask_mov_epi32(mu, k1, load(&r.mu[1]));
    let mu = _mm512_mask_mov_epi32(mu, k2, load(&r.mu[2]));
    let has_neighbour = _mm512_test_epi32_mask(w, set(0x1EF));
    let mr_label = _mm512_mask_add_epi32(set(14), has_neighbour, set(14), one);
    let mr_label = _mm512_mask_mov_epi32(mr_label, _mm512_test_epi32_mask(mu, low), set(16));

    // run length: a column whose whole neighbourhood is insignificant
    let columns_or = _mm512_ternarylogic_epi32::<0xFE>(
        _mm512_ternarylogic_epi32::<0xFE>(sig[0], sig[1], sig[2]),
        _mm512_ternarylogic_epi32::<0xFE>(sig[3], sig[4], sig[5]),
        zero,
    );
    let eligible = _mm512_testn_epi32_mask(_mm512_srlv_epi32(columns_or, shift), set(7));
    let normal = !(m.sign | m.uniform1 | m.uniform2);
    let rl = m.alive & m.cleanup & normal & k0 & eligible & m.four;

    let a_before = load(&r.a);
    let c = load(&r.c);
    let low16 = set(0xFFFF);
    let c_high = _mm512_srli_epi32::<16>(c);

    // a run of columns that all decode a zero run-length with no renormalization
    let mut skip = 0u16;
    let mut range = zero;
    let mut a_skipped = a_before;
    if rl != 0 {
        let run_length = load(&r.contexts[17]);
        let mps0 = _mm512_testn_epi32_mask(run_length, one);
        let state = _mm512_srli_epi32::<1>(run_length);
        let qe = _mm512_and_si512(_mm512_permutex2var_epi16(t.qe[0], state, t.qe[1]), low16);
        let reciprocal = _mm512_and_si512(
            _mm512_permutex2var_epi16(t.reciprocal[0], state, t.reciprocal[1]),
            low16,
        );
        // the columns from here on that are eligible too
        let near = _mm512_ternarylogic_epi32::<0xFE>(
            columns_or,
            _mm512_slli_epi32::<1>(columns_or),
            _mm512_srli_epi32::<1>(columns_or),
        );
        let column = _mm512_add_epi32(shift, one);
        let ahead = _mm512_srlv_epi32(_mm512_andnot_si512(near, cand[0]), column);
        let inverse = _mm512_xor_si512(ahead, set(-1));
        let lowest = _mm512_and_si512(inverse, _mm512_sub_epi32(zero, inverse));
        let run = _mm512_sub_epi32(set(31), _mm512_lzcnt_epi32(lowest));
        let floor = _mm512_max_epu32(_mm512_add_epi32(c_high, one), set(0x8000));
        let spare =
            _mm512_maskz_sub_epi32(_mm512_cmpgt_epu32_mask(a_before, floor), a_before, floor);
        let available = _mm512_srli_epi32::<16>(_mm512_mullo_epi32(spare, reciprocal));
        let n = _mm512_min_epu32(run, available);
        skip = rl & mps0 & _mm512_test_epi32_mask(n, n);
        range = _mm512_sllv_epi32(_mm512_sub_epi32(_mm512_sllv_epi32(one, n), one), column);
        a_skipped = _mm512_mask_sub_epi32(a_before, skip, a_before, _mm512_mullo_epi32(n, qe));
    }
    let act = m.alive & !skip;
    let rl = rl & !skip;

    let label = _mm512_mask_mov_epi32(zc_label, m.refinement, mr_label);
    let label = _mm512_mask_mov_epi32(label, m.sign, sc_label);
    let label = _mm512_mask_mov_epi32(label, rl, set(17));
    let label = _mm512_mask_mov_epi32(label, m.uniform1 | m.uniform2, set(18));
    let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let slot = _mm512_or_si512(_mm512_slli_epi32::<4>(label), iota);
    let contexts = r.contexts.as_mut_ptr().cast::<i32>();
    // SAFETY: labels are below 19 and lanes below 16, so every slot is in the 19 vectors.
    let row = unsafe { _mm512_i32gather_epi32::<4>(slot, contexts) };

    // the MQ decision
    let state = _mm512_srli_epi32::<1>(row);
    let qe = _mm512_and_si512(_mm512_permutex2var_epi16(t.qe[0], state, t.qe[1]), low16);
    let a = _mm512_sub_epi32(a_before, qe);
    let lps = _mm512_cmpge_epu32_mask(c_high, a);
    let small = _mm512_cmplt_epu32_mask(a, set(0x8000));
    let transition = (lps | small) & act;
    let pick = _mm512_cmplt_epu32_mask(a, qe) ^ lps;
    let decision = _mm512_test_epi32_mask(row, one) ^ pick;
    let c_next = _mm512_mask_sub_epi32(c, lps & act, c, _mm512_slli_epi32::<16>(a));
    let a = _mm512_mask_mov_epi32(a, lps, qe);
    let after_mps = _mm512_maskz_permutex2var_epi8(byte0, t.after_mps[0], row, t.after_mps[1]);
    let after_lps = _mm512_maskz_permutex2var_epi8(byte0, t.after_lps[0], row, t.after_lps[1]);
    let after = _mm512_mask_mov_epi32(after_mps, pick, after_lps);
    // SAFETY: the slots are those of the gather.
    unsafe { _mm512_mask_i32scatter_epi32::<4>(contexts, transition, slot, after) };

    // renormalize, a BYTEIN whenever the read-ahead bits run out
    let mut a = _mm512_mask_mov_epi32(a_skipped, act, a);
    let mut c = c_next;
    let mut ct = load(&r.ct);
    let mut at = load(&r.at);
    let mut need = _mm512_maskz_sub_epi32(act, _mm512_lzcnt_epi32(a), set(16));
    let s = _mm512_min_epu32(need, ct);
    a = _mm512_sllv_epi32(a, s);
    c = _mm512_sllv_epi32(c, s);
    ct = _mm512_sub_epi32(ct, s);
    need = _mm512_sub_epi32(need, s);
    loop {
        let out = _mm512_test_epi32_mask(need, need);
        if out == 0 {
            break;
        }
        // SAFETY: a lane's index starts at its block's first token and moves on only while
        // bit 4 says another follows; a block's last token, a marker, has it clear. So it is
        // below `tokens.len()`, which `Engine::decode` checked to fit the gather's `i32`.
        let token = unsafe {
            _mm512_mask_i32gather_epi32::<4>(zero, out, at, tokens.as_ptr().cast::<i32>())
        };
        c = _mm512_mask_add_epi32(c, out, c, _mm512_andnot_si512(set(0xFF), token));
        ct = _mm512_mask_and_epi32(ct, out, token, set(15));
        at = _mm512_mask_add_epi32(
            at,
            out,
            at,
            _mm512_and_si512(_mm512_srli_epi32::<4>(token), one),
        );
        let s = _mm512_maskz_min_epu32(out, need, ct);
        a = _mm512_sllv_epi32(a, s);
        c = _mm512_sllv_epi32(c, s);
        ct = _mm512_sub_epi32(ct, s);
        need = _mm512_sub_epi32(need, s);
    }
    store(&mut r.a, a);
    store(&mut r.c, c);
    store(&mut r.ct, ct);
    store(&mut r.at, at);

    // what the decision means
    let coding = normal & !m.refinement & !rl & act;
    let zc_one = coding & decision;
    let zc_zero = coding & !decision;
    let refined = m.refinement & act;
    let signed = m.sign & act;
    let negative = signed & (decision ^ xor);
    let rl_zero = rl & !decision;
    let first_low = m.uniform2 & decision;
    let second = m.uniform2 & m.uniform_high;
    // rows below the run's position `f = 2 * uniform_high + decision` leave the column
    let below = [second | first_low, second, second & decision, 0];
    let single = zc_zero | refined | signed;
    let all = rl_zero | skip;
    let clear = _mm512_mask_mov_epi32(low, skip, range);
    let refined_one = refined & decision;
    for q in 0..4 {
        let gone = (at_row[q] & single) | all | below[q];
        store(
            &mut r.cand[q],
            _mm512_mask_andnot_epi32(cand[q], gone, clear, cand[q]),
        );
        let significant = signed & at_row[q];
        let ones = load(&r.ones[q]);
        store(
            &mut r.ones[q],
            _mm512_mask_or_epi32(ones, significant | (refined_one & at_row[q]), ones, low),
        );
        store(
            &mut r.sig[q + 1],
            _mm512_mask_or_epi32(sig[q + 1], significant, sig[q + 1], low),
        );
        store(
            &mut r.sgn[q + 1],
            _mm512_mask_or_epi32(sgn[q + 1], negative & at_row[q], sgn[q + 1], low),
        );
    }
    // in significance propagation a new significance adds its later neighbours
    let spread = signed & m.propagation;
    if spread != 0 {
        let right = _mm512_and_si512(_mm512_slli_epi32::<1>(low), load(&r.columns));
        for q in 0..4 {
            let same = spread & at_row[q];
            let above = if q > 0 { spread & at_row[q - 1] } else { 0 };
            let under = if q < 3 { spread & at_row[q + 1] } else { 0 };
            let add = _mm512_maskz_mov_epi32((same | under | above) & m.rows[q], right);
            let add = _mm512_mask_or_epi32(add, above & m.rows[q], add, low);
            let add = _mm512_andnot_si512(load(&r.sig[q + 1]), add);
            let cand = load(&r.cand[q]);
            store(&mut r.cand[q], _mm512_or_si512(cand, add));
            let seen = load(&r.seen[q]);
            store(&mut r.seen[q], _mm512_or_si512(seen, add));
        }
    }
    group.masks.sign = zc_one | m.uniform2;
    group.masks.uniform1 = rl & decision;
    group.masks.uniform2 = m.uniform1;
    group.masks.uniform_high = m.uniform1 & decision;
}
