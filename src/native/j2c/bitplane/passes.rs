// SPDX-License-Identifier: MIT OR Apache-2.0

//! The coding passes of T.800 D.3, a word of coefficients at a time, as j2k 0.15.1 does them. The
//! coder's state stays in locals, so that no symbol ends with a write through a pointer. Inlining
//! on x86-64 lets the passes inherit the caller's target features; other targets use separate
//! functions.

use core::marker::PhantomData;

use super::super::build::SubBandType;
use super::grid::{Grid, Scan};
use super::neighbours::{
    Around, Band, DiagonalHighPass, HorizontalHighPass, Labels, NeighbourSigns, Neighbours, Signs,
    TOP_ROW, VerticalHighPass,
};

/// The coding passes in the order of T.800 D.3: the first bit-plane only has a cleanup pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PassKind {
    Cleanup,
    Significance,
    Refinement,
}

impl PassKind {
    pub(super) fn of(pass: u8) -> Self {
        match pass % 3 {
            0 => Self::Cleanup,
            1 => Self::Significance,
            _ => Self::Refinement,
        }
    }
}

/// The decisions of a pass: from the MQ decoder, or raw bits.
pub(super) trait Symbols {
    const USES_CONTEXTS: bool;

    /// C1 in Table D.11.
    fn significance(&mut self, context: usize) -> bool;

    /// C2. `rule` returns the context and the `XORbit`.
    fn sign(&mut self, rule: impl FnOnce() -> (usize, u32)) -> u64;

    /// The magnitude bits (C3) of all coefficients in `todo`, which is not
    /// empty. `later` marks those that have been refined before, `near` those of
    /// the others that have significant neighbours.
    fn refinement(&mut self, todo: u64, near: u64, later: u64) -> u64;
}

pub(super) trait RunSymbols: Symbols {
    /// Run-length symbols (C4) for `columns` columns at most. Returns how many columns were found to
    /// be zero. If the next one was found not to be, also returns the row of its first 1 bit (C5).
    /// Codes at least one column.
    fn zero_columns(&mut self, columns: u32) -> (u32, Option<u32>);
}

#[inline(always)]
fn after(at: u32) -> u64 {
    (u64::MAX - 1) << at
}

struct Word<B> {
    signs: Signs,
    outside: Neighbours,
    outside_signs: NeighbourSigns,
    neighbours: Neighbours,
    band: PhantomData<B>,
}

impl<B: Band> Word<B> {
    /// Nothing significant in the word, nor around it.
    #[inline(always)]
    fn quiet() -> Self {
        Self {
            signs: Signs::default(),
            outside: Neighbours::NONE,
            outside_signs: NeighbourSigns::NONE,
            neighbours: Neighbours::NONE,
            band: PhantomData,
        }
    }

    #[inline(always)]
    fn new(signs: Signs, around: &Around) -> Self {
        let outside = Neighbours::outside(around);
        Self {
            signs,
            outside,
            outside_signs: NeighbourSigns::outside(around),
            neighbours: outside.with(signs.significant),
            band: PhantomData,
        }
    }

    #[inline(always)]
    fn add(&mut self, symbols: &mut impl Symbols, at: u32) {
        let negative = symbols.sign(|| self.outside_signs.rule(self.signs, at));
        self.signs.negative |= negative << at;
        self.signs.significant |= 1 << at;
        self.neighbours = self.outside.with(self.signs.significant);
    }
}

/// D.3.1.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(super) fn significance_pass<B: Band, S: Symbols>(
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    let mut symbols = symbols;
    let mut scan = Scan::new(grid, causal);
    while let Some(position) = scan.next(grid) {
        // The first bit-planes of most blocks: nothing is significant here, nor around.
        if position.is_quiet() {
            position.cell.visited = 0;
            continue;
        }
        let mut word = Word::<B>::new(position.cell.signs, &position.around);
        let before = word.signs.significant;
        let mut todo = word.neighbours.any() & !before & position.valid;
        position.cell.visited = todo;
        if todo == 0 {
            continue;
        }
        let mut labels = B::labels(&word.neighbours);
        while todo != 0 {
            let at = todo.trailing_zeros();
            todo &= todo - 1;
            let context = if S::USES_CONTEXTS { labels.at(at) } else { 0 };
            if symbols.significance(context) {
                word.add(&mut symbols, at);
                labels = B::labels(&word.neighbours);
                // Coefficients after this one may have got their first
                // significant neighbour.
                todo = word.neighbours.any() & !word.signs.significant & position.valid & after(at);
                position.cell.visited |= todo;
            }
        }
        position.cell.signs = word.signs;
        if let Some(bits) = plane.get_mut(position.index) {
            *bits = word.signs.significant & !before;
        }
    }
    symbols
}

/// D.3.3.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(super) fn refinement_pass<S: Symbols>(
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    let mut symbols = symbols;
    let mut scan = Scan::new(grid, causal);
    while let Some(position) = scan.next(grid) {
        let cell = position.cell;
        let todo = cell.signs.significant & !cell.visited;
        if todo == 0 {
            continue;
        }
        let later = cell.refined;
        let near = Neighbours::outside(&position.around)
            .with(cell.signs.significant)
            .any()
            & !later;
        cell.refined |= todo;
        let ones = symbols.refinement(todo, near, later);
        if let Some(bits) = plane.get_mut(position.index) {
            *bits |= ones;
        }
    }
    symbols
}

/// D.3.4 and Table D.5.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(super) fn cleanup_pass<B: Band, S: RunSymbols>(
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    let mut symbols = symbols;
    let mut scan = Scan::new(grid, causal);
    while let Some(position) = scan.next(grid) {
        let before = position.cell.signs.significant;
        let mut todo = position.valid & !before & !position.cell.visited;
        if todo == 0 {
            continue;
        }
        let (mut word, mut labels) = if position.is_quiet() {
            (Word::<B>::quiet(), Labels::NONE)
        } else {
            let word = Word::<B>::new(position.cell.signs, &position.around);
            let labels = B::labels(&word.neighbours);
            (word, labels)
        };
        let mut runs = run_columns(&word, position.valid);
        while todo != 0 {
            let mut at = todo.trailing_zeros();
            if runs >> at & 1 != 0 {
                let columns = (!((runs >> at) * 0xF)).trailing_zeros() / 4;
                let (zero, first) = symbols.zero_columns(columns);
                at += 4 * zero;
                let Some(row) = first else {
                    todo = if at < u64::BITS {
                        todo & u64::MAX << at
                    } else {
                        0
                    };
                    continue;
                };
                at += row;
            } else {
                todo &= todo - 1;
                if !symbols.significance(labels.at(at)) {
                    continue;
                }
            }
            word.add(&mut symbols, at);
            labels = B::labels(&word.neighbours);
            runs = run_columns(&word, position.valid);
            todo &= after(at);
        }
        position.cell.signs = word.signs;
        if let Some(bits) = plane.get_mut(position.index) {
            *bits |= word.signs.significant & !before;
        }
    }
    symbols
}

/// The first rows of the columns that take a run-length symbol: four
/// coefficients, all insignificant with label 0. None of these can have been
/// visited in the significance propagation pass, which takes another label.
/// Columns with fewer than four rows are left out by `valid`.
#[inline(always)]
fn run_columns<B: Band>(word: &Word<B>, valid: u64) -> u64 {
    let quiet = !(word.signs.significant | word.neighbours.any()) & valid;
    let pairs = quiet & quiet >> 1;
    pairs & pairs >> 2 & TOP_ROW
}

/// The coding pass `kind` of a sub-band of type `sub_band`.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(super) fn coding_pass<S: RunSymbols>(
    kind: PassKind,
    sub_band: SubBandType,
    grid: &mut Grid,
    causal: bool,
    plane: &mut [u64],
    symbols: S,
) -> S {
    use SubBandType::{HighHigh, HighLow, LowHigh, LowLow};
    // Direct calls, which can be inlined.
    match (kind, sub_band) {
        (PassKind::Significance, LowLow | LowHigh) => {
            significance_pass::<VerticalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Significance, HighLow) => {
            significance_pass::<HorizontalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Significance, HighHigh) => {
            significance_pass::<DiagonalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Refinement, _) => refinement_pass(grid, causal, plane, symbols),
        (PassKind::Cleanup, LowLow | LowHigh) => {
            cleanup_pass::<VerticalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Cleanup, HighLow) => {
            cleanup_pass::<HorizontalHighPass, S>(grid, causal, plane, symbols)
        }
        (PassKind::Cleanup, HighHigh) => {
            cleanup_pass::<DiagonalHighPass, S>(grid, causal, plane, symbols)
        }
    }
}
