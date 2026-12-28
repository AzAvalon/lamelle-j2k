// SPDX-License-Identifier: MIT OR Apache-2.0

//! The state of a code-block's coefficients: a [`Cell`] of four words for each 16 columns of a
//! stripe, with a border of empty cells, as in j2k 0.15.1.

use alloc::vec::Vec;

use super::neighbours::{Around, Signs};
use crate::native::error::{Result, ValidationError};
use crate::native::try_resize_decode_elements;

pub(super) const COLUMNS: usize = 16;
/// Rows in a stripe (D.1).
pub(super) const ROWS: usize = 4;

#[derive(Clone, Copy, Default)]
pub(super) struct Cell {
    pub(super) signs: Signs,
    pub(super) visited: u64,
    pub(super) refined: u64,
}

/// Stands for the words of the next stripe with vertically causal contexts.
static EMPTY_ROW: [Cell; 3] = [Cell {
    signs: Signs {
        significant: 0,
        negative: 0,
    },
    visited: 0,
    refined: 0,
}; 3];

/// The size of a code-block, neither side 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Shape {
    pub(super) fn new(width: u32, height: u32) -> Option<Self> {
        (width != 0 && height != 0).then_some(Self {
            width: width as usize,
            height: height as usize,
        })
    }

    pub(super) fn columns(self) -> usize {
        self.width.div_ceil(COLUMNS)
    }

    pub(super) fn stripes(self) -> usize {
        self.height.div_ceil(ROWS)
    }

    pub(super) fn words(self) -> usize {
        self.columns() * self.stripes()
    }

    #[inline]
    pub(super) fn valid(self, stripe: usize, column: usize) -> u64 {
        let columns = (self.width - column * COLUMNS).min(COLUMNS);
        let rows = (self.height - stripe * ROWS).min(ROWS);
        let row_bits = 0x1111_1111_1111_1111 * ((1 << rows) - 1);
        row_bits & (u64::MAX >> (64 - 4 * columns))
    }
}

/// The words of a block with a border of empty words around them.
#[derive(Default)]
pub(super) struct Grid {
    pub(super) shape: Shape,
    cells: Vec<Cell>,
}

pub(super) struct Position<'a> {
    pub(super) cell: &'a mut Cell,
    pub(super) around: Around,
    pub(super) valid: u64,
    pub(super) index: usize,
}

impl Position<'_> {
    /// Whether nothing is significant in the word nor in those around it.
    #[inline(always)]
    pub(super) fn is_quiet(&self) -> bool {
        let around = self
            .around
            .iter()
            .flatten()
            .fold(0, |any, signs| any | signs.significant);
        around | self.cell.signs.significant == 0
    }
}

impl Grid {
    fn len(shape: Shape) -> Result<usize> {
        (shape.columns() + 2)
            .checked_mul(shape.stripes() + 2)
            .ok_or_else(|| ValidationError::ImageTooLarge.into())
    }

    pub(super) fn bytes(shape: Shape) -> Result<usize> {
        Self::len(shape)?
            .checked_mul(size_of::<Cell>())
            .ok_or_else(|| ValidationError::ImageTooLarge.into())
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        self.cells.capacity() * size_of::<Cell>()
    }

    pub(super) fn reset(&mut self, shape: Shape) -> Result<()> {
        self.cells.clear();
        try_resize_decode_elements(&mut self.cells, Self::len(shape)?, Cell::default())?;
        self.shape = shape;
        Ok(())
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(super) fn cell(&self, index: usize) -> Option<&Cell> {
        let columns = self.shape.columns();
        let (stripe, column) = (index / columns, index % columns);
        self.cells.get((stripe + 1) * (columns + 2) + column + 1)
    }
}

/// Not a function that takes a closure, because closures cannot be marked
/// `inline(always)`.
pub(super) struct Scan {
    shape: Shape,
    /// Report the words of the next stripe as insignificant (D.7).
    causal: bool,
    stripe: usize,
    column: usize,
    index: usize,
}

impl Scan {
    #[inline(always)]
    pub(super) fn new(grid: &Grid, causal: bool) -> Self {
        Self {
            shape: grid.shape,
            causal,
            stripe: 0,
            column: 0,
            index: 0,
        }
    }

    /// Returns `None` only after the last word, because `Grid::reset` makes
    /// room for all words and their border.
    #[inline(always)]
    pub(super) fn next<'a>(&mut self, grid: &'a mut Grid) -> Option<Position<'a>> {
        let columns = self.shape.columns();
        if self.column == columns {
            self.column = 0;
            self.stripe += 1;
        }
        if self.stripe == self.shape.stripes() {
            return None;
        }
        let stride = columns + 2;
        let start = self.stripe * stride + self.column;
        let cells = grid.cells.get_mut(start..start + 2 * stride + 3)?;
        let (above, rest) = cells.split_at_mut(stride);
        let (middle, below) = rest.split_at_mut(stride);
        let below = if self.causal { &EMPTY_ROW } else { &*below };
        let [a, b, c] = above.first_chunk()?;
        let [d, cell, f] = middle.first_chunk_mut()?;
        let [g, h, i] = below.first_chunk()?;
        let position = Position {
            around: [
                [a.signs, b.signs, c.signs],
                [d.signs, Signs::default(), f.signs],
                [g.signs, h.signs, i.signs],
            ],
            cell,
            valid: self.shape.valid(self.stripe, self.column),
            index: self.index,
        };
        self.column += 1;
        self.index += 1;
        Some(position)
    }
}
