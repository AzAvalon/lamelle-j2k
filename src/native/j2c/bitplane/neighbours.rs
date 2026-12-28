// SPDX-License-Identifier: MIT OR Apache-2.0

//! Context formation, Tables D.1 to D.4, for a whole word of coefficients at
//! once, as j2k 0.15.1 does it.
//!
//! A word holds one bit for each coefficient of 16 columns of a stripe, in scan
//! order (Figure D.1): bit `4 * column + row`. Neighbours are then found by
//! shifting, and the sums of Table D.1 are formed bit by bit with logic, for all
//! 64 coefficients in parallel.

use super::super::arithmetic_decoder::ArithmeticDecoderContext;

pub(super) const TOP_ROW: u64 = 0x1111_1111_1111_1111;
pub(super) const BOTTOM_ROW: u64 = TOP_ROW << 3;
const LAST_COLUMN: u32 = 60;

/// Positions 0 to 15 are [`Labels`] codes, of which nine occur.
pub(super) type Contexts = [ArithmeticDecoderContext; 32];
/// Labels 14 to 16 of Table D.4: the first refinement without and with
/// significant neighbours, and later ones.
pub(super) const REFINEMENT: usize = 16;
/// Labels 9 to 13 of Table D.3.
const SIGN: u8 = 20;
pub(super) const RUN_LENGTH: usize = 25;
pub(super) const UNIFORM: usize = 26;

/// Table D.7.
pub(super) const INITIAL: Contexts = {
    let mut contexts = [ArithmeticDecoderContext::empty(); 32];
    contexts[0] = ArithmeticDecoderContext::at(4);
    contexts[RUN_LENGTH] = ArithmeticDecoderContext::at(3);
    contexts[UNIFORM] = ArithmeticDecoderContext::at(46);
    contexts
};

#[derive(Clone, Copy, Default)]
pub(super) struct Signs {
    pub(super) significant: u64,
    /// Only set for significant coefficients.
    pub(super) negative: u64,
}

impl Signs {
    fn positive(self) -> u64 {
        self.significant & !self.negative
    }
}

/// A word and the eight around it: rows from top to bottom, words from left to
/// right. The word in the middle is not used.
pub(super) type Around = [[Signs; 3]; 3];

#[inline(always)]
fn upper(word: u64, above: u64) -> u64 {
    word << 1 & !TOP_ROW | above >> 3 & TOP_ROW
}

#[inline(always)]
fn lower(word: u64, below: u64) -> u64 {
    word >> 1 & !BOTTOM_ROW | below << 3 & BOTTOM_ROW
}

/// Significance of the eight neighbours of Figure D.2, one word for each.
#[derive(Clone, Copy)]
pub(super) struct Neighbours {
    h: [u64; 2],
    v: [u64; 2],
    d: [u64; 4],
}

impl Neighbours {
    pub(super) const NONE: Self = Self {
        h: [0; 2],
        v: [0; 2],
        d: [0; 4],
    };

    /// The part that comes from other words. It does not change while the
    /// middle word is coded.
    #[inline(always)]
    pub(super) fn outside(around: &Around) -> Self {
        let [above, middle, below] = around;
        let up = |at: usize| upper(middle[at].significant, above[at].significant);
        let down = |at: usize| lower(middle[at].significant, below[at].significant);
        Self {
            h: [
                middle[0].significant >> LAST_COLUMN,
                middle[2].significant << LAST_COLUMN,
            ],
            v: [
                upper(0, above[1].significant),
                lower(0, below[1].significant),
            ],
            d: [
                up(0) >> LAST_COLUMN,
                up(2) << LAST_COLUMN,
                down(0) >> LAST_COLUMN,
                down(2) << LAST_COLUMN,
            ],
        }
    }

    #[inline(always)]
    pub(super) fn with(&self, significant: u64) -> Self {
        let up = upper(significant, 0) | self.v[0];
        let down = lower(significant, 0) | self.v[1];
        Self {
            h: [significant << 4 | self.h[0], significant >> 4 | self.h[1]],
            v: [up, down],
            d: [
                up << 4 | self.d[0],
                up >> 4 | self.d[1],
                down << 4 | self.d[2],
                down >> 4 | self.d[3],
            ],
        }
    }

    /// Exactly the coefficients whose label in Table D.1 is not 0.
    #[inline(always)]
    pub(super) fn any(&self) -> u64 {
        let [h0, h1] = self.h;
        let [v0, v1] = self.v;
        let [d0, d1, d2, d3] = self.d;
        h0 | h1 | v0 | v1 | d0 | d1 | d2 | d3
    }
}

#[inline(always)]
fn two_of([a, b, c, d]: [u64; 4]) -> u64 {
    a & b | c & d | (a | b) & (c | d)
}

/// Table D.1 labels as 4-bit codes spread over four words, renumbered to be
/// cheap to compute. Code 0 is label 0.
#[derive(Clone, Copy)]
pub(super) struct Labels([u64; 4]);

impl Labels {
    pub(super) const NONE: Self = Self([0; 4]);

    #[inline(always)]
    pub(super) fn at(&self, at: u32) -> usize {
        let [a, b, c, d] = self.0.map(|word| (word >> at) as usize & 1);
        a | b << 1 | c << 2 | d << 3
    }
}

/// A column of Table D.1.
pub(super) trait Band {
    fn labels(neighbours: &Neighbours) -> Labels;
}

/// LL and LH.
pub(super) struct VerticalHighPass;
pub(super) struct HorizontalHighPass;
pub(super) struct DiagonalHighPass;

/// The first column of Table D.1. Labels 1 to 8 get the codes 1, 3, 4, 6, 8, 9,
/// 12, 14.
#[inline(always)]
fn straight_labels(h: [u64; 2], v: [u64; 2], d: [u64; 4]) -> Labels {
    let h_any = h[0] | h[1];
    let h_two = h[0] & h[1];
    let v_any = v[0] | v[1];
    let v_two = v[0] & v[1];
    let d_any = d[0] | d[1] | d[2] | d[3];
    let d_two = two_of(d);
    let bit2 = h_two | v_any;
    Labels([
        d_any & !bit2,
        h_two | !h_any & (v_two | d_two & !v_any),
        bit2,
        h_any,
    ])
}

impl Band for VerticalHighPass {
    #[inline(always)]
    fn labels(n: &Neighbours) -> Labels {
        straight_labels(n.h, n.v, n.d)
    }
}

impl Band for HorizontalHighPass {
    #[inline(always)]
    fn labels(n: &Neighbours) -> Labels {
        straight_labels(n.v, n.h, n.d)
    }
}

impl Band for DiagonalHighPass {
    /// Labels 1 to 8 get the codes 1, 3, 4, 5, 7, 8, 9, 12.
    #[inline(always)]
    fn labels(n: &Neighbours) -> Labels {
        let [h0, h1] = n.h;
        let [v0, v1] = n.v;
        let [d0, d1, d2, d3] = n.d;
        let hv_any = h0 | h1 | v0 | v1;
        let hv_two = two_of([h0, h1, v0, v1]);
        let d_any = d0 | d1 | d2 | d3;
        let d_two = two_of(n.d);
        let d_three = d0 & d1 & (d2 | d3) | d2 & d3 & (d0 | d1);
        Labels([
            hv_any & !d_three,
            hv_two & !d_two,
            d_three | d_any & !d_two,
            d_two,
        ])
    }
}

/// Tables D.2 and D.3 by which signs occur among the neighbours: bit 0 for a
/// positive horizontal neighbour, bit 1 for a negative one, bits 2 and 3 for
/// the vertical ones. Both signs cancel out, as does none. An entry holds the
/// position of the context and, in the top bit, the `XORbit`.
static SIGN_RULES: [u8; 16] = {
    let mut rules = [0; 16];
    let mut signs = 0;
    while signs < rules.len() {
        let horizontal = (signs & 1) as i32 - (signs >> 1 & 1) as i32;
        let vertical = (signs >> 2 & 1) as i32 - (signs >> 3 & 1) as i32;
        // Table D.3 is symmetric: flipping both contributions flips the XORbit.
        // Labels 9 to 13 in order are (0,0), (0,1), (1,-1), (1,0), (1,1).
        let order = 3 * horizontal + vertical;
        rules[signs] = (SIGN + order.unsigned_abs() as u8) | if order < 0 { 0x80 } else { 0 };
        signs += 1;
    }
    rules
};

#[derive(Clone, Copy)]
pub(super) struct NeighbourSigns {
    outside: [u64; 4],
}

impl NeighbourSigns {
    pub(super) const NONE: Self = Self { outside: [0; 4] };

    #[inline(always)]
    pub(super) fn outside(around: &Around) -> Self {
        let [above, middle, below] = around;
        let horizontal = |pick: fn(Signs) -> u64| {
            pick(middle[0]) >> LAST_COLUMN | pick(middle[2]) << LAST_COLUMN
        };
        let vertical = |pick: fn(Signs) -> u64| upper(0, pick(above[1])) | lower(0, pick(below[1]));
        Self {
            outside: [
                horizontal(Signs::positive),
                horizontal(|signs| signs.negative),
                vertical(Signs::positive),
                vertical(|signs| signs.negative),
            ],
        }
    }

    #[inline(always)]
    pub(super) fn rule(&self, word: Signs, at: u32) -> (usize, u32) {
        let [h_plus, h_minus, v_plus, v_minus] = self.outside;
        let (plus, minus) = (word.positive(), word.negative);
        let bit = |word: u64| (word >> at) as usize & 1;
        let signs = bit(plus << 4 | plus >> 4 | h_plus)
            | bit(minus << 4 | minus >> 4 | h_minus) << 1
            | bit(upper(plus, 0) | lower(plus, 0) | v_plus) << 2
            | bit(upper(minus, 0) | lower(minus, 0) | v_minus) << 3;
        let rule = SIGN_RULES[signs];
        (usize::from(rule & 0x7F), u32::from(rule >> 7))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::classic::{
        SIGN_CONTEXT_LOOKUP, ZERO_CTX_HH_LOOKUP, ZERO_CTX_HL_LOOKUP, ZERO_CTX_LL_LH_LOOKUP,
    };

    /// Column 5, row 1 of a stripe: all its neighbours are in the same word.
    const HERE: u32 = 21;

    #[test]
    fn labels_are_those_of_the_standard() {
        // Bits of the tables' index, from the lowest: B, BR, R, BL, L, TR, T, TL.
        const PLACES: [u32; 8] = [22, 26, 25, 18, 17, 24, 20, 16];
        fn check<B: Band>(table: &[u8; 256], codes: [usize; 9]) {
            for (index, &label) in table.iter().enumerate() {
                let word = (0..8).fold(0_u64, |word, bit| {
                    word | (index as u64 >> bit & 1) << PLACES[bit]
                });
                let neighbours = Neighbours::NONE.with(word);
                let code = B::labels(&neighbours).at(HERE);
                assert_eq!(code, codes[usize::from(label)], "neighbours {index:#010b}");
                assert_eq!(neighbours.any() >> HERE & 1 != 0, label != 0);
            }
        }
        let straight = [0, 1, 3, 4, 6, 8, 9, 12, 14];
        check::<VerticalHighPass>(&ZERO_CTX_LL_LH_LOOKUP, straight);
        check::<HorizontalHighPass>(&ZERO_CTX_HL_LOOKUP, straight);
        check::<DiagonalHighPass>(&ZERO_CTX_HH_LOOKUP, [0, 1, 3, 4, 5, 7, 8, 9, 12]);
    }

    #[test]
    fn sign_rules_are_those_of_the_standard() {
        // Below, right, left and above: 0 for none, 1 for a positive and 2 for a negative one.
        for index in 0..81_usize {
            let mut word = Signs::default();
            let mut merged = 0;
            let mut rest = index;
            for (pair, place) in [22, 25, 17, 20].into_iter().enumerate() {
                let kind = rest % 3;
                rest /= 3;
                if kind != 0 {
                    word.significant |= 1 << place;
                    word.negative |= ((kind - 1) as u64) << place;
                    merged |= 1 << (2 * pair + kind - 1);
                }
            }
            let (label, xor) = SIGN_CONTEXT_LOOKUP[merged];
            let (context, flip) = NeighbourSigns::NONE.rule(word, HERE);
            assert_eq!(context, usize::from(SIGN + label - 9), "neighbours {index}");
            assert_eq!(flip, u32::from(xor), "neighbours {index}");
        }
    }
}
