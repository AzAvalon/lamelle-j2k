//! Every vector operation against the scalar code, bit for bit, on awkward values.

use crate::native::math::{ScalarSimd, Simd};

/// Values that test rounding, saturation, signs and NaN, then pseudo-random ones.
fn values() -> Vec<f32> {
    let mut values = vec![
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        2.5,
        -2.5,
        0.499_999_97,
        254.5,
        255.0,
        255.49,
        255.5,
        256.0,
        -1.0,
        -0.6,
        1e9,
        -1e9,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        8_388_607.5,
        127.5,
    ];
    let mut state = 0x2545_f491_u32;
    while values.len() % 8 != 0 || values.len() < 4096 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let unit = (state >> 8) as f32 / (1 << 24) as f32;
        values.push(if state.is_multiple_of(3) {
            unit * 600.0 - 200.0
        } else {
            unit * 2.0 - 1.0
        });
    }
    values
}

#[cfg(not(all(target_arch = "wasm32", feature = "wasm-unfused")))]
/// Lanes of `mul_add` whose sum in `f64` lands on a tie of `f32` or under its normal range, and
/// ordinary ones beside them.
fn mul_add_edges() -> [[f32; 8]; 3] {
    let half_epsilon = f32::EPSILON / 2.0;
    [
        [
            1.0,
            3.0,
            f32::MIN_POSITIVE,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            1.0,
            2.0,
        ],
        [
            half_epsilon,
            0.25,
            0.75,
            1.0,
            half_epsilon,
            1.0 - half_epsilon,
            1.0,
            half_epsilon,
        ],
        [
            1.0,
            1.0,
            f32::MIN_POSITIVE * 0.25,
            half_epsilon,
            -1.0,
            0.0,
            -1.0,
            4.0,
        ],
    ]
}

fn bits(lanes: [f32; 8]) -> [u32; 8] {
    // Miri picks the sign and the payload of a NaN result at random, as the language allows: under
    // Miri every NaN is the same value. Natively the bits are compared as they are.
    lanes.map(|lane| {
        if cfg!(miri) && lane.is_nan() {
            f32::NAN.to_bits()
        } else {
            lane.to_bits()
        }
    })
}

fn check<S: Simd>(simd: S) {
    let values = values();
    let scalar = ScalarSimd;
    for (at, chunk) in values.as_chunks::<8>().0.iter().enumerate() {
        let other = &values[(at * 8 + 13) % (values.len() - 8)..][..8];
        let third = &values[(at * 8 + 101) % (values.len() - 8)..][..8];
        let (a, b, c) = (simd.load(chunk), simd.load(other), simd.load(third));
        let (sa, sb, sc) = (scalar.load(chunk), scalar.load(other), scalar.load(third));
        let same = |vector: S::F, reference: [f32; 8], what: &str| {
            assert_eq!(
                bits(simd.to_array(vector)),
                bits(reference),
                "{what} at {at}"
            );
        };
        same(simd.add(a, b), scalar.add(sa, sb), "add");
        same(simd.sub(a, b), scalar.sub(sa, sb), "sub");
        same(simd.mul(a, b), scalar.mul(sa, sb), "mul");
        same(simd.div(a, b), scalar.div(sa, sb), "div");
        same(simd.mul_add(a, b, c), scalar.mul_add(sa, sb, sc), "mul_add");
        // one rounding of the exact value, as `f32::mul_add` (not with
        // `wasm-unfused`, which rounds twice on purpose)
        #[cfg(not(all(target_arch = "wasm32", feature = "wasm-unfused")))]
        {
            let fused: [f32; 8] = core::array::from_fn(|i| sa[i].mul_add(sb[i], sc[i]));
            same(simd.mul_add(a, b, c), fused, "mul_add fused");
        }
        same(simd.floor(a), scalar.floor(sa), "floor");
        same(
            simd.round_ties_even(a),
            scalar.round_ties_even(sa),
            "round_ties_even",
        );
        same(simd.zip_low(a, b), scalar.zip_low(sa, sb), "zip_low");
        same(simd.zip_high(a, b), scalar.zip_high(sa, sb), "zip_high");
        let (even, odd) = simd.deinterleave(a, b);
        let (scalar_even, scalar_odd) = scalar.deinterleave(sa, sb);
        same(even, scalar_even, "deinterleave even");
        same(odd, scalar_odd, "deinterleave odd");
        same(simd.slide::<1>(a, b), scalar.slide::<1>(sa, sb), "slide 1");
        same(simd.slide::<3>(a, b), scalar.slide::<3>(sa, sb), "slide 3");
        same(simd.slide::<4>(a, b), scalar.slide::<4>(sa, sb), "slide 4");
        same(simd.slide::<6>(a, b), scalar.slide::<6>(sa, sb), "slide 6");
        same(simd.slide::<7>(a, b), scalar.slide::<7>(sa, sb), "slide 7");
        // Signed zeros aside, which no pixel can tell apart.
        let min = simd
            .to_array(simd.min(a, b))
            .map(|it| if it == 0.0 { 0.0 } else { it });
        let scalar_min = scalar
            .min(sa, sb)
            .map(|it| if it == 0.0 { 0.0 } else { it });
        assert_eq!(bits(min), bits(scalar_min), "min at {at}");
        let max = simd
            .to_array(simd.max(a, b))
            .map(|it| if it == 0.0 { 0.0 } else { it });
        let scalar_max = scalar
            .max(sa, sb)
            .map(|it| if it == 0.0 { 0.0 } else { it });
        assert_eq!(bits(max), bits(scalar_max), "max at {at}");
        let (mut out, mut scalar_out) = ([0_u8; 24], [0_u8; 24]);
        simd.store_rgb8([a, b, c], &mut out);
        scalar.store_rgb8([sa, sb, sc], &mut scalar_out);
        assert_eq!(out, scalar_out, "store_rgb8 at {at}");
        simd.store_ycbcr_rgb8([a, b, c], &mut out);
        scalar.store_ycbcr_rgb8([sa, sb, sc], &mut scalar_out);
        assert_eq!(out, scalar_out, "store_ycbcr_rgb8 at {at}");
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-unfused")))]
    {
        let [a, b, c] = mul_add_edges();
        let fused: [f32; 8] = core::array::from_fn(|i| a[i].mul_add(b[i], c[i]));
        let vector = simd.mul_add(simd.load(&a), simd.load(&b), simd.load(&c));
        assert_eq!(bits(simd.to_array(vector)), bits(fused), "mul_add edges");
    }
}

#[test]
fn vectors_give_the_scalar_values() {
    match super::Isa::current() {
        super::Isa::Scalar => check(ScalarSimd),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx2(token) => token.vectorize(|| check(token)),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx512(token) => token.vectorize(|| check(token)),
        #[cfg(target_arch = "aarch64")]
        super::Isa::Neon(token) => check(token),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        super::Isa::Simd128(token) => check(token),
    }
}

/// Two HT quads from pseudo-random bytes, symbols and offsets, against the reference.
fn check_ht_quads<S: Simd>(simd: S) {
    use crate::native::math::ht_quad_pair_reference;
    let mut state = 0x9e37_79b9_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut data: Vec<u8> = (0..256).map(|_| next() as u8).collect();
    data.extend([0xFF; 16]);
    for _ in 0..20_000 {
        let inf = [next() & 0xFFF0, next() & 0xFFF0];
        let uq = [1 + next() % 25, 1 + next() % 25];
        let p_shift = 5 + next() % 20;
        // Some starts past the data, where the window is all ones.
        let start = (next() % (data.len() as u32 * 8 + 64)) as usize;
        let (mut at, mut reference_at) = (start, start);
        let got = simd.ht_quad_pair(&data, &mut at, inf, uq, p_shift);
        let want = ht_quad_pair_reference(&data, &mut reference_at, inf, uq, p_shift);
        assert_eq!(got, want, "ht quads {inf:?} {uq:?} {p_shift} at {start}");
        assert_eq!(at, reference_at, "ht quad bits {inf:?} {uq:?} at {start}");
    }
}

#[test]
fn ht_quad_pairs_give_the_reference_values() {
    match super::Isa::current() {
        super::Isa::Scalar => check_ht_quads(ScalarSimd),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx2(token) => token.vectorize(|| check_ht_quads(token)),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx512(token) => token.vectorize(|| check_ht_quads(token)),
        #[cfg(target_arch = "aarch64")]
        super::Isa::Neon(token) => check_ht_quads(token),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        super::Isa::Simd128(token) => check_ht_quads(token),
    }
}

/// Eight coefficient words to samples, both dequantizations, against the per-word reference.
fn check_dequantize<S: Simd>(simd: S) {
    use crate::native::math::{DequantParams, dequantize_word};
    let mut state = 0x1234_5678_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for round in 0..20_000 {
        let params = DequantParams {
            irreversible_midpoint: round % 2 == 0,
            shift: next() % 24,
            scale: f32::from_bits(0x2000_0000 + (next() % 0x1000_0000)),
            step: f32::from_bits(0x3000_0000 + (next() % 0x1000_0000)),
        };
        let words: [u32; 8] = core::array::from_fn(|lane| if lane == 0 { 0 } else { next() });
        let got = simd.dequantize_eight(words, params).map(f32::to_bits);
        let want = words.map(|word| dequantize_word(word, params).to_bits());
        assert_eq!(got, want, "dequantize {words:?} {params:?}");
    }
}

#[test]
fn dequantization_gives_the_reference_values() {
    match super::Isa::current() {
        super::Isa::Scalar => check_dequantize(ScalarSimd),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx2(token) => token.vectorize(|| check_dequantize(token)),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx512(token) => token.vectorize(|| check_dequantize(token)),
        #[cfg(target_arch = "aarch64")]
        super::Isa::Neon(token) => check_dequantize(token),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        super::Isa::Simd128(token) => check_dequantize(token),
    }
}

/// The dequantizing quad pair kernel against the reference, bit for bit.
fn check_ht_quads_f32<S: Simd>(simd: S) {
    use crate::native::math::{DequantParams, dequantize_word, ht_quad_pair_reference};
    let mut state = 0x7f4a_7c15_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut data: Vec<u8> = (0..256).map(|_| next() as u8).collect();
    data.extend([0xFF; 16]);
    for round in 0..20_000 {
        let inf = [next() & 0xFFF0, next() & 0xFFF0];
        let uq = [1 + next() % 25, 1 + next() % 25];
        let p_shift = 5 + next() % 20;
        let params = DequantParams {
            irreversible_midpoint: round % 2 == 0,
            shift: next() % 24,
            scale: f32::from_bits(0x2000_0000 + (next() % 0x1000_0000)),
            step: f32::from_bits(0x3000_0000 + (next() % 0x1000_0000)),
        };
        let start = (next() % (data.len() as u32 * 8 + 64)) as usize;
        let (mut at, mut reference_at) = (start, start);
        let got = simd.ht_quad_pair_f32(&data, &mut at, inf, uq, p_shift, params);
        let want = ht_quad_pair_reference(&data, &mut reference_at, inf, uq, p_shift);
        assert_eq!(
            got.top.map(f32::to_bits),
            want.top.map(|w| dequantize_word(w, params).to_bits())
        );
        assert_eq!(
            got.bottom.map(f32::to_bits),
            want.bottom.map(|w| dequantize_word(w, params).to_bits())
        );
        assert_eq!(got.v_n, want.v_n);
        assert_eq!(at, reference_at);
    }
}

#[test]
fn dequantizing_quad_pairs_give_the_reference_values() {
    match super::Isa::current() {
        super::Isa::Scalar => check_ht_quads_f32(ScalarSimd),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx2(token) => token.vectorize(|| check_ht_quads_f32(token)),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx512(token) => token.vectorize(|| check_ht_quads_f32(token)),
        #[cfg(target_arch = "aarch64")]
        super::Isa::Neon(token) => check_ht_quads_f32(token),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        super::Isa::Simd128(token) => check_ht_quads_f32(token),
    }
}

/// Every Y, Cb and Cr of 8-bit samples (and halves between them, which round): the vector
/// YCbCr pack gives the scalar bytes, which are OpenSlide's (`crate::native::ycbcr`).
fn check_ycbcr_everywhere<S: Simd>(simd: S) {
    let scalar = ScalarSimd;
    let (mut out, mut scalar_out) = ([0_u8; 24], [0_u8; 24]);
    // Miri interprets the code hundreds of times slower: a coarse grid with both ends of the range
    let grid = if cfg!(miri) { 17 } else { 1 };
    for cb in (0..256).step_by(grid) {
        for cr in (0..256).step_by(grid) {
            for y in (0..256).step_by(8 * grid.min(2)) {
                let lanes: [[f32; 8]; 3] = [
                    core::array::from_fn(|lane| (y + lane) as f32),
                    core::array::from_fn(|lane| cb as f32 + [0.0, 0.5, -0.5, 0.49][lane % 4]),
                    core::array::from_fn(|lane| cr as f32 + [0.0, -0.5, 0.5, -0.49][lane % 4]),
                ];
                simd.store_ycbcr_rgb8(lanes.map(|it| simd.load(&it)), &mut out);
                scalar.store_ycbcr_rgb8(lanes.map(|it| scalar.load(&it)), &mut scalar_out);
                assert_eq!(out, scalar_out, "y {y} cb {cb} cr {cr}");
            }
        }
    }
}

#[test]
fn ycbcr_store_gives_the_scalar_bytes_everywhere() {
    match super::Isa::current() {
        super::Isa::Scalar => check_ycbcr_everywhere(ScalarSimd),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx2(token) => token.vectorize(|| check_ycbcr_everywhere(token)),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx512(token) => token.vectorize(|| check_ycbcr_everywhere(token)),
        #[cfg(target_arch = "aarch64")]
        super::Isa::Neon(token) => check_ycbcr_everywhere(token),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        super::Isa::Simd128(token) => check_ycbcr_everywhere(token),
    }
}

#[cfg(not(all(target_arch = "wasm32", feature = "wasm-unfused")))]
/// `mul_add` on pseudo-random bit patterns (subnormals, infinities and NaN among them) and
/// on products near the bottom of the normal range, against [`f32::mul_add`].
fn check_mul_add_bits<S: Simd>(simd: S) {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Miri interprets the code hundreds of times slower
    let rounds = if cfg!(miri) { 500 } else { 50_000 };
    for round in 0..rounds {
        let lanes = |next: &mut dyn FnMut() -> u64| -> [f32; 8] {
            core::array::from_fn(|_| {
                let bits = next() as u32;
                // every other round, magnitudes near f32::MIN_POSITIVE
                if round % 2 == 0 {
                    f32::from_bits(bits)
                } else {
                    f32::from_bits((bits & 0x81FF_FFFF) | 0x1E00_0000)
                }
            })
        };
        let (a, b, c) = (lanes(&mut next), lanes(&mut next), lanes(&mut next));
        let c = if round % 2 == 0 {
            c
        } else {
            c.map(|x| x * f32::MIN_POSITIVE)
        };
        let fused: [f32; 8] = core::array::from_fn(|i| a[i].mul_add(b[i], c[i]));
        let got = simd.to_array(simd.mul_add(simd.load(&a), simd.load(&b), simd.load(&c)));
        for lane in 0..8 {
            assert!(
                got[lane].to_bits() == fused[lane].to_bits()
                    || (got[lane].is_nan() && fused[lane].is_nan()),
                "{:e} * {:e} + {:e}: {:e}, fused {:e}",
                a[lane],
                b[lane],
                c[lane],
                got[lane],
                fused[lane]
            );
        }
    }
}

#[test]
#[cfg(not(all(target_arch = "wasm32", feature = "wasm-unfused")))]
fn mul_add_is_fused() {
    match super::Isa::current() {
        super::Isa::Scalar => check_mul_add_bits(ScalarSimd),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx2(token) => token.vectorize(|| check_mul_add_bits(token)),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        super::Isa::Avx512(token) => token.vectorize(|| check_mul_add_bits(token)),
        #[cfg(target_arch = "aarch64")]
        super::Isa::Neon(token) => check_mul_add_bits(token),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        super::Isa::Simd128(token) => check_mul_add_bits(token),
    }
}
