//! The instruction set of the kernels: the best the processor has, chosen once, unless
//! `LAMELLE_J2K_SIMD` caps it: `scalar` on any processor; on x86, `avx2` leaves AVX-512 out, and
//! the name of a lower level, from `sse` to `avx`, runs the scalar code, as no kernel stops there.
//! Any other value leaves the best. AVX-512 is a level with the feature `avx512` only.

use std::sync::OnceLock;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::vector::Avx2;
#[cfg(target_arch = "aarch64")]
use super::vector::Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::vector::Simd128;

/// An instruction set, with the proof that the processor runs it.
#[derive(Clone, Copy)]
pub(crate) enum Isa {
    Scalar,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2(Avx2),
    /// AVX2 compiled with AVX-512, and sixteen lanes where a kernel has them.
    #[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
    Avx512(Avx2<true>),
    #[cfg(target_arch = "aarch64")]
    Neon(Neon),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Simd128(Simd128),
}

impl Isa {
    /// The best that the processor has.
    pub(super) fn best() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(token) = Avx2::detect() {
            #[cfg(feature = "avx512")]
            if let Some(wide) = token.widen() {
                return Self::Avx512(wide);
            }
            return Self::Avx2(token);
        }
        #[cfg(target_arch = "aarch64")]
        return Self::Neon(Neon::new());
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        return Self::Simd128(Simd128::new());
        #[allow(unreachable_code, reason = "reached on targets without vector kernels")]
        Self::Scalar
    }

    /// `self` without AVX-512.
    fn narrow(self) -> Self {
        #[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
        if let Self::Avx512(_) = self {
            return Avx2::detect().map_or(Self::Scalar, Self::Avx2);
        }
        self
    }

    /// `self`, or the level `name` when it is lower.
    pub(super) fn capped(self, name: &str) -> Self {
        match name {
            "scalar" => Self::Scalar,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "sse" | "sse2" | "sse3" | "ssse3" | "sse4.1" | "sse4.2" | "avx" => Self::Scalar,
            "avx2" => self.narrow(),
            _ => self,
        }
    }

    /// Whether this call may decode code-blocks in the AVX-512 lanes, which need a few
    /// extensions more than the other sixteen-lane kernels.
    #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
    pub(crate) fn avx512() -> bool {
        matches!(Self::current(), Self::Avx512(_)) && super::tier1::available()
    }

    #[allow(dead_code)] // used by the fuzz targets and the tests
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2(_) => "avx2",
            #[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
            Self::Avx512(_) => "avx512",
            #[cfg(target_arch = "aarch64")]
            Self::Neon(_) => "neon",
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::Simd128(_) => "simd128",
        }
    }

    /// The instruction set of this call: the process's, or the fuzz target's override.
    #[inline]
    pub(crate) fn current() -> Self {
        #[cfg(any(
            feature = "fuzzing",
            all(test, feature = "avx512", target_arch = "x86_64")
        ))]
        if let Some(isa) = OVERRIDE.get() {
            return isa;
        }
        Self::detected()
    }

    /// The instruction set of this process, chosen once.
    pub(super) fn detected() -> Self {
        static CURRENT: OnceLock<Isa> = OnceLock::new();
        *CURRENT.get_or_init(|| match std::env::var("LAMELLE_J2K_SIMD") {
            Ok(name) => Self::best().capped(&name),
            Err(_) => Self::best(),
        })
    }
}

#[cfg(any(
    feature = "fuzzing",
    all(test, feature = "avx512", target_arch = "x86_64")
))]
std::thread_local! {
    /// For the fuzz targets and tests: the instruction set of this thread.
    static OVERRIDE: core::cell::Cell<Option<Isa>> = const { core::cell::Cell::new(None) };
}

/// For the fuzz targets: every instruction set this processor runs, by name.
#[cfg(feature = "fuzzing")]
pub(crate) fn available() -> Vec<&'static str> {
    let best = Isa::best();
    let mut names = vec!["scalar"];
    if best.narrow().name() != best.name() {
        names.push(best.narrow().name());
    }
    if best.name() != "scalar" {
        names.push(best.name());
    }
    names
}

/// For the fuzz targets and tests: runs `run` with the instruction set `name` on this thread
/// (the scalar code for a name the processor does not run).
#[cfg(any(
    feature = "fuzzing",
    all(test, feature = "avx512", target_arch = "x86_64")
))]
pub(crate) fn with<T>(name: &str, run: impl FnOnce() -> T) -> T {
    let best = Isa::best();
    OVERRIDE.set(Some(
        [best, best.narrow()]
            .into_iter()
            .find(|isa| isa.name() == name)
            .unwrap_or(Isa::Scalar),
    ));
    let result = run();
    OVERRIDE.set(None);
    result
}
