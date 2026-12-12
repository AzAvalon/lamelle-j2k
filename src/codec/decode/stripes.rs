// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded row decodes of a whole image in one streamed region decode.
//!
//! A region decode of the whole image hands its rows to a sink as they are
//! finished, top to bottom when every tile spans the image's width. The
//! sink here packs them into a stripe buffer of at most the caller's
//! stripe height and hands each full stripe to the caller, so every
//! code-block and wavelet row is decoded once however short the stripes
//! are, while the packed output held stays one stripe.
