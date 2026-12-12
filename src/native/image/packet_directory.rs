// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded packet-boundary reuse behind the existing Image decode calls.

use alloc::sync::Arc;
use core::mem::size_of;
use std::sync::Mutex;

use crate::native::j2c::PacketDirectory;

const MAX_DIRECTORY_BYTES: usize = 16 << 20;

#[derive(Default)]
enum State {
    #[default]
    FirstRegion,
    RepeatedRegion,
    Ready(Arc<PacketDirectory>),
    Disabled,
}

#[derive(Default)]
pub(crate) struct PacketDirectoryCache {
    state: Mutex<State>,
}

impl PacketDirectoryCache {
    /// Charge a directory during execution, releasing it on an eligible
    /// capacity retry. Published rows must never be replayed.
    pub(super) fn decode_with_capacity_retry<'a>(
        &self,
        context: &mut crate::native::DecoderContext<'a>,
        directory: Option<Arc<PacketDirectory>>,
        (retained_image_bytes, retained_session_bytes): (usize, usize),
        mut decode: impl FnMut(
            &mut crate::native::DecoderContext<'a>,
            usize,
            Option<&Arc<PacketDirectory>>,
        ) -> crate::native::Result<()>,
    ) -> crate::native::Result<usize> {
        let mut run = |context: &mut crate::native::DecoderContext<'a>,
                       directory: Option<&Arc<PacketDirectory>>| {
            context.operation_control().check()?;
            let extra = directory.map_or(0, |value| Self::directory_bytes(value));
            let source_bytes =
                super::allocation::combine_retained_bytes(retained_image_bytes, extra)?;
            let session_bytes =
                super::allocation::combine_retained_bytes(retained_session_bytes, extra)?;
            decode(context, source_bytes, directory)?;
            Ok(session_bytes)
        };
        let result = run(context, directory.as_ref());
        if result
            .as_ref()
            .is_err_and(crate::native::j2c::is_capacity_error)
            && context.tile_decode_context.streamed_samples == 0
            && directory
                .as_ref()
                .is_some_and(|value| self.evict_if_unshared(value))
        {
            drop(directory);
            run(context, None)
        } else {
            result
        }
    }

    pub(crate) fn for_region(
        &self,
        build: impl FnOnce(usize) -> Option<PacketDirectory>,
    ) -> Option<Arc<PacketDirectory>> {
        // Only preparation is serialized. Requests borrow immutable offsets
        // after releasing this guard and decode concurrently as before.
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*state {
            State::FirstRegion => {
                *state = State::RepeatedRegion;
                None
            }
            State::RepeatedRegion => {
                let limit = MAX_DIRECTORY_BYTES;
                let overhead = size_of::<PacketDirectory>() + 2 * size_of::<usize>();
                if let Some(directory) = build(limit.saturating_sub(overhead)) {
                    let directory = Arc::new(directory);
                    *state = State::Ready(Arc::clone(&directory));
                    Some(directory)
                } else {
                    *state = State::Disabled;
                    None
                }
            }
            State::Ready(directory) => Some(Arc::clone(directory)),
            State::Disabled => None,
        }
    }

    pub(crate) fn snapshot(&self) -> Option<Arc<PacketDirectory>> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*state {
            State::Ready(directory) => Some(Arc::clone(directory)),
            _ => None,
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.snapshot().as_deref().map_or(0, Self::directory_bytes)
    }

    pub(crate) fn directory_bytes(directory: &PacketDirectory) -> usize {
        // The boundary allocation plus Arc's value and reference counters.
        directory.retained_bytes() + size_of::<PacketDirectory>() + 2 * size_of::<usize>()
    }

    pub(crate) fn evict_if_unshared(&self, directory: &Arc<PacketDirectory>) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Only this request and the Image own it. Drop both before
        // retrying, so fallback really recovers the original headroom.
        let evict = matches!(&*state, State::Ready(retained)
            if Arc::ptr_eq(retained, directory) && Arc::strong_count(directory) == 2);
        if evict {
            *state = State::Disabled;
        }
        drop(state);
        evict
    }
}
