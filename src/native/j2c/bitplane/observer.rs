// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::native::profile;

pub(super) trait J2kDecodeObserver {
    #[allow(clippy::inline_always, reason = "hot observer hook")]
    #[inline(always)]
    fn phase_start(&self) -> Option<profile::ProfileInstant> {
        None
    }

    #[inline(always)]
    fn add_sigprop_us(&mut self, _start: Option<profile::ProfileInstant>) {}

    #[inline(always)]
    fn add_magref_us(&mut self, _start: Option<profile::ProfileInstant>) {}

    #[inline(always)]
    fn add_cleanup_us(&mut self, _start: Option<profile::ProfileInstant>) {}

    #[inline(always)]
    fn add_bypass_us(&mut self, _start: Option<profile::ProfileInstant>) {}
}

pub(super) struct NoJ2kDecodeStats;

impl J2kDecodeObserver for NoJ2kDecodeStats {}
