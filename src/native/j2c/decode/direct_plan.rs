// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{DecodeAllocationBudget, DecodingError, DecompositionStorage, Result, bail};

mod classic;
pub(super) use self::classic::collect_classic_code_block_data;
mod color;
mod storage;
