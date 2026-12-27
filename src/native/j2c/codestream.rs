//! Read and decode a JPEG2000 codestream, as described in Annex A.

pub(crate) mod allocation;
mod auxiliary;
mod coding;
mod header;
pub(crate) mod markers;
mod model;
mod progression;
mod quantization;
mod size;
mod validation;

pub(crate) use auxiliary::{
    marker_segment_payload, parse_marker_segment, plt_marker, rgn_marker, skip_marker_segment,
};
pub(crate) use coding::{MAX_LAYER_COUNT, coc_marker, cod_marker};
pub(crate) use header::{apply_reduction_to_size, read_header};
pub(crate) use model::component_index_bytes;
pub(crate) use model::{
    CodeBlockStyle, CodingStyleComponent, CodingStyleDefault, CodingStyleFlags,
    CodingStyleParameters, ComponentInfo, ComponentSizeInfo, Header, PacketLengthMarker,
    PpmMarkerData, PpmPacket, ProgressionChange, ProgressionOrder, QuantizationInfo,
    QuantizationStyle, RgnMarkerData, SizeData, StepSize, WaveletTransform, samples_in,
};
pub(crate) use progression::poc_marker;
pub(crate) use quantization::{qcc_marker, qcd_marker};
