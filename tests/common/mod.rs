use r264_tracer::{Decoder, Frame, nal};

/// Decodes a whole stream that must not have any errors.
pub fn decode(stream: &[u8]) -> Vec<Frame> {
    let mut decoder = Decoder::new();
    for unit in nal::annex_b_units(stream) {
        decoder.decode_nal(unit).unwrap();
    }
    decoder.flush();
    let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
    assert!(frames.iter().all(|f| f.missing_macroblocks() == 0));
    frames
}
