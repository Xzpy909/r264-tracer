use r264_tracer::{Decoder, Frame, nal};

#[allow(dead_code)] // Not every test needs it.
/// Decodes a whole stream that must not have any errors.
pub fn decode(stream: &[u8]) -> Vec<Frame> {
    let mut decoder = Decoder::new();
    for unit in nal::annex_b_units(stream) {
        decoder.decode_nal(unit).unwrap();
    }
    decoder.flush();
    let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
    assert!(frames.iter().all(|f| !f.is_damaged()));
    frames
}

/// The samples of a frame as raw video files have them: two bytes for each,
/// low byte first, if there are more than 8 bits.
#[allow(dead_code)] // Not every test needs it.
pub fn raw(frame: &Frame) -> Vec<u8> {
    let mut out = Vec::new();
    for plane in 0..3 {
        if let Some(rows) = frame.rows(plane) {
            rows.for_each(|row| out.extend_from_slice(row));
        }
        if let Some(rows) = frame.rows_16(plane) {
            rows.for_each(|row| out.extend(row.iter().flat_map(|s| s.to_le_bytes())));
        }
    }
    out
}
