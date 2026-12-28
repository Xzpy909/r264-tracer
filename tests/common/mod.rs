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

#[allow(dead_code)] // Not every test needs it.
pub fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg())
        })
    })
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

/// A NAL unit with a message of up to 254 bytes.
#[allow(dead_code)] // Not every test needs it.
pub fn message(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut unit = vec![6, kind, payload.len() as u8];
    for &byte in payload.iter().chain(&[0x80]) {
        // Two zeros and a small number would look like a start code.
        if unit.ends_with(&[0, 0]) && byte <= 3 {
            unit.push(3);
        }
        unit.push(byte);
    }
    unit
}

/// A NAL unit with captions.
#[allow(dead_code)] // Not every test needs it.
pub fn captions(data: &[[u8; 3]]) -> Vec<u8> {
    let start = b"\xb5\0\x31GA94\x03";
    let count = 0x40 | data.len() as u8;
    message(
        4,
        &[&start[..], &[count, 0xff], data.as_flattened(), &[0xff]].concat(),
    )
}

/// Starts a stream at each of its pictures and checks that the frames that are
/// not called damaged are right. After a recovery point such frames have to
/// come soon. Returns after how many recovery points they did.
///
/// Does the same with one picture missing a bit later.
#[allow(dead_code)] // Not every test needs it.
pub fn check_starts(stream: &[u8], case: &str) -> usize {
    // Each NAL unit with the number of its picture.
    let mut units = Vec::new();
    let (mut count, mut is_between) = (0, true);
    for unit in nal::annex_b_units(stream) {
        let is_slice = matches!(unit[0] & 0x1f, 1 | 5);
        if is_slice && unit[1] & 0x80 != 0 && !is_between {
            count += 1;
        } else if !is_slice && !is_between {
            count += 1;
            is_between = true;
        }
        if is_slice {
            is_between = false;
        }
        units.push((count, unit));
    }
    let decode = |start: i64, lost: Option<i64>| {
        let mut decoder = Decoder::new();
        for &(number, unit) in &units {
            let is_parameter_set = matches!(unit[0] & 0x1f, 7 | 8);
            if (number < start && !is_parameter_set) || Some(number) == lost {
                continue;
            }
            decoder.set_timestamp(Some(number));
            // Without what comes before, there can be errors.
            let _ = decoder.decode_nal(unit);
        }
        decoder.flush();
        std::iter::from_fn(move || decoder.next_frame())
    };
    let intact: Vec<_> = decode(0, None).map(|f| (f.timestamp(), raw(&f))).collect();
    let check = |frame: &Frame, start: i64| {
        let expected = intact.iter().find(|(time, _)| *time == frame.timestamp());
        let time = frame.timestamp();
        assert!(
            expected.unwrap().1 == raw(frame),
            "{case}: {start}, {time:?}"
        );
    };
    let mut recovery_points = 0;
    for start in 1..=count {
        let frames: Vec<_> = decode(start, None).collect();
        let first = frames.iter().position(|frame| !frame.is_damaged());
        let clean = frames.iter().filter(|frame| !frame.is_damaged());
        clean.for_each(|frame| check(frame, start));
        let lost = start + 1 + start % 5;
        let clean = decode(start, Some(lost)).filter(|frame| !frame.is_damaged());
        clean.for_each(|frame| check(&frame, start));

        let mut of_picture = units.iter().filter(|unit| unit.0 == start);
        if of_picture.any(|(_, unit)| unit.starts_with(&[6, 6])) {
            let Some(first) = first else {
                assert!(start + 30 > count, "{case}: {start} does not recover");
                continue;
            };
            recovery_points += 1;
            // Once it is clean it stays so.
            assert!(
                frames[first..].iter().all(|f| !f.is_damaged()),
                "{case}: {start}"
            );
        }
    }
    recovery_points
}
