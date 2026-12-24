//! MP4 and MOV: the ISO base media file format (ISO/IEC 14496-12) with AVC
//! tracks (14496-15).

use std::io::{Read, Seek};
use std::sync::Arc;
use std::time::Duration;

use super::{Config, Error, Fields, Packet, Result, Source};

/// The most pictures in a video, which is three days with 60 per second. This
/// limits the memory that a damaged file can take up.
const MAX_SAMPLES: u64 = 1 << 24;

pub(super) struct Mp4<R> {
    source: Source<R>,
    track: Track,
    /// Index of the next sample.
    next: usize,
}

/// A coded picture. The specification calls it a sample.
#[derive(Clone, Copy)]
struct Sample {
    offset: u64,
    size: u32,
    /// Presentation time and duration in units of the track.
    time: i64,
    duration: u32,
    is_key: bool,
    /// Index of its sample description.
    description: u32,
}

struct Track {
    id: u32,
    /// Units per second for times.
    timescale: u32,
    /// Added to presentation times, in the same units.
    shift: i64,
    /// For each sample description, `None` if it is not H.264.
    configs: Vec<Option<Arc<Config>>>,
    samples: Vec<Sample>,
    /// The most there can be.
    max_samples: usize,
    /// Decoding time after the last sample.
    end: i64,
}

/// `trex`: what the samples in fragments are like unless they say otherwise.
#[derive(Clone, Copy, Default)]
struct Defaults {
    /// From 1.
    description: u32,
    duration: u32,
    size: u32,
    flags: u32,
}

/// Whether a file that starts with a box of this type is likely an MP4 file.
pub(super) fn is_box_type(kind: &[u8]) -> bool {
    const TYPES: [&[u8]; 9] = [
        b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"styp", b"moof", b"pnot",
    ];
    TYPES.contains(&kind)
}

type BoxType = [u8; 4];

/// Iterates over the boxes in the contents of another one. Stops at the first
/// with an impossible size.
fn boxes(data: &[u8]) -> impl Iterator<Item = (BoxType, Fields<'_>)> {
    let mut rest = Fields(data);
    std::iter::from_fn(move || {
        let whole = rest.0.len();
        let size = rest.u32().ok()?;
        let kind = rest.array().ok()?;
        let size = match size {
            0 => whole,
            1 => usize::try_from(rest.u64().ok()?).ok()?,
            size => size as usize,
        };
        let header = whole - rest.0.len();
        let contents = rest.take(size.checked_sub(header)?).ok()?;
        Some((kind, Fields(contents)))
    })
}

fn find<'a>(data: Fields<'a>, path: &[&BoxType]) -> Option<Fields<'a>> {
    path.iter().try_fold(data, |data, wanted| {
        let mut boxes = boxes(data.0);
        boxes.find(|(kind, _)| kind == *wanted).map(|b| b.1)
    })
}

/// Takes the version and the flags of a "full" box.
fn version(fields: &mut Fields) -> Result<(u8, u32)> {
    let value = fields.u32()?;
    Ok(((value >> 24) as u8, value & 0xff_ffff))
}

/// Takes a time that has 64 bits in version 1 of a box.
fn time(fields: &mut Fields, version: u8) -> Result<u64> {
    match version {
        1 => fields.u64(),
        _ => fields.u32().map(u64::from),
    }
}

impl<R: Read + Seek> Mp4<R> {
    pub fn open(mut source: Source<R>) -> Result<Mp4<R>> {
        // Each takes up some bytes, in the file or at least in its header.
        let max_samples = (source.length / 2).min(MAX_SAMPLES) as usize;
        let mut track = None;
        let mut defaults = Defaults::default();
        // Fragments can only come after the header.
        let mut position = 0;
        while let Ok((kind, start, end)) = top_level_box(&mut source, position) {
            match &kind {
                b"moov" if track.is_none() => {
                    let data = source.bytes_at(start, end - start)?;
                    let found = Track::find(&data, max_samples)?;
                    defaults = Defaults::find(&data, found.id);
                    track = Some(found);
                }
                b"moof" => {
                    if let Some(track) = &mut track {
                        // A damaged fragment does not make the others useless.
                        if let Ok(data) = source.bytes_at(start, end - start) {
                            let _ = track.add_fragment(&data, position, defaults);
                        }
                    }
                }
                _ => {}
            }
            position = end;
        }
        let track = track.ok_or(Error::Invalid("there is no `moov` box"))?;
        Ok(Mp4 {
            source,
            track,
            next: 0,
        })
    }

    pub fn duration(&self) -> Option<Duration> {
        let end = |sample: &Sample| sample.time.saturating_add(sample.duration.into());
        let end = self.track.samples.iter().map(end).max()?;
        let time = u64::try_from(self.track.nanoseconds(end)).ok()?;
        Some(Duration::from_nanos(time))
    }

    pub fn next_packet(&mut self) -> Result<Option<(Packet, Arc<Config>)>> {
        loop {
            let Some(&sample) = self.track.samples.get(self.next) else {
                return Ok(None);
            };
            self.next += 1;
            let config = self.track.configs.get(sample.description as usize);
            let Some(Some(config)) = config else {
                continue;
            };
            let data = self.source.bytes_at(sample.offset, sample.size.into())?;
            let time = self.track.nanoseconds(sample.time);
            let packet = Packet::new(time, sample.is_key, data, config.clone());
            return Ok(Some(packet));
        }
    }

    pub fn seek(&mut self, time: i64) {
        let track = &self.track;
        let keys = || (0..track.samples.len()).filter(|&i| track.samples[i].is_key);
        let is_before = |i: &usize| track.nanoseconds(track.samples[*i].time) <= time;
        let before = keys().filter(is_before);
        // Decoding order is not always the order of times.
        let latest = before.max_by_key(|&i| track.samples[i].time);
        self.next = latest.or_else(|| keys().next()).unwrap_or(0);
    }
}

/// Type, start of the contents and end of the box at a position in the file.
fn top_level_box<R: Read + Seek>(
    source: &mut Source<R>,
    position: u64,
) -> Result<(BoxType, u64, u64)> {
    let mut header = [0; 8];
    source.read_at(position, &mut header)?;
    let mut fields = Fields(&header);
    let (size, kind) = (fields.u32()?, fields.array()?);
    let mut start = position + 8;
    let size = match size {
        0 => source.length - position,
        1 => {
            let mut size = [0; 8];
            source.read_at(start, &mut size)?;
            start += 8;
            u64::from_be_bytes(size)
        }
        size => size.into(),
    };
    let end = position.checked_add(size).filter(|&end| end >= start);
    let end = end.ok_or(Error::Invalid("box size"))?;
    Ok((kind, start, end))
}

impl Defaults {
    fn find(moov: &[u8], track: u32) -> Defaults {
        let mvex = find(Fields(moov), &[b"mvex"]).unwrap_or(Fields(&[]));
        let mut all = boxes(mvex.0).filter(|(kind, _)| kind == b"trex");
        let parse = |mut trex: Fields| -> Result<(u32, Defaults)> {
            version(&mut trex)?;
            let id = trex.u32()?;
            let defaults = Defaults {
                description: trex.u32()?,
                duration: trex.u32()?,
                size: trex.u32()?,
                flags: trex.u32()?,
            };
            Ok((id, defaults))
        };
        let found = all.find_map(|(_, trex)| parse(trex).ok().filter(|(id, _)| *id == track));
        let unknown = Defaults {
            description: 1,
            ..Defaults::default()
        };
        found.map_or(unknown, |(_, defaults)| defaults)
    }
}

/// Whether the flags of a sample say that decoding can start there.
fn is_key(flags: u32) -> bool {
    const IS_NON_SYNC_SAMPLE: u32 = 0x1_0000;
    flags & IS_NON_SYNC_SAMPLE == 0
}

impl Track {
    /// Finds the first H.264 track in a `moov` box.
    fn find(moov: &[u8], max_samples: usize) -> Result<Track> {
        let movie_timescale = find(Fields(moov), &[b"mvhd"]).and_then(|mut mvhd| {
            let (version, _) = version(&mut mvhd).ok()?;
            time(&mut mvhd, version).ok()?;
            time(&mut mvhd, version).ok()?;
            mvhd.u32().ok()
        });
        let mut problem = Error::NoVideo;
        for (_, trak) in boxes(moov).filter(|(kind, _)| kind == b"trak") {
            match Track::parse(trak, movie_timescale.unwrap_or(0), max_samples) {
                Ok(Some(track)) => return Ok(track),
                Ok(None) => {}
                Err(error) => problem = error,
            }
        }
        Err(problem)
    }

    /// `None` if it is not an H.264 track.
    fn parse(trak: Fields, movie_timescale: u32, max_samples: usize) -> Result<Option<Track>> {
        let need = |path: &[&BoxType]| find(trak, path).ok_or(Error::Invalid("missing box"));
        let mut handler = need(&[b"mdia", b"hdlr"])?;
        handler.take(8)?;
        if handler.take(4)? != b"vide" {
            return Ok(None);
        }
        let table = need(&[b"mdia", b"minf", b"stbl"])?;
        let configs = sample_descriptions(find(table, &[b"stsd"]).ok_or(Error::NoVideo)?)?;
        if configs.iter().all(Option::is_none) {
            return Ok(None);
        }

        let mut tkhd = need(&[b"tkhd"])?;
        let (tkhd_version, _) = version(&mut tkhd)?;
        time(&mut tkhd, tkhd_version)?;
        time(&mut tkhd, tkhd_version)?;
        let id = tkhd.u32()?;
        let mut mdhd = need(&[b"mdia", b"mdhd"])?;
        let (mdhd_version, _) = version(&mut mdhd)?;
        time(&mut mdhd, mdhd_version)?;
        time(&mut mdhd, mdhd_version)?;
        let timescale = mdhd.u32()?;
        if timescale == 0 {
            return Err(Error::Invalid("timescale"));
        }
        let shift = match find(trak, &[b"edts", b"elst"]) {
            Some(edits) => edit_shift(edits, timescale, movie_timescale)?,
            None => 0,
        };
        let mut track = Track {
            id,
            timescale,
            shift,
            configs,
            samples: Vec::new(),
            max_samples,
            end: 0,
        };
        track.add_samples(table)?;
        Ok(Some(track))
    }

    /// Reads the sample table, `stbl`. It is empty in fragmented files.
    fn add_samples(&mut self, table: Fields) -> Result<()> {
        let mut sizes = SampleSizes::new(table)?;
        let mut durations = Runs::new(find(table, &[b"stts"]))?;
        let mut offsets = Runs::new(find(table, &[b"ctts"]))?;
        let mut keys = match find(table, &[b"stss"]) {
            Some(mut stss) => {
                version(&mut stss)?;
                stss.u32()?;
                Some(stss)
            }
            None => None,
        };
        let mut next_key = keys.as_mut().and_then(|keys| keys.u32().ok());

        let (mut chunks, has_long_offsets) = match find(table, &[b"stco"]) {
            Some(stco) => (stco, false),
            None => match find(table, &[b"co64"]) {
                Some(co64) => (co64, true),
                None => return Ok(()),
            },
        };
        version(&mut chunks)?;
        let chunk_count = chunks.u32()?;
        // Each entry goes from its first chunk to that of the next one.
        let mut runs = find(table, &[b"stsc"]).ok_or(Error::Invalid("missing box"))?;
        version(&mut runs)?;
        runs.u32()?;
        let next_run =
            |runs: &mut Fields| -> Result<[u32; 3]> { Ok([runs.u32()?, runs.u32()?, runs.u32()?]) };
        let Ok(mut run) = next_run(&mut runs) else {
            return Ok(());
        };
        let mut following = next_run(&mut runs).ok();
        for chunk in 1..=chunk_count {
            if let Some(next) = following.filter(|next| next[0] <= chunk) {
                run = next;
                following = next_run(&mut runs).ok();
            }
            let Ok(mut offset) = (match has_long_offsets {
                true => chunks.u64(),
                false => chunks.u32().map(u64::from),
            }) else {
                break;
            };
            let [_, count, description] = run;
            for _ in 0..count {
                let Some(size) = sizes.next() else {
                    return Ok(());
                };
                let number = self.samples.len() as u32 + 1;
                let is_key = match &mut keys {
                    None => true,
                    Some(keys) => {
                        while next_key.is_some_and(|key| key < number) {
                            next_key = keys.u32().ok();
                        }
                        next_key == Some(number)
                    }
                };
                let duration = durations.next().unwrap_or(0);
                // Negative values are only allowed in version 1, but occur in
                // version 0 too.
                let time_offset = offsets.next().unwrap_or(0) as i32;
                self.add(Sample {
                    offset,
                    size,
                    time: self.end.saturating_add(time_offset.into()),
                    duration,
                    is_key,
                    description: description.wrapping_sub(1),
                })?;
                offset = offset.saturating_add(size.into());
            }
        }
        Ok(())
    }

    fn add(&mut self, sample: Sample) -> Result<()> {
        if self.samples.len() == self.max_samples {
            return Err(Error::Invalid("number of pictures"));
        }
        self.samples.push(sample);
        self.end = self.end.saturating_add(sample.duration.into());
        Ok(())
    }

    /// Adds the samples of a `moof` box, which starts at `position`.
    fn add_fragment(&mut self, moof: &[u8], position: u64, defaults: Defaults) -> Result<()> {
        // Where data goes on that does not say where it is.
        let mut data_end = position;
        for (_, traf) in boxes(moof).filter(|(kind, _)| kind == b"traf") {
            let mut tfhd = find(traf, &[b"tfhd"]).ok_or(Error::Invalid("missing box"))?;
            let (_, flags) = version(&mut tfhd)?;
            let id = tfhd.u32()?;
            let base = match flags & 1 != 0 {
                true => tfhd.u64()?,
                // `default-base-is-moof`.
                false if flags & 0x2_0000 != 0 => position,
                false => data_end,
            };
            let mut field = |flag: u32, default: u32| match flags & flag != 0 {
                true => tfhd.u32(),
                false => Ok(default),
            };
            let defaults = Defaults {
                description: field(2, defaults.description)?,
                duration: field(8, defaults.duration)?,
                size: field(0x10, defaults.size)?,
                flags: field(0x20, defaults.flags)?,
            };
            if id == self.id {
                if let Some(mut tfdt) = find(traf, &[b"tfdt"]) {
                    let (version, _) = version(&mut tfdt)?;
                    let start = time(&mut tfdt, version)?;
                    self.end = i64::try_from(start).map_err(|_| Error::Invalid("time"))?;
                }
            }
            data_end = base;
            for (_, trun) in boxes(traf.0).filter(|(kind, _)| kind == b"trun") {
                self.add_run(trun, id == self.id, base, &mut data_end, defaults)?;
            }
        }
        Ok(())
    }

    /// Reads a `trun` box. The samples of other tracks only count for
    /// `data_end`.
    fn add_run(
        &mut self,
        mut trun: Fields,
        is_ours: bool,
        base: u64,
        data_end: &mut u64,
        defaults: Defaults,
    ) -> Result<()> {
        let (_, flags) = version(&mut trun)?;
        let count = trun.u32()?;
        if flags & 1 != 0 {
            let offset = trun.u32()? as i32;
            *data_end = base.saturating_add_signed(offset.into());
        }
        let mut first_flags = match flags & 4 != 0 {
            true => Some(trun.u32()?),
            false => None,
        };
        for _ in 0..count {
            let mut field = |flag: u32, default: u32| match flags & flag != 0 {
                true => trun.u32(),
                false => Ok(default),
            };
            let duration = field(0x100, defaults.duration)?;
            let size = field(0x200, defaults.size)?;
            let own_flags = field(0x400, defaults.flags)?;
            let time_offset = field(0x800, 0)? as i32;
            let sample = Sample {
                offset: *data_end,
                size,
                time: self.end.saturating_add(time_offset.into()),
                duration,
                is_key: is_key(first_flags.take().unwrap_or(own_flags)),
                description: defaults.description.wrapping_sub(1),
            };
            *data_end = data_end.saturating_add(size.into());
            if is_ours {
                self.add(sample)?;
            } else if flags & 0xf00 == 0 {
                // All are alike.
                let rest = u64::from(size) * u64::from(count - 1);
                *data_end = data_end.saturating_add(rest);
                break;
            }
        }
        Ok(())
    }

    fn nanoseconds(&self, time: i64) -> i64 {
        let time = i128::from(time) + i128::from(self.shift);
        let time = time * 1_000_000_000 / i128::from(self.timescale);
        time.clamp(i64::MIN.into(), i64::MAX.into()) as i64
    }
}

/// Reads `stsd`.
fn sample_descriptions(mut stsd: Fields) -> Result<Vec<Option<Arc<Config>>>> {
    version(&mut stsd)?;
    stsd.u32()?;
    let mut configs = Vec::new();
    for (kind, mut entry) in boxes(stsd.0) {
        configs.push(match &kind {
            b"avc1" | b"avc3" => {
                // The fields of `VisualSampleEntry`.
                entry.take(78)?;
                let config = find(entry, &[b"avcC"]);
                let config = config.ok_or(Error::Invalid("missing H.264 configuration"))?;
                Some(Arc::new(Config::parse(config.0)?))
            }
            b"encv" => return Err(Error::Unsupported("encrypted video")),
            _ => None,
        });
    }
    Ok(configs)
}

/// How far an edit list moves the video, in units of the track. Of the parts
/// of the video that it puts together, only the start of the first one counts.
fn edit_shift(mut edits: Fields, timescale: u32, movie_timescale: u32) -> Result<i64> {
    let (version, _) = version(&mut edits)?;
    let count = edits.u32()?;
    let mut delay = 0u64;
    for _ in 0..count {
        let duration = time(&mut edits, version)?;
        let start = match version {
            1 => edits.u64()? as i64,
            _ => i64::from(edits.u32()? as i32),
        };
        edits.u32()?; // The speed.
        if start >= 0 {
            let delay = u128::from(delay) * u128::from(timescale);
            let delay = delay.checked_div(movie_timescale.into()).unwrap_or(0);
            return Ok(i64::try_from(delay).unwrap_or(0).saturating_sub(start));
        }
        // An empty edit, before the video starts.
        delay = delay.saturating_add(duration);
    }
    Ok(0)
}

/// Goes through `stts` or `ctts`: pairs of a count and a value.
struct Runs<'a> {
    rest: Fields<'a>,
    count: u32,
    value: u32,
}

impl<'a> Runs<'a> {
    /// Without a box there are no values.
    fn new(table: Option<Fields<'a>>) -> Result<Runs<'a>> {
        let mut rest = table.unwrap_or(Fields(&[0; 8]));
        version(&mut rest)?;
        rest.u32()?;
        Ok(Runs {
            rest,
            count: 0,
            value: 0,
        })
    }
}

impl Iterator for Runs<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        while self.count == 0 {
            self.count = self.rest.u32().ok()?;
            self.value = self.rest.u32().ok()?;
        }
        self.count -= 1;
        Some(self.value)
    }
}

/// Goes through `stsz` or `stz2`.
struct SampleSizes<'a> {
    rest: Fields<'a>,
    left: u32,
    /// The size of all samples, or 0.
    size: u32,
    /// Bits per entry: 4, 8, 16 or 32.
    bits: u8,
    /// The second entry of a byte, with 4 bits.
    half: Option<u32>,
}

impl<'a> SampleSizes<'a> {
    fn new(table: Fields<'a>) -> Result<SampleSizes<'a>> {
        let (mut rest, is_compact) = match find(table, &[b"stsz"]) {
            Some(stsz) => (stsz, false),
            None => {
                let stz2 = find(table, &[b"stz2"]);
                (stz2.ok_or(Error::Invalid("missing box"))?, true)
            }
        };
        version(&mut rest)?;
        let field = rest.u32()?;
        let left = rest.u32()?;
        let (size, bits) = match is_compact {
            true => (0, field as u8),
            false => (field, 32),
        };
        Ok(SampleSizes {
            rest,
            left,
            size,
            bits,
            half: None,
        })
    }
}

impl Iterator for SampleSizes<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        self.left = self.left.checked_sub(1)?;
        if self.size > 0 {
            return Some(self.size);
        }
        match self.bits {
            4 => match self.half.take() {
                Some(size) => Some(size),
                None => {
                    let byte = u32::from(self.rest.u8().ok()?);
                    self.half = Some(byte & 15);
                    Some(byte >> 4)
                }
            },
            8 => self.rest.u8().ok().map(u32::from),
            16 => self.rest.u16().ok().map(u32::from),
            32 => self.rest.u32().ok(),
            _ => None,
        }
    }
}
