//! Matroska (RFC 9559), which is made of EBML elements (RFC 8794).

use std::io::{Read, Seek};
use std::sync::Arc;
use std::time::Duration;

use super::{Config, Error, Fields, Packet, Result, Source};

/// Matroska files start with the ID of the EBML header.
pub(super) const MAGIC: [u8; 4] = [0x1a, 0x45, 0xdf, 0xa3];

/// Element IDs, with their length marker.
mod id {
    pub const SEGMENT: u32 = 0x1853_8067;
    pub const SEEK_HEAD: u32 = 0x114d_9b74;
    pub const SEEK: u32 = 0x4dbb;
    pub const SEEK_ID: u32 = 0x53ab;
    pub const SEEK_POSITION: u32 = 0x53ac;
    pub const INFO: u32 = 0x1549_a966;
    pub const TIMESTAMP_SCALE: u32 = 0x2a_d7b1;
    pub const DURATION: u32 = 0x4489;
    pub const TRACKS: u32 = 0x1654_ae6b;
    pub const TRACK_ENTRY: u32 = 0xae;
    pub const TRACK_NUMBER: u32 = 0xd7;
    pub const TRACK_TYPE: u32 = 0x83;
    pub const CODEC_ID: u32 = 0x86;
    pub const CODEC_PRIVATE: u32 = 0x63a2;
    pub const CONTENT_ENCODINGS: u32 = 0x6d80;
    pub const CONTENT_ENCODING: u32 = 0x6240;
    pub const CONTENT_ENCODING_SCOPE: u32 = 0x5032;
    pub const CONTENT_ENCODING_TYPE: u32 = 0x5033;
    pub const CONTENT_COMPRESSION: u32 = 0x5034;
    pub const CONTENT_COMP_ALGO: u32 = 0x4254;
    pub const CONTENT_COMP_SETTINGS: u32 = 0x4255;
    pub const CUES: u32 = 0x1c53_bb6b;
    pub const CUE_POINT: u32 = 0xbb;
    pub const CUE_TIME: u32 = 0xb3;
    pub const CUE_TRACK_POSITIONS: u32 = 0xb7;
    pub const CUE_TRACK: u32 = 0xf7;
    pub const CUE_CLUSTER_POSITION: u32 = 0xf1;
    pub const CLUSTER: u32 = 0x1f43_b675;
    pub const TIMESTAMP: u32 = 0xe7;
    pub const SIMPLE_BLOCK: u32 = 0xa3;
    pub const BLOCK_GROUP: u32 = 0xa0;
    pub const BLOCK: u32 = 0xa1;
    pub const REFERENCE_BLOCK: u32 = 0xfb;
}

pub(super) struct Mkv<R> {
    source: Source<R>,
    track: Track,
    /// Nanoseconds per unit of time.
    scale: u64,
    duration: Option<Duration>,
    /// Start of the contents of the segment, from which positions count.
    segment: u64,
    /// Where to look for `Cues`.
    cues_position: Option<u64>,
    /// Loaded when they are needed first.
    cues: Option<Vec<Cue>>,
    first_cluster: u64,
    /// The next element to read.
    position: u64,
    /// The cluster it is in, and the time that its blocks count from.
    cluster: u64,
    cluster_time: i64,
    /// After seeking: skip blocks up to a key frame at this time or later.
    wait_for: Option<i64>,
    /// Whether something was wrong, so that the next cluster has to be found.
    is_lost: bool,
}

struct Track {
    number: u64,
    config: Arc<Config>,
    /// Bytes that were removed from the start of every block.
    stripped: Vec<u8>,
}

/// The place of a key frame. Times are in units of the segment.
#[derive(Clone, Copy)]
struct Cue {
    time: i64,
    cluster: u64,
}

/// The header of an element.
struct Element {
    id: u32,
    start: u64,
    /// `None` for an unknown size.
    size: Option<u64>,
}

/// A frame of the track.
struct Block {
    time: i64,
    is_key: bool,
    /// Where its data is in the file.
    start: u64,
    end: u64,
}

/// Takes a number of variable size (RFC 8794, section 4). Returns it with its
/// length marker, and its length in bytes.
fn variable_size(fields: &mut Fields) -> Result<(u64, u32)> {
    let first = fields.u8()?;
    let length = first.leading_zeros() + 1;
    if length > 8 {
        return Err(Error::Invalid("element header"));
    }
    let rest = fields.take(length as usize - 1)?;
    let value = rest
        .iter()
        .fold(first.into(), |n, &b| n << 8 | u64::from(b));
    Ok((value, length))
}

/// Takes a number without its length marker. `None` if all bits are set, which
/// stands for an unknown size.
fn number(fields: &mut Fields) -> Result<Option<u64>> {
    let (value, length) = variable_size(fields)?;
    let mask = (1 << (7 * length)) - 1;
    Ok(Some(value & mask).filter(|&value| value != mask))
}

fn element_header(fields: &mut Fields) -> Result<(u32, Option<u64>)> {
    let (id, length) = variable_size(fields)?;
    if length > 4 {
        return Err(Error::Invalid("element header"));
    }
    Ok((id as u32, number(fields)?))
}

/// Iterates over the elements in the contents of another one. Stops at the
/// first with an impossible size.
fn elements(data: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    let mut rest = Fields(data);
    std::iter::from_fn(move || {
        let (id, size) = element_header(&mut rest).ok()?;
        let size = usize::try_from(size?).ok()?;
        Some((id, rest.take(size).ok()?))
    })
}

fn find(data: &[u8], wanted: u32) -> Option<&[u8]> {
    elements(data).find(|(id, _)| *id == wanted).map(|e| e.1)
}

fn unsigned(data: &[u8]) -> u64 {
    data.iter().fold(0, |n, &byte| n << 8 | u64::from(byte))
}

fn find_unsigned(data: &[u8], wanted: u32) -> Option<u64> {
    find(data, wanted).map(unsigned)
}

fn float(data: &[u8]) -> Option<f64> {
    match data.len() {
        4 => Some(f32::from_be_bytes(data.try_into().ok()?).into()),
        8 => Some(f64::from_be_bytes(data.try_into().ok()?)),
        _ => None,
    }
}

impl<R: Read + Seek> Mkv<R> {
    pub fn open(mut source: Source<R>) -> Result<Mkv<R>> {
        let mut position = 0;
        let mut segment = 0;
        let mut track = None;
        let mut scale = 1_000_000;
        let mut duration = None;
        let mut cues_position = None;
        let mut cues = None;
        loop {
            let element = match element_at(&mut source, position) {
                // There may be a header and nothing else.
                Err(Error::UnexpectedEnd) => return Err(Error::NoVideo),
                element => element?,
            };
            match element.id {
                id::SEGMENT => {
                    segment = element.start;
                    position = segment;
                    continue;
                }
                id::CLUSTER => break,
                id::SEEK_HEAD => {
                    let data = element.contents(&mut source)?;
                    let seeks = elements(&data).filter(|(id, _)| *id == id::SEEK);
                    let mut to_cues = seeks
                        .filter(|(_, s)| find_unsigned(s, id::SEEK_ID) == Some(id::CUES.into()));
                    let found = to_cues.find_map(|(_, s)| find_unsigned(s, id::SEEK_POSITION));
                    if let Some(found) = found {
                        cues_position = segment.checked_add(found);
                    }
                }
                id::INFO => {
                    let data = element.contents(&mut source)?;
                    if let Some(value) = find_unsigned(&data, id::TIMESTAMP_SCALE) {
                        scale = value;
                    }
                    duration = find(&data, id::DURATION).and_then(float);
                }
                id::TRACKS => {
                    track = Some(Track::find(&element.contents(&mut source)?)?);
                }
                id::CUES => cues = Some(element.contents(&mut source)?),
                _ => {}
            }
            position = element.end(&source)?;
        }
        let track = track.ok_or(Error::NoVideo)?;
        let cues = cues.map(|cues| read_cues(&cues, track.number, segment));
        let seconds = duration.map(|duration| duration * scale as f64 / 1e9);
        Ok(Mkv {
            source,
            track,
            scale,
            duration: seconds.and_then(|s| Duration::try_from_secs_f64(s).ok()),
            segment,
            cues_position,
            cues,
            first_cluster: position,
            position,
            cluster: position,
            cluster_time: 0,
            wait_for: None,
            is_lost: false,
        })
    }

    pub fn duration(&self) -> Option<Duration> {
        self.duration
    }

    pub fn next_packet(&mut self) -> Result<Option<(Packet, Arc<Config>)>> {
        if self.is_lost && !self.find_cluster()? {
            return Ok(None);
        }
        self.is_lost = true;
        let block = loop {
            let Some(block) = self.next_block()? else {
                return Ok(None);
            };
            match self.wait_for {
                Some(time) if !block.is_key || block.time < time => {}
                _ => break block,
            }
        };
        self.wait_for = None;
        // An element with a wrong size is skipped like any other.
        self.is_lost = false;
        let mut data = self.track.stripped.clone();
        data.extend(self.source.bytes_at(block.start, block.end - block.start)?);
        let time = self.nanoseconds(block.time);
        let config = self.track.config.clone();
        Ok(Some(Packet::new(time, block.is_key, data, config)))
    }

    fn nanoseconds(&self, time: i64) -> i64 {
        let time = i128::from(time) * i128::from(self.scale);
        time.clamp(i64::MIN.into(), i64::MAX.into()) as i64
    }

    /// Goes to the next cluster from the current position on. Returns whether
    /// there is one.
    fn find_cluster(&mut self) -> Result<bool> {
        let wanted = id::CLUSTER.to_be_bytes();
        let mut buffer = [0; 4096];
        let mut position = self.position;
        while position + 4 <= self.source.length {
            let count = (self.source.length - position).min(4096) as usize;
            let part = &mut buffer[..count];
            self.source.read_at(position, part)?;
            if let Some(at) = part.windows(4).position(|bytes| bytes == wanted) {
                self.position = position + at as u64;
                return Ok(true);
            }
            position += count as u64 - 3;
        }
        self.position = self.source.length;
        Ok(false)
    }

    /// Finds the next block of the track. Elements are read one after the
    /// other, whatever they are part of, because clusters may not say where
    /// they end.
    fn next_block(&mut self) -> Result<Option<Block>> {
        while self.position < self.source.length {
            let place = self.position;
            // If anything goes wrong, look for a cluster after this one.
            self.position += 1;
            let element = element_at(&mut self.source, place)?;
            self.position = element.start;
            match element.id {
                id::SEGMENT => continue,
                id::CLUSTER => {
                    self.cluster = place;
                    continue;
                }
                id::TIMESTAMP => {
                    let time = unsigned(&element.contents(&mut self.source)?);
                    self.cluster_time = time.try_into().map_err(|_| Error::Invalid("time"))?;
                }
                id::SIMPLE_BLOCK => {
                    let end = element.end(&self.source)?;
                    if let Some(block) = self.block(element.start, end, None)? {
                        self.position = end;
                        return Ok(Some(block));
                    }
                }
                id::BLOCK_GROUP => {
                    let end = element.end(&self.source)?;
                    if let Some(block) = self.block_group(element.start, end)? {
                        self.position = end;
                        return Ok(Some(block));
                    }
                }
                _ => {}
            }
            self.position = element.end(&self.source)?;
        }
        Ok(None)
    }

    fn block_group(&mut self, start: u64, end: u64) -> Result<Option<Block>> {
        let mut position = start;
        let mut place = None;
        let mut has_reference = false;
        while position < end {
            let element = element_at(&mut self.source, position)?;
            position = element.end(&self.source)?;
            match element.id {
                id::BLOCK => place = Some((element.start, position.min(end))),
                id::REFERENCE_BLOCK => has_reference = true,
                _ => {}
            }
        }
        match place {
            Some((start, end)) => self.block(start, end, Some(!has_reference)),
            None => Ok(None),
        }
    }

    /// Reads the header of a block. Only a `SimpleBlock` itself tells if it is
    /// a key frame. Returns `None` for blocks of other tracks.
    fn block(&mut self, start: u64, end: u64, is_key: Option<bool>) -> Result<Option<Block>> {
        let mut header = [0; 11];
        let size = end.saturating_sub(start).min(header.len() as u64) as usize;
        self.source.read_at(start, &mut header[..size])?;
        let mut fields = Fields(&header[..size]);
        if number(&mut fields)? != Some(self.track.number) {
            return Ok(None);
        }
        let time = fields.u16()? as i16;
        let flags = fields.u8()?;
        if flags & 0b110 != 0 {
            return Err(Error::Unsupported("several pictures in one block"));
        }
        Ok(Some(Block {
            time: self.cluster_time.saturating_add(time.into()),
            is_key: is_key.unwrap_or(flags & 0x80 != 0),
            start: start + (size - fields.0.len()) as u64,
            end,
        }))
    }

    pub fn seek(&mut self, time: i64) -> Result<()> {
        if self.cues.is_none() {
            self.cues = Some(self.load_cues());
        }
        let is_before = |cue: &Cue| self.nanoseconds(cue.time) <= time;
        let cues = self.cues.iter().flatten().copied();
        let cue = match cues.filter(is_before).max_by_key(|cue| cue.time) {
            Some(cue) => Some(cue),
            // There may be key frames before the first cue.
            None => self.scan(time),
        };
        self.is_lost = false;
        self.position = cue.map_or(self.first_cluster, |cue| cue.cluster);
        self.wait_for = Some(cue.map_or(i64::MIN, |cue| cue.time));
        Ok(())
    }

    /// Reads the `Cues` that come after the clusters. Without them there is
    /// another way, so errors do not matter.
    fn load_cues(&mut self) -> Vec<Cue> {
        let load = |position: u64| {
            let element = element_at(&mut self.source, position).ok()?;
            let data = element.contents(&mut self.source).ok()?;
            (element.id == id::CUES).then(|| read_cues(&data, self.track.number, self.segment))
        };
        self.cues_position.and_then(load).unwrap_or_default()
    }

    /// Looks for the last key frame at or before a time in all clusters. A
    /// damaged file is good up to where it is damaged.
    fn scan(&mut self, time: i64) -> Option<Cue> {
        let mut found = None;
        self.position = self.first_cluster;
        while let Ok(Some(block)) = self.next_block() {
            if !block.is_key {
                continue;
            }
            if self.nanoseconds(block.time) > time {
                break;
            }
            found = Some(Cue {
                time: block.time,
                cluster: self.cluster,
            });
        }
        found
    }
}

fn element_at<R: Read + Seek>(source: &mut Source<R>, position: u64) -> Result<Element> {
    let mut header = [0; 12];
    let left = source.length.saturating_sub(position);
    let count = left.min(header.len() as u64) as usize;
    let header = &mut header[..count];
    source.read_at(position, header)?;
    let mut fields = Fields(header);
    let (id, size) = element_header(&mut fields)?;
    Ok(Element {
        id,
        start: position + (count - fields.0.len()) as u64,
        size,
    })
}

impl Element {
    /// Where the element ends, which has to be inside the file.
    fn end<R>(&self, source: &Source<R>) -> Result<u64> {
        let size = self.size.ok_or(Error::Invalid("element of unknown size"))?;
        let end = self.start.checked_add(size);
        end.filter(|&end| end <= source.length)
            .ok_or(Error::UnexpectedEnd)
    }

    fn contents<R: Read + Seek>(&self, source: &mut Source<R>) -> Result<Vec<u8>> {
        let end = self.end(source)?;
        source.bytes_at(self.start, end - self.start)
    }
}

impl Track {
    /// Finds the first H.264 track in `Tracks`.
    fn find(tracks: &[u8]) -> Result<Track> {
        const VIDEO: u64 = 1;
        for (_, entry) in elements(tracks).filter(|(id, _)| *id == id::TRACK_ENTRY) {
            // Strings can end in zeros.
            let codec = find(entry, id::CODEC_ID).unwrap_or(&[]);
            let codec = codec.split(|&byte| byte == 0).next();
            if find_unsigned(entry, id::TRACK_TYPE) == Some(VIDEO)
                && codec == Some(b"V_MPEG4/ISO/AVC")
            {
                let config = find(entry, id::CODEC_PRIVATE);
                let config = config.ok_or(Error::Invalid("missing H.264 configuration"))?;
                let number = find_unsigned(entry, id::TRACK_NUMBER);
                return Ok(Track {
                    number: number.ok_or(Error::Invalid("missing track number"))?,
                    config: Arc::new(Config::parse(config)?),
                    stripped: stripped_header(entry)?,
                });
            }
        }
        Err(Error::NoVideo)
    }
}

/// Reads `ContentEncodings`. The only one supported is header stripping, which
/// leaves out bytes that all blocks start with.
fn stripped_header(track_entry: &[u8]) -> Result<Vec<u8>> {
    const HEADER_STRIPPING: u64 = 3;
    let encodings = find(track_entry, id::CONTENT_ENCODINGS).unwrap_or(&[]);
    let mut stripped = Vec::new();
    for (_, encoding) in elements(encodings).filter(|(id, _)| *id == id::CONTENT_ENCODING) {
        if find_unsigned(encoding, id::CONTENT_ENCODING_TYPE).unwrap_or(0) != 0 {
            return Err(Error::Unsupported("encrypted video"));
        }
        if find_unsigned(encoding, id::CONTENT_ENCODING_SCOPE).unwrap_or(1) & 1 == 0 {
            // Not for blocks.
            continue;
        }
        let compression = find(encoding, id::CONTENT_COMPRESSION).unwrap_or(&[]);
        if find_unsigned(compression, id::CONTENT_COMP_ALGO) != Some(HEADER_STRIPPING) {
            return Err(Error::Unsupported("compressed blocks"));
        }
        let settings = find(compression, id::CONTENT_COMP_SETTINGS).unwrap_or(&[]);
        // The last encoding is the first to be undone.
        stripped.splice(..0, settings.iter().copied());
    }
    Ok(stripped)
}

/// Reads the contents of `Cues` for one track.
fn read_cues(cues: &[u8], track: u64, segment: u64) -> Vec<Cue> {
    let cue = |point: &[u8]| {
        let positions = elements(point).filter(|(id, _)| *id == id::CUE_TRACK_POSITIONS);
        let mut ours = positions.filter(|(_, p)| find_unsigned(p, id::CUE_TRACK) == Some(track));
        let cluster = find_unsigned(ours.next()?.1, id::CUE_CLUSTER_POSITION)?;
        Some(Cue {
            time: i64::try_from(find_unsigned(point, id::CUE_TIME)?).ok()?,
            cluster: segment.checked_add(cluster)?,
        })
    };
    let points = elements(cues).filter(|(id, _)| *id == id::CUE_POINT);
    points.filter_map(|(_, point)| cue(point)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        let parse = |data: &[u8]| number(&mut Fields(data));
        assert_eq!(parse(&[0x81]).unwrap(), Some(1));
        assert_eq!(parse(&[0x40, 0x02]).unwrap(), Some(2));
        assert_eq!(parse(&[0xff]).unwrap(), None);
        assert_eq!(parse(&[1, 0, 0, 0, 0, 0, 0, 9]).unwrap(), Some(9));
        assert_eq!(
            parse(&[1, 255, 255, 255, 255, 255, 255, 255]).unwrap(),
            None
        );
        assert!(parse(&[0, 1]).is_err());
        assert!(parse(&[0x40]).is_err());
    }

    #[test]
    fn stripped_headers() {
        // Nested elements, each with an ID of two bytes and a size of one.
        let element = |id: u32, contents: &[u8]| {
            let mut out = (id as u16).to_be_bytes().to_vec();
            out.push(0x80 | contents.len() as u8);
            out.extend(contents);
            out
        };
        let entry = |algorithm: u8| {
            let mut compression = element(id::CONTENT_COMP_ALGO, &[algorithm]);
            compression.extend(element(id::CONTENT_COMP_SETTINGS, &[0, 0, 1]));
            let encoding = element(id::CONTENT_COMPRESSION, &compression);
            let encodings = element(id::CONTENT_ENCODING, &encoding);
            element(id::CONTENT_ENCODINGS, &encodings)
        };
        assert_eq!(stripped_header(&entry(3)).unwrap(), [0, 0, 1]);
        assert!(stripped_header(&entry(0)).is_err());
        assert!(stripped_header(&[]).unwrap().is_empty());
    }
}
