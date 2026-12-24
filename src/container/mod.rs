//! Video files: finds H.264 video in MP4 (also MOV and fragmented MP4) and in
//! Matroska (MKV).
//!
//! ```no_run
//! use r264_tracer::{Decoder, container::VideoFile};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut file = VideoFile::open(std::fs::File::open("clip.mp4")?)?;
//! let mut decoder = Decoder::new();
//! while let Some(packet) = file.next_packet()? {
//!     if let Err(error) = decoder.decode_packet(&packet) {
//!         eprintln!("{error}");
//!     }
//!     while let Some(frame) = decoder.next_frame() {
//!         println!("{:?}", frame.timestamp());
//!     }
//! }
//! decoder.flush();
//! // Take the last frames with `next_frame()`.
//! # Ok(())
//! # }
//! ```

mod mkv;
mod mp4;

use std::fmt;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::sync::Arc;
use std::time::Duration;

/// Result alias for this module.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a file could not be read.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Reading failed.
    Io(io::Error),
    /// It is neither an MP4 nor a Matroska file.
    UnknownFormat,
    /// There is no H.264 video in it.
    NoVideo,
    /// The file is shorter than it should be.
    UnexpectedEnd,
    /// The file is damaged. The text names the part concerned.
    Invalid(&'static str),
    /// The file uses a feature that is not supported.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(error) => write!(f, "reading failed: {error}"),
            Error::UnknownFormat => f.write_str("neither an MP4 nor a Matroska file"),
            Error::NoVideo => f.write_str("no H.264 video in the file"),
            Error::UnexpectedEnd => f.write_str("unexpected end of the file"),
            Error::Invalid(what) => write!(f, "invalid file: {what}"),
            Error::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Error {
        match error.kind() {
            io::ErrorKind::UnexpectedEof => Error::UnexpectedEnd,
            _ => Error::Io(error),
        }
    }
}

/// The first H.264 video track of a file.
pub struct VideoFile<R> {
    format: Format<R>,
    /// The configuration that the packets so far were for.
    config: Option<Arc<Config>>,
}

enum Format<R> {
    Mp4(mp4::Mp4<R>),
    Mkv(mkv::Mkv<R>),
}

impl<R: Read + Seek> VideoFile<R> {
    /// Finds the video in a file. Reads are buffered.
    pub fn open(reader: R) -> Result<VideoFile<R>> {
        let mut source = Source::new(reader)?;
        let mut start = [0; 8];
        match source.read_at(0, &mut start) {
            Err(Error::UnexpectedEnd) => return Err(Error::UnknownFormat),
            result => result?,
        }
        let format = if start.starts_with(&mkv::MAGIC) {
            Format::Mkv(mkv::Mkv::open(source)?)
        } else if mp4::is_box_type(&start[4..]) {
            Format::Mp4(mp4::Mp4::open(source)?)
        } else {
            return Err(Error::UnknownFormat);
        };
        Ok(VideoFile {
            format,
            config: None,
        })
    }

    /// How long the video is, if the file tells.
    pub fn duration(&self) -> Option<Duration> {
        match &self.format {
            Format::Mp4(mp4) => mp4.duration(),
            Format::Mkv(mkv) => mkv.duration(),
        }
    }

    /// Reads the next picture in decoding order, or `None` at the end.
    ///
    /// After an error it is worth trying again, unless it is [`Error::Io`]:
    /// the damaged part is skipped.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        let packet = match &mut self.format {
            Format::Mp4(mp4) => mp4.next_packet()?,
            Format::Mkv(mkv) => mkv.next_packet()?,
        };
        let Some((mut packet, config)) = packet else {
            return Ok(None);
        };
        let is_known = |known: &Arc<Config>| Arc::ptr_eq(known, &config);
        if !self.config.as_ref().is_some_and(is_known) {
            packet.has_parameter_sets = true;
            self.config = Some(config);
        }
        Ok(Some(packet))
    }

    /// Goes to the last key frame at or before a time, or to the first one of
    /// the video. The next packet is that frame.
    ///
    /// Call [`Decoder::reset`](crate::Decoder::reset) before decoding it. Some
    /// frames after it may have an earlier time and need others from before
    /// the key frame, so skip all until the time you want.
    pub fn seek(&mut self, time: Duration) -> Result<()> {
        let time = i64::try_from(time.as_nanos()).unwrap_or(i64::MAX);
        match &mut self.format {
            Format::Mp4(mp4) => mp4.seek(time),
            Format::Mkv(mkv) => mkv.seek(time)?,
        }
        // Whatever comes next can start from nothing.
        self.config = None;
        Ok(())
    }
}

/// A coded picture from a file.
#[derive(Debug, Clone)]
pub struct Packet {
    time: i64,
    is_key: bool,
    data: Vec<u8>,
    config: Arc<Config>,
    has_parameter_sets: bool,
}

impl Packet {
    fn new(time: i64, is_key: bool, data: Vec<u8>, config: Arc<Config>) -> (Packet, Arc<Config>) {
        let packet = Packet {
            time,
            is_key,
            data,
            config: config.clone(),
            has_parameter_sets: false,
        };
        (packet, config)
    }

    /// When to show the picture, in nanoseconds from the start of the video.
    /// Pictures with a negative time are only there for others to refer to.
    pub fn time(&self) -> i64 {
        self.time
    }

    /// Whether decoding can start here.
    pub fn is_key(&self) -> bool {
        self.is_key
    }

    /// The NAL units, without start codes. Where they are new, this begins with
    /// the parameter sets from the header of the file.
    pub fn units(&self) -> impl Iterator<Item = &[u8]> {
        let sets = match self.has_parameter_sets {
            true => &self.config.parameter_sets[..],
            false => &[],
        };
        let units = Units {
            rest: &self.data,
            length_size: self.config.length_size,
        };
        sets.iter().map(|set| &set[..]).chain(units)
    }
}

/// Iterates over NAL units that come after their length.
struct Units<'a> {
    rest: &'a [u8],
    length_size: usize,
}

impl<'a> Iterator for Units<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        loop {
            let (length, rest) = self.rest.split_at_checked(self.length_size)?;
            let length = length.iter().fold(0, |n, &byte| n << 8 | usize::from(byte));
            // Damaged data may end early.
            let (unit, rest) = rest.split_at(length.min(rest.len()));
            self.rest = rest;
            if !unit.is_empty() {
                return Some(unit);
            }
        }
    }
}

/// `AVCDecoderConfigurationRecord` (ISO/IEC 14496-15), which both formats use.
#[derive(Debug)]
struct Config {
    /// Size in bytes of the length before each NAL unit.
    length_size: usize,
    /// Sequence and picture parameter sets.
    parameter_sets: Vec<Vec<u8>>,
}

impl Config {
    fn parse(data: &[u8]) -> Result<Config> {
        let mut fields = Fields(data);
        if fields.u8()? != 1 {
            return Err(Error::Invalid("H.264 configuration"));
        }
        fields.take(3)?; // Profile and level.
        let length_size = usize::from(fields.u8()? & 3) + 1;
        let mut parameter_sets = Vec::new();
        for mask in [0x1f, 0xff] {
            for _ in 0..fields.u8()? & mask {
                let length = fields.u16()?;
                parameter_sets.push(fields.take(length.into())?.to_vec());
            }
        }
        Ok(Config {
            length_size,
            parameter_sets,
        })
    }
}

/// Takes big-endian numbers from the start of a slice.
#[derive(Clone, Copy)]
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(count).ok_or(Error::UnexpectedEnd)?;
        self.0 = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (taken, rest) = self.0.split_first_chunk().ok_or(Error::UnexpectedEnd)?;
        self.0 = rest;
        Ok(*taken)
    }

    fn u8(&mut self) -> Result<u8> {
        self.array().map(u8::from_be_bytes)
    }

    fn u16(&mut self) -> Result<u16> {
        self.array().map(u16::from_be_bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_be_bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_be_bytes)
    }
}

/// Reads from anywhere in a file.
struct Source<R> {
    reader: BufReader<R>,
    position: u64,
    length: u64,
}

impl<R: Read + Seek> Source<R> {
    fn new(mut reader: R) -> Result<Source<R>> {
        let length = reader.seek(SeekFrom::End(0))?;
        reader.rewind()?;
        Ok(Source {
            reader: BufReader::new(reader),
            position: 0,
            length,
        })
    }

    fn read_at(&mut self, position: u64, out: &mut [u8]) -> Result<()> {
        let end = position.checked_add(out.len() as u64);
        if end.is_none_or(|end| end > self.length) {
            return Err(Error::UnexpectedEnd);
        }
        if position != self.position {
            // This keeps the buffer where possible.
            match i64::try_from(i128::from(position) - i128::from(self.position)) {
                Ok(distance) => self.reader.seek_relative(distance)?,
                Err(_) => return Err(Error::UnexpectedEnd),
            }
            self.position = position;
        }
        let result = self.reader.read_exact(out);
        if result.is_err() {
            // Where the reader is now is not known.
            self.position = self.reader.stream_position()?;
        } else {
            self.position += out.len() as u64;
        }
        Ok(result?)
    }

    fn bytes_at(&mut self, position: u64, count: u64) -> Result<Vec<u8>> {
        // Checked first, so that a wrong size does not take up memory.
        let end = position.checked_add(count);
        if end.is_none_or(|end| end > self.length) {
            return Err(Error::UnexpectedEnd);
        }
        let count = usize::try_from(count).map_err(|_| Error::Invalid("size"))?;
        let mut bytes = vec![0; count];
        self.read_at(position, &mut bytes)?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_with_lengths() {
        let units = |rest, length_size| Units { rest, length_size }.collect::<Vec<_>>();
        assert_eq!(units(&[0, 2, 7, 8, 0, 0, 0, 1, 9], 2), [&[7, 8][..], &[9]]);
        // Too long, and a length that is cut off.
        assert_eq!(units(&[3, 7, 8], 1), [&[7, 8]]);
        assert_eq!(units(&[1, 7, 0], 1), [&[7]]);
        assert!(units(&[0, 0], 4).is_empty());
    }

    #[test]
    fn configuration() {
        let config = Config::parse(&[1, 0, 0, 0, 0xfd, 0xe1, 0, 2, 7, 8, 1, 0, 1, 9]).unwrap();
        assert_eq!(config.length_size, 2);
        assert_eq!(config.parameter_sets, [&[7, 8][..], &[9]]);
        assert!(Config::parse(&[1, 0, 0, 0, 0xff, 0xe1, 0, 2, 7]).is_err());
        assert!(Config::parse(&[0; 20]).is_err());
    }

    #[test]
    fn other_files_are_not_recognized() {
        for data in [
            &b""[..],
            b"RIFF",
            b"\0\0\0\x01\x67\0\0\0\0\0\0\0",
            &[0; 100],
        ] {
            let result = VideoFile::open(io::Cursor::new(data));
            assert!(matches!(result, Err(Error::UnknownFormat)));
        }
    }
}
