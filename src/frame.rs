use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use crate::recovery::Damage;
use crate::sample::{Format, Sample};
use crate::sei::{self, SeiMessage};
use crate::shared::SharedPicture;
use crate::sps::{AlphaFormat, ColourDescription, Crop, Sps};

/// How many samples Cb and Cr have.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChromaFormat {
    /// 4:2:0: half as many as luma in each row, in half as many rows. Most
    /// video is like that.
    #[default]
    Yuv420,
    /// 4:2:2: half as many as luma in each row, in as many rows.
    Yuv422,
    /// 4:4:4: as many as luma.
    Yuv444,
}

/// Whether the rows of a frame belong to one moment or to two.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Scan {
    /// All rows belong together.
    #[default]
    Progressive,
    /// Interlaced: every other row is from half a frame later. The first row
    /// is one of the earlier ones.
    TopFieldFirst,
    /// Interlaced, and the first row is one of the later ones.
    BottomFieldFirst,
}

impl Scan {
    /// Corrects which field comes first, given the picture order count of both.
    pub(crate) fn in_order(self, top: i32, bottom: i32) -> Scan {
        match (self, top.cmp(&bottom)) {
            (Scan::Progressive, _) | (_, Ordering::Equal) => self,
            (_, Ordering::Less) => Scan::TopFieldFirst,
            (_, Ordering::Greater) => Scan::BottomFieldFirst,
        }
    }
}

/// What a player needs to know to show a frame, besides the samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Display {
    sample_aspect_ratio: Option<(u16, u16)>,
    colour_description: Option<ColourDescription>,
    is_full_range: bool,
    pub scan: Scan,
    /// For an alpha plane.
    alpha: Option<AlphaFormat>,
}

impl Display {
    pub fn new(sps: &Sps, scan: Scan) -> Display {
        let vui = sps.vui.as_ref();
        Display {
            sample_aspect_ratio: vui.and_then(|vui| vui.sample_aspect_ratio),
            colour_description: vui.and_then(|vui| vui.colour_description),
            is_full_range: vui.is_some_and(|vui| vui.video_full_range_flag),
            scan,
            alpha: sps.alpha,
        }
    }

    /// Takes over what other views do not tell for themselves.
    pub fn complete(&mut self, first: &Display) {
        self.scan = first.scan;
        self.sample_aspect_ratio = self.sample_aspect_ratio.or(first.sample_aspect_ratio);
        if self.colour_description.is_none() {
            self.colour_description = first.colour_description;
            self.is_full_range |= first.is_full_range;
        }
    }
}

/// A decoded frame: planes in the order Y, Cb, Cr, or green, blue, red if
/// [`Frame::is_rgb`]. Cb and Cr of black-and-white video are 4:2:0 and medium
/// grey everywhere, which is 128 for 8 bits.
///
/// Most video is 4:2:0 with 8 bits per sample. The High 10 and High 4:2:2
/// profiles have up to 10 bits, and the latter also has 4:2:2. High 4:4:4
/// Predictive has up to 14 bits, and 4:4:4 and RGB as well.
/// [`Frame::to_i420`] always gives 4:2:0 with 8 bits. To get all there is, use
/// [`Frame::rows`] for 8-bit frames and [`Frame::rows_16`] for others.
#[derive(Clone)]
pub struct Frame {
    /// Also used by the decoder, as a reference picture.
    pub(crate) picture: Arc<SharedPicture>,
    pub(crate) crop: Crop,
    pub(crate) timestamp: Option<i64>,
    pub(crate) display: Display,
    pub(crate) messages: Vec<SeiMessage>,
    /// Damage up to this one does not matter.
    pub(crate) forgiven: Damage,
    pub(crate) view_id: u16,
    /// The other views, or the alpha plane alone.
    pub(crate) views: Vec<Frame>,
    /// Those of Cb and Cr if the planes are coded separately, with `colour_plane_id` as
    /// their `view_id`.
    pub(crate) planes: Vec<Frame>,
}

impl PartialEq for Frame {
    fn eq(&self, other: &Frame) -> bool {
        (self.width(), self.height()) == (other.width(), other.height())
            && self.timestamp == other.timestamp
            && self.display == other.display
            && self.picture.format == other.picture.format
            && self.messages == other.messages
            && self.view_id == other.view_id
            && self.views == other.views
            && self.missing_macroblocks() == other.missing_macroblocks()
            && self.is_damaged() == other.is_damaged()
            && (0..3).all(|plane| match self.is_eight_bit() {
                true => self.samples::<u8>(plane).eq(other.samples(plane)),
                false => self.samples::<u16>(plane).eq(other.samples(plane)),
            })
    }
}

impl Eq for Frame {}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("chroma_format", &self.chroma_format())
            .field("bit_depth", &self.bit_depth(0))
            .field("scan", &self.scan())
            .field("missing_macroblocks", &self.missing_macroblocks())
            .field("is_damaged", &self.is_damaged())
            .field("view_id", &self.view_id)
            .field("views", &self.views())
            .finish_non_exhaustive()
    }
}

impl Frame {
    /// Width of the visible picture in luma samples.
    pub fn width(&self) -> usize {
        self.picture.width - (self.crop.left + self.crop.right) as usize
    }

    /// Height of the visible picture in luma samples.
    pub fn height(&self) -> usize {
        self.picture.height - (self.crop.top + self.crop.bottom) as usize
    }

    /// What was given to [`Decoder::decode_sample`](crate::Decoder::decode_sample)
    /// or [`Decoder::set_timestamp`](crate::Decoder::set_timestamp) for this
    /// frame.
    pub fn timestamp(&self) -> Option<i64> {
        self.timestamp
    }

    /// Width and height of a sample, such as (4, 3) if the picture is to be
    /// shown a third wider than it is stored. `None` if the stream does not
    /// tell, which mostly means that they are the same.
    ///
    /// A file can have a ratio of its own, which then counts.
    pub fn sample_aspect_ratio(&self) -> Option<(u16, u16)> {
        self.display.sample_aspect_ratio
    }

    /// Which colours the samples stand for, or `None` if the stream does not
    /// tell. Players then mostly take BT.709 for HD video and BT.601 for
    /// smaller pictures.
    pub fn colour_description(&self) -> Option<ColourDescription> {
        self.display.colour_description
    }

    /// Whether the planes are green, blue and red, in this order, and not Y, Cb
    /// and Cr. That is only possible in 4:4:4.
    pub fn is_rgb(&self) -> bool {
        self.chroma_format() == ChromaFormat::Yuv444
            && self
                .colour_description()
                .is_some_and(|colours| colours.matrix_coefficients == 0)
    }

    /// Whether samples use all values. With 8 bits that is 0 to 255. If not,
    /// which is usual, black is 16 and white 235, and Cb and Cr go from 16 to
    /// 240. With 10 bits all of these limits are four times as high.
    pub fn is_full_range(&self) -> bool {
        self.display.is_full_range
    }

    /// Whether the frame is interlaced, and which of its fields comes first.
    ///
    /// Not all streams tell. Frames that were coded with fields count as
    /// interlaced then, although their content may not be.
    pub fn scan(&self) -> Scan {
        self.display.scan
    }

    /// Width and height of a plane: 0 for Y, 1 for Cb, 2 for Cr. There are no others,
    /// so their size is (0, 0).
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        if plane > 2 {
            return (0, 0);
        }
        // Cropping is in steps of whole chroma samples.
        let (x, y) = self.format().shifts(plane);
        (self.width() >> x, self.height() >> y)
    }

    /// Whether Cb and Cr are 4:2:0, 4:2:2 or 4:4:4.
    pub fn chroma_format(&self) -> ChromaFormat {
        self.format().chroma
    }

    /// Bits per sample of a plane: 8 to 14. Luma and chroma can differ.
    /// 0 for a plane that does not exist.
    pub fn bit_depth(&self, plane: usize) -> u8 {
        match plane {
            0..3 => self.format().depth(plane),
            _ => 0,
        }
    }

    fn format(&self) -> Format {
        self.picture.format.of_all_planes()
    }

    /// The frames that Y, Cb and Cr are decoded as, if each is coded on its own.
    fn plane_frames(&self) -> impl Iterator<Item = &Frame> {
        std::iter::once(self).chain(&self.planes)
    }

    /// Whether all that belongs to the frame has been decoded.
    pub(crate) fn is_complete(&self) -> bool {
        let mut others = self.planes.iter().chain(&self.views);
        self.picture.is_complete() && others.all(Frame::is_complete)
    }

    /// Changes the frame and all that belong to it.
    pub(crate) fn for_each_part(&mut self, change: &mut dyn FnMut(&mut Frame)) {
        change(self);
        for part in self.planes.iter_mut().chain(&mut self.views) {
            part.for_each_part(change);
        }
    }

    fn is_eight_bit(&self) -> bool {
        self.picture.format.is_eight()
    }

    /// The visible rows of a plane, from top to bottom, if all planes have
    /// 8 bits per sample. `None` for a plane that does not exist.
    pub fn rows(&self, plane: usize) -> Option<impl Iterator<Item = &[u8]>> {
        (plane < 3 && self.is_eight_bit()).then(|| self.samples(plane))
    }

    /// The visible rows of a plane, from top to bottom, if any plane has more
    /// than 8 bits per sample. Values go up to 2^[`Frame::bit_depth`] - 1.
    pub fn rows_16(&self, plane: usize) -> Option<impl Iterator<Item = &[u16]>> {
        (plane < 3 && !self.is_eight_bit()).then(|| self.samples(plane))
    }

    fn samples<S: Sample>(&self, plane: usize) -> impl Iterator<Item = &[S]> {
        let (width, height) = self.plane_size(plane);
        let (shift_x, shift_y) = self.format().shifts(plane);
        let mut frames = self.plane_frames().skip(1);
        let single = frames.find(|frame| usize::from(frame.view_id) == plane);
        let (picture, plane) = match single {
            Some(frame) => (&frame.picture, 0),
            None if self.picture.format.is_single_plane => (&self.picture, 0),
            None => (&self.picture, plane),
        };
        let left = self.crop.left as usize >> shift_x;
        let top = self.crop.top as usize >> shift_y;
        (top..top + height).map(move |y| &picture.samples(plane, y)[left..left + width])
    }

    /// The messages that came with the frame, also of types that this library
    /// does not know, in the order of the stream. See [`Frame::captions`] for
    /// the ones with captions.
    pub fn sei_messages(&self) -> &[SeiMessage] {
        &self.messages
    }

    /// The captions of the frame as ATSC A/53 Part 4 packs them, which is how
    /// American television and many streams send them: `cc_data_pkt` structures
    /// of three bytes, with CEA-608 or CEA-708 data. Empty if there are none.
    ///
    /// The first byte of each has the bit `cc_valid` (4) and the type in the
    /// lowest two bits: 0 and 1 for the fields of CEA-608, 2 and 3 for CEA-708.
    /// Decoders for captions take them in the order in which frames are shown.
    pub fn captions(&self) -> Vec<[u8; 3]> {
        self.messages.iter().flat_map(sei::captions).collect()
    }

    /// The same moment as other cameras see it, if this is 3D video and
    /// [`Decoder::decode_all_views`](crate::Decoder::decode_all_views) is on.
    /// This frame is that of the first view, which is all that other decoders
    /// show. Video for two eyes has one more. If a view was lost, it is not
    /// there.
    pub fn views(&self) -> &[Frame] {
        match self.alpha().is_some() {
            true => &[],
            false => &self.views,
        }
    }

    /// How opaque the frame is at each place, if the video has an alpha plane and
    /// [`Decoder::decode_alpha`](crate::Decoder::decode_alpha) is on. If the plane of
    /// this frame was lost, it is not there.
    pub fn alpha(&self) -> Option<Alpha<'_>> {
        let frame = self.views.first()?;
        let format = frame.display.alpha?;
        Some(Alpha { frame, format })
    }

    /// The number that the stream gives to the camera of this frame. It only
    /// tells views apart, and not which eye they are for. 0 without 3D video.
    pub fn view_id(&self) -> u16 {
        self.view_id
    }

    /// Number of macroblocks that were lost or damaged. They are filled in
    /// from other frames or from what is around them.
    ///
    /// When an interlaced frame has only one field, the other one counts as
    /// missing. Its lines are those of the field that is there. If the planes are
    /// coded separately, each has macroblocks of its own.
    pub fn missing_macroblocks(&self) -> usize {
        self.plane_frames()
            .map(|frame| frame.picture.outcome().missing_macroblocks)
            .sum()
    }

    /// Whether parts of the frame may look wrong, because macroblocks are
    /// missing here or in a frame that this one was predicted from.
    ///
    /// That is also so after a start in the middle of a stream, until all that
    /// comes from before it has gone. To begin with a clean picture, skip
    /// frames as long as this is true. Some streams never have a key frame, but
    /// announce from which frame on all is well.
    pub fn is_damaged(&self) -> bool {
        self.plane_frames()
            .any(|frame| frame.picture.outcome().damage > frame.forgiven)
    }

    /// The visible picture as planar I420 bytes without padding. Samples with
    /// more than 8 bits are rounded. Of 4:2:2 chroma, every two rows are
    /// averaged into one, and of 4:4:4 also every two columns. RGB is not
    /// converted, so this makes no sense for it, see [`Frame::is_rgb`].
    pub fn to_i420(&self) -> Vec<u8> {
        let mut out = self.i420_buffer();
        for plane in 0..3 {
            if self.is_eight_bit() {
                self.for_i420_rows::<u8>(plane, |row| out.extend_from_slice(row));
                continue;
            }
            let extra = self.bit_depth(plane) - 8;
            let half = (1 << extra) >> 1;
            let round = |sample: &u16| ((sample + half) >> extra).min(255) as u8;
            self.for_i420_rows(plane, |row| out.extend(row.iter().map(round)));
        }
        out
    }

    /// The same with the bit depth that the picture was coded with.
    pub fn to_i420_16(&self) -> Vec<u16> {
        let mut out = self.i420_buffer();
        for plane in 0..3 {
            if self.is_eight_bit() {
                self.for_i420_rows::<u8>(plane, |row| {
                    out.extend(row.iter().map(|&s| u16::from(s)));
                });
            } else {
                self.for_i420_rows(plane, |row| out.extend_from_slice(row));
            }
        }
        out
    }

    /// An empty vector with room for the picture as I420.
    fn i420_buffer<T>(&self) -> Vec<T> {
        let chroma_size = self.width().div_ceil(2) * self.height().div_ceil(2);
        Vec::with_capacity(self.width() * self.height() + 2 * chroma_size)
    }

    /// Goes through the visible rows of a plane as I420 has them.
    fn for_i420_rows<S: Sample>(&self, plane: usize, mut use_row: impl FnMut(&[S])) {
        let mut rows = self.samples::<S>(plane);
        if plane == 0 || self.chroma_format() == ChromaFormat::Yuv420 {
            return rows.for_each(use_row);
        }
        let columns = match self.chroma_format() {
            ChromaFormat::Yuv444 => 2,
            _ => 1,
        };
        let mut mean = Vec::with_capacity(self.width().div_ceil(2));
        while let Some(upper) = rows.next() {
            // An odd number of rows or columns is possible.
            let lower = rows.next().unwrap_or(upper);
            mean.clear();
            let pairs = upper.chunks(columns).zip(lower.chunks(columns));
            mean.extend(pairs.map(|(upper, lower)| {
                let samples = upper.iter().chain(lower);
                let sum: i32 = samples.map(|&sample| Into::<i32>::into(sample)).sum();
                let count = 2 * upper.len() as i32;
                S::truncate((sum + count / 2) / count)
            }));
            use_row(&mean);
        }
    }
}

/// The alpha plane of a frame, see [`Frame::alpha`]. It is as large as the frame.
#[derive(Debug, Clone, Copy)]
pub struct Alpha<'a> {
    frame: &'a Frame,
    format: AlphaFormat,
}

impl Alpha<'_> {
    /// Whether the samples of the frame are multiplied by their opacity already, so that
    /// they are right on black. If not, that is for the player to do.
    pub fn is_premultiplied(&self) -> bool {
        self.format.is_premultiplied
    }

    /// Bits per sample: 8 to 12.
    pub fn bit_depth(&self) -> u8 {
        self.format.bit_depth
    }

    /// Whether parts of the plane may be wrong, as for [`Frame::is_damaged`].
    pub fn is_damaged(&self) -> bool {
        self.frame.is_damaged()
    }

    /// The opacity from 0, for places that cannot be seen, to 255, in rows from top to
    /// bottom.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.scaled(255, |value| value as u8)
    }

    /// The same up to 65535.
    pub fn to_u16(&self) -> Vec<u16> {
        self.scaled(65535, |value| value as u16)
    }

    fn scaled<T: Copy>(&self, max: u32, convert: impl Fn(u32) -> T) -> Vec<T> {
        let AlphaFormat {
            is_incremented,
            opaque_value,
            transparent_value,
            ..
        } = self.format;
        let [opaque, transparent] = [opaque_value, transparent_value].map(i32::from);
        let range = opaque.abs_diff(transparent);
        let table: Vec<T> = (0..1 << self.format.bit_depth)
            .map(|sample: i32| {
                let is_higher = sample > opaque.min(transparent);
                let value = sample + i32::from(is_incremented && is_higher);
                let value = value.clamp(opaque.min(transparent), opaque.max(transparent));
                convert((value.abs_diff(transparent) * max + range / 2) / range)
            })
            .collect();
        let mut out = Vec::with_capacity(self.frame.width() * self.frame.height());
        match self.frame.is_eight_bit() {
            true => (self.frame.samples::<u8>(0))
                .for_each(|row| out.extend(row.iter().map(|&s| table[usize::from(s)]))),
            false => (self.frame.samples::<u16>(0))
                .for_each(|row| out.extend(row.iter().map(|&s| table[usize::from(s)]))),
        }
        out
    }
}
