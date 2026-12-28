//! The decoded picture buffer: picture order counts (clause 8.2.1), reference
//! lists (8.2.4), reference marking (8.2.5) and output order (C.4).

use std::collections::VecDeque;
use std::sync::Arc;

use crate::frame::{Display, Frame, Scan};
use crate::layers::BaseOperation;
use crate::recovery::{Damage, Recovery, Trust};
use crate::sample::Format;
use crate::sei::{PictureTiming, RecoveryPoint, SeiMessage};
use crate::shared::{SharedPicture, View};
use crate::slice::{ListModification, MarkingOperation, RefPicMarking, SliceHeader, SliceType};
use crate::slice_context::ReferenceLists;
use crate::sps::{PicOrderCntType, Sps};

/// A picture that inter prediction can read from.
#[derive(Clone)]
pub(crate) struct Reference {
    /// Tells pictures apart, whatever their place in a list. See
    /// [`reference_id`].
    pub id: u32,
    pub view: View,
    /// Which field of its frame it is, or `None` for a frame.
    pub parity: Option<usize>,
    /// For frames that were coded as two fields.
    pub fields: Option<[Arc<SharedPicture>; 2]>,
    pub poc: i32,
    /// Those of the two fields of a frame. For a field both are its own.
    pub field_pocs: [i32; 2],
    pub is_long_term: bool,
    /// Whether it is from another view of the same moment.
    pub is_other_view: bool,
    /// Whether it stands in for a picture that is missing, and since when.
    pub damage: Damage,
}

impl Reference {
    /// What the lower layer covered of it in an SVC stream.
    pub fn area(&self) -> Option<crate::layers::Area> {
        let picture = self
            .fields
            .as_ref()
            .map_or(&self.view.picture, |[top, _]| top);
        picture.area.get().copied()
    }

    /// One of the fields, for field macroblocks in a frame.
    pub fn field(&self, parity: usize) -> Reference {
        let view = match &self.fields {
            Some(fields) => View::whole(fields[parity].clone()),
            None => View::field(self.view.picture.clone(), parity),
        };
        let poc = self.field_pocs[parity];
        Reference {
            id: reference_id(frame_of(self.id), Some(parity)),
            view,
            parity: Some(parity),
            fields: None,
            poc,
            field_pocs: [poc; 2],
            is_long_term: self.is_long_term,
            is_other_view: self.is_other_view,
            damage: self.damage,
        }
    }
}

/// The id of a frame or one of its fields as a [`Reference`].
pub(crate) fn reference_id(frame: u32, parity: Option<usize>) -> u32 {
    frame << 2 | parity.map_or(0, |parity| parity as u32 + 1)
}

/// The frame that such an id belongs to.
pub(crate) fn frame_of(reference_id: u32) -> u32 {
    reference_id >> 2
}

/// `DistScaleFactor`: where the picture order count `current` lies between two
/// pictures, in 256ths (clause 8.4.1.2.3).
/// `None` if they do not tell.
pub(crate) fn distance_scale(current: i32, first: &Reference, second: &Reference) -> Option<i32> {
    let clip = |distance: i64| distance.clamp(-128, 127) as i32;
    let difference = |a: i32, b: i32| clip(i64::from(a) - i64::from(b));
    let td = difference(second.poc, first.poc);
    if td == 0 || first.is_long_term {
        return None;
    }
    let tb = difference(current, first.poc);
    let tx = (16384 + (td / 2).abs()) / td;
    Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Marking {
    Unused,
    ShortTerm,
    /// With `LongTermFrameIdx`.
    LongTerm(u32),
}

/// A frame in the buffer.
#[derive(Clone)]
struct Entry {
    /// Tells its pictures apart from others. A stand-in has that of the frame
    /// it shows.
    id: u32,
    frame_num: u32,
    /// Of the top and the bottom field.
    marking: [Marking; 2],
    /// The same. `None` for a field that was not in the stream.
    poc: [Option<i32>; 2],
    /// Whether it stands for a skipped value of `frame_num`.
    fills_gap: bool,
    /// See [`Reference::damage`].
    damage: Damage,
    /// What it means if one of its fields is missing.
    loss: Damage,
    /// `None` for a missing frame that nothing can stand in for.
    picture: Option<Arc<SharedPicture>>,
    /// The fields, if it was coded that way. While there is only one, the
    /// frame is not going to be complete.
    fields: [Option<Arc<SharedPicture>>; 2],
    /// Whether there is nothing to see in it, because it was lost before any
    /// other picture was there.
    is_empty: bool,
    /// See [`Reference::is_other_view`].
    is_other_view: bool,
    /// Set for a reference base picture of an SVC stream: the same frame without
    /// its refinements, for prediction only. It has the id of the entry with all
    /// of them.
    is_base: bool,
    /// The frame until it has been output.
    waiting: Option<Frame>,
}

impl Entry {
    /// `PicOrderCnt` of the frame, or of its only field.
    fn poc(&self) -> i32 {
        self.poc.iter().flatten().copied().min().unwrap_or(0)
    }

    fn is_reference(&self) -> bool {
        self.marking != [Marking::Unused; 2]
    }

    fn is_short_term(&self) -> bool {
        self.marking.contains(&Marking::ShortTerm)
    }

    fn long_term_index(&self) -> Option<u32> {
        self.marking.iter().find_map(|marking| match marking {
            Marking::LongTerm(index) => Some(*index),
            _ => None,
        })
    }

    /// `FrameNumWrap`.
    fn frame_num_wrap(&self, frame_num: u32, sps: &Sps) -> i32 {
        if self.frame_num > frame_num {
            self.frame_num as i32 - (1 << sps.log2_max_frame_num)
        } else {
            self.frame_num as i32
        }
    }
}

/// Which pictures to look at, where some are there with and without their
/// refinements (clause G.8.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Quality {
    Full,
    /// Reference base pictures only.
    Base,
    /// Reference base pictures, and full ones where there is no other.
    BaseIfAny,
}

/// A frame in the buffer or one of its fields.
#[derive(Clone, Copy)]
struct Item<'a> {
    entry: &'a Entry,
    parity: Option<usize>,
}

impl PartialEq for Item<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.entry, other.entry) && self.parity == other.parity
    }
}

impl Item<'_> {
    /// A frame has a marking if both fields do.
    fn marking(self) -> Marking {
        match (self.parity, self.entry.marking) {
            (Some(parity), marking) => marking[parity],
            (None, [top, bottom]) if top == bottom => top,
            _ => Marking::Unused,
        }
    }

    fn is_long_term(self) -> bool {
        matches!(self.marking(), Marking::LongTerm(_))
    }

    /// `PicNum` or `LongTermPicNum`, from `FrameNumWrap` or
    /// `LongTermFrameIdx`. `current` is the parity of the current picture.
    fn number(self, of_frame: i64, current: Option<usize>) -> i64 {
        match self.parity {
            None => of_frame,
            parity => 2 * of_frame + i64::from(parity == current),
        }
    }

    /// `None` for a missing frame that nothing can stand in for.
    fn reference(self) -> Option<Reference> {
        let entry = self.entry;
        let poc = entry.poc();
        let field_pocs = entry.poc.map(|field| field.unwrap_or(poc));
        let mut reference = Reference {
            id: reference_id(entry.id, self.parity),
            view: View::whole(entry.picture.clone()?),
            parity: self.parity,
            fields: None,
            poc,
            field_pocs,
            is_long_term: self.is_long_term(),
            is_other_view: entry.is_other_view,
            damage: entry.damage,
        };
        // If one field is missing, the other one has to do.
        let [top, bottom] = &entry.fields;
        if let (Some(top), Some(bottom)) = (
            top.as_ref().or(bottom.as_ref()),
            bottom.as_ref().or(top.as_ref()),
        ) {
            reference.fields = Some([top.clone(), bottom.clone()]);
        }
        if let Some(wanted) = self.parity {
            let parity = match entry.fields[1 - wanted] {
                Some(_) if entry.fields[wanted].is_none() => 1 - wanted,
                _ => wanted,
            };
            reference = reference.field(parity);
            if parity != wanted {
                reference.damage.add(entry.loss);
            }
        }
        Some(reference)
    }
}

/// Picture order counts of the two fields of a frame. If the picture is one of
/// the fields, both are the count of that field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OrderCount {
    top: i32,
    bottom: i32,
}

impl OrderCount {
    pub fn frame(self) -> i32 {
        self.top.min(self.bottom)
    }

    pub fn field(self, parity: usize) -> i32 {
        [self.top, self.bottom][parity]
    }
}

/// What the next picture needs to know about the ones before it.
#[derive(Debug, Clone, Copy, Default)]
struct Previous {
    /// `prevPicOrderCntMsb` and `prevPicOrderCntLsb`.
    poc_msb: i32,
    poc_lsb: i32,
    /// `prevFrameNum` and `prevFrameNumOffset`.
    frame_num: u32,
    frame_num_offset: i32,
    /// `PrevRefFrameNum`.
    ref_frame_num: u32,
}

/// A picture of the same moment from another view, which is not in the buffer
/// yet.
pub(crate) struct OtherView(Entry);

/// What a picture of an MVC stream can refer to in other views
/// (clause H.8.2.1).
#[derive(Default)]
pub(crate) struct OtherViews {
    /// The pictures of the views before it. `None` for missing ones.
    pub pictures: Vec<Option<OtherView>>,
    /// Which of them come at the end of either list, by their places.
    pub lists: [Vec<usize>; 2],
    /// The places of those that are not for prediction after all, as they say
    /// themselves (`inter_view_flag`).
    pub excluded: Vec<usize>,
}

impl OtherViews {
    fn is_excluded(&self, list: usize, index: usize) -> bool {
        let place = self.lists[list].get(index);
        place.is_some_and(|place| self.excluded.contains(place))
    }

    fn item(&self, list: usize, index: usize, parity: Option<usize>) -> Option<Item<'_>> {
        let picture = self.pictures.get(*self.lists[list].get(index)?)?;
        let OtherView(entry) = picture.as_ref()?;
        Some(Item { entry, parity })
    }

    /// All of them, to conceal lost macroblocks with.
    pub fn references(&self, parity: Option<usize>) -> impl Iterator<Item = Reference> {
        let pictures = self.pictures.iter().flatten();
        pictures.filter_map(move |OtherView(entry)| Item { entry, parity }.reference())
    }
}

/// A frame of which only the first field is there.
#[derive(Clone, Copy)]
struct Open {
    is_reference: bool,
    is_idr: bool,
}

/// A decoded picture on its way into the buffer.
pub(crate) struct Decoded {
    /// The frame that it is or belongs to.
    pub frame: Arc<SharedPicture>,
    /// The picture itself if it is a field.
    pub field: Option<Arc<SharedPicture>>,
    /// Whether it is worth output.
    pub show: bool,
    pub timestamp: Option<i64>,
    pub timing: Option<PictureTiming>,
    pub messages: Vec<SeiMessage>,
    /// The number of the picture.
    pub number: u64,
    pub view_id: u16,
    /// The frames of the other views of that moment.
    pub views: Vec<Frame>,
    /// What SVC streams have in addition.
    pub base: Base,
}

/// The reference base picture of a decoded picture.
#[derive(Default)]
pub(crate) struct Base {
    /// The frame that it is or belongs to, and the field if it is one. `None`
    /// if there is no such picture.
    pub picture: Option<(Arc<SharedPicture>, Option<Arc<SharedPicture>>)>,
    /// Commands for older ones.
    pub operations: Vec<BaseOperation>,
}

#[derive(Clone, Default)]
pub(crate) struct Dpb {
    entries: Vec<Entry>,
    /// Coded size of the pictures in the buffer.
    size_in_mbs: (u32, u32),
    format: Format,
    /// Whether they can have fields.
    is_interlaced: bool,
    /// `None` until the first picture.
    previous: Option<Previous>,
    /// Set while the second field of the last entry can still come.
    open: Option<Open>,
    /// Whether the last picture that tells is interlaced.
    shows_fields: Option<bool>,
    recovery: Recovery,
    /// Stands in for pictures from before the start while there is no other.
    grey: Option<Entry>,
    next_id: u32,
    ready: VecDeque<Frame>,
    /// Whether it is for another view than the first one. It does not output
    /// frames then, because they go with those of the first view.
    is_other_view: bool,
}

impl Dpb {
    /// A buffer for another view than the first one, given its place in decoding
    /// order.
    pub fn for_other_view(place: usize) -> Dpb {
        Dpb {
            // Pictures of different views must not have the same.
            next_id: (place as u32) << 26,
            is_other_view: true,
            ..Dpb::default()
        }
    }

    /// The next frame in output order, unless it is still being decoded.
    pub fn next_frame(&mut self) -> Option<Frame> {
        let first = self.ready.front()?;
        let is_complete = |frame: &Frame| frame.picture.is_complete();
        if !is_complete(first) || !first.views.iter().all(is_complete) {
            return None;
        }
        self.ready.pop_front()
    }

    /// Whether a picture is the second field of the frame that was started
    /// last.
    pub fn completes_frame(&self, sps: &Sps, header: &SliceHeader) -> bool {
        let (Some(open), Some(first), Some(parity)) =
            (self.open, self.entries.last(), header.parity())
        else {
            return false;
        };
        let unmarks_all = match &header.dec_ref_pic_marking {
            RefPicMarking::Adaptive(operations) => {
                operations.contains(&MarkingOperation::UnmarkAll)
            }
            _ => false,
        };
        first.poc[parity].is_none()
            && first.frame_num == header.frame_num
            && open.is_reference == (header.nal_ref_idc != 0)
            && (open.is_idr || !header.idr)
            && !unmarks_all
            && self.size_in_mbs == (sps.pic_width_in_mbs, sps.frame_height_in_mbs())
            && self.format == sps.format()
    }

    /// Takes note that no second field will come for the last frame.
    pub fn close_frame(&mut self, sps: &Sps) {
        if self.open.take().is_some() {
            self.output(sps);
        }
    }

    /// Prepares for a new picture and derives its picture order count.
    /// `message` is the recovery point that comes with it. `number` is that of
    /// the picture, if it goes with one of another view.
    pub fn start_picture(
        &mut self,
        sps: &Sps,
        header: &SliceHeader,
        message: Option<RecoveryPoint>,
        number: Option<u64>,
    ) -> (OrderCount, Trust) {
        let number = self.recovery.count(number);
        let size = (sps.pic_width_in_mbs, sps.frame_height_in_mbs());
        let format = (size, sps.format(), !sps.frame_mbs_only_flag);
        if (self.size_in_mbs, self.format, self.is_interlaced) != format {
            // Only an IDR picture may change these. Its predecessors are
            // of no more use then, and neither are they without one.
            self.output_all();
            self.entries.clear();
            self.shows_fields = None;
            self.grey = None;
            (self.size_in_mbs, self.format, self.is_interlaced) = format;
        }
        if self.open.is_some() {
            // The second field goes with the first one.
        } else if header.idr {
            self.previous = Some(Previous::default());
        } else {
            self.fill_frame_num_gap(sps, header, Damage::before(number));
        }
        if message.is_some_and(|message| message.is_broken_link) {
            // What is there is not what the encoder had there.
            for entry in &mut self.entries {
                entry.damage.add(Damage::before(number));
            }
        }
        let order_count = self.order_count(sps, header);
        let poc = match header.parity() {
            Some(parity) => order_count.field(parity),
            None => order_count.frame(),
        };
        let max_frame_num = 1 << sps.log2_max_frame_num;
        let trust = self
            .recovery
            .start_picture(header, poc, max_frame_num, message);
        // Frames that are shown later than a recovery point can come before it.
        for entry in &mut self.entries {
            let forgiven = self.recovery.forgiven(entry.poc());
            if let Some(frame) = &mut entry.waiting {
                frame.forgiven.add(forgiven);
                for view in &mut frame.views {
                    view.forgiven.add(forgiven);
                }
            }
        }
        if self.entries.is_empty() && self.recovery.is_announced() {
            // Such a stream can refer to missing pictures right away.
            self.grey = Some(self.grey_entry(sps, poc.wrapping_sub(2)));
        }
        (order_count, trust)
    }

    /// A frame in place of one from before the start. Decoders should take it to
    /// be grey (clause D.2.8).
    fn grey_entry(&mut self, sps: &Sps, poc: i32) -> Entry {
        let (width, height) = self.size_in_mbs;
        let size = (width as usize * 16, height as usize * 16);
        let picture = SharedPicture::grey(size, sps.format(), !sps.frame_mbs_only_flag);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        Entry {
            id,
            frame_num: 0,
            marking: [Marking::ShortTerm; 2],
            poc: [Some(poc); 2],
            fills_gap: false,
            damage: Damage::BEFORE_START,
            loss: Damage::BEFORE_START,
            picture: Some(picture),
            fields: [None, None],
            is_empty: false,
            is_other_view: false,
            is_base: false,
            waiting: None,
        }
    }

    /// A picture that was decoded but is not in the buffer yet, as a reference
    /// for other views.
    pub fn other_view(&self, order_count: OrderCount, decoded: &Decoded) -> OtherView {
        let id = match self.open.and(self.entries.last()) {
            Some(first) => first.id,
            None => self.next_id,
        };
        OtherView(Entry {
            id,
            frame_num: 0,
            marking: [Marking::Unused; 2],
            poc: [Some(order_count.top), Some(order_count.bottom)],
            fills_gap: false,
            damage: Damage::NONE,
            loss: Damage::within(decoded.number),
            picture: Some(decoded.frame.clone()),
            fields: [decoded.field.clone(), decoded.field.clone()],
            is_empty: false,
            is_other_view: true,
            is_base: false,
            waiting: None,
        })
    }

    /// Adds "non-existing" frames for skipped values of `frame_num`
    /// (clause 8.2.5.2). Streams that do not allow gaps have lost frames
    /// then, which are treated alike.
    fn fill_frame_num_gap(&mut self, sps: &Sps, header: &SliceHeader, damage: Damage) {
        let Some(previous) = self.previous else {
            return;
        };
        let max = 1 << sps.log2_max_frame_num;
        let distance = header.frame_num.wrapping_sub(previous.ref_frame_num) % max;
        if distance <= 1 {
            return;
        }
        // Earlier ones would leave the buffer again right away.
        let count = (distance - 1).min(max_references(sps) as u32);
        for i in (1..=count).rev() {
            let missing = SliceHeader {
                frame_num: header.frame_num.wrapping_sub(i) % max,
                nal_ref_idc: 1,
                delta_pic_order_cnt: [0; 2],
                field_pic_flag: false,
                bottom_field_flag: false,
                ..header.clone()
            };
            let order_count = self.order_count(sps, &missing);
            self.slide_window(sps, missing.frame_num, usize::from(self.open.is_some()), 0);
            let shown = self.entries.iter();
            let shown = shown.filter(|e| e.picture.is_some() && !e.is_base);
            let stand_in = shown.max_by_key(|e| e.id).cloned();
            let mut entry = Entry {
                id: 0,
                frame_num: missing.frame_num,
                marking: [Marking::ShortTerm; 2],
                poc: [Some(order_count.top), Some(order_count.bottom)],
                fills_gap: true,
                damage,
                loss: damage,
                picture: None,
                fields: [None, None],
                is_empty: false,
                is_other_view: false,
                is_base: false,
                waiting: None,
            };
            if let Some(stand_in) = stand_in {
                entry.id = stand_in.id;
                entry.picture = stand_in.picture;
                entry.fields = stand_in.fields;
            }
            self.entries.push(entry);
        }
        // The value in the header is not theirs.
        self.previous = self.previous.map(|p| Previous {
            poc_msb: previous.poc_msb,
            poc_lsb: previous.poc_lsb,
            ..p
        });
    }

    /// Clause 8.2.1.
    fn order_count(&mut self, sps: &Sps, header: &SliceHeader) -> OrderCount {
        let previous = self.previous.get_or_insert_default();
        let is_reference = header.nal_ref_idc != 0;
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        let frame_num = header.frame_num as i32;
        if previous.frame_num > header.frame_num {
            previous.frame_num_offset = previous.frame_num_offset.wrapping_add(max_frame_num);
        }
        previous.frame_num = header.frame_num;
        if is_reference {
            previous.ref_frame_num = header.frame_num;
        }
        let abs_frame_num = previous.frame_num_offset.wrapping_add(frame_num);

        // Sums wrap so that damaged streams cannot overflow them.
        match &sps.pic_order_cnt {
            PicOrderCntType::Lsb {
                log2_max_pic_order_cnt_lsb,
            } => {
                let max = 1i32 << log2_max_pic_order_cnt_lsb;
                let lsb = header.pic_order_cnt_lsb as i32;
                let difference = lsb - previous.poc_lsb;
                let msb = if difference <= -max / 2 {
                    previous.poc_msb.wrapping_add(max)
                } else if difference > max / 2 {
                    previous.poc_msb.wrapping_sub(max)
                } else {
                    previous.poc_msb
                };
                if is_reference {
                    previous.poc_msb = msb;
                    previous.poc_lsb = lsb;
                }
                // The delta is 0 for fields.
                let top = msb.wrapping_add(lsb);
                OrderCount {
                    top,
                    bottom: top.wrapping_add(header.delta_pic_order_cnt_bottom),
                }
            }
            PicOrderCntType::Cycle {
                offset_for_non_ref_pic,
                offset_for_top_to_bottom_field,
                offset_for_ref_frame,
                ..
            } => {
                let sum = |offsets: &[i32]| offsets.iter().fold(0i32, |a, &b| a.wrapping_add(b));
                let mut expected = 0i32;
                let before = abs_frame_num.wrapping_sub(if is_reference { 1 } else { 2 });
                if !offset_for_ref_frame.is_empty() && before >= 0 {
                    let length = offset_for_ref_frame.len();
                    let cycles = before / length as i32;
                    let position = before as usize % length;
                    expected = cycles
                        .wrapping_mul(sum(offset_for_ref_frame))
                        .wrapping_add(sum(&offset_for_ref_frame[..=position]));
                }
                if !is_reference {
                    expected = expected.wrapping_add(*offset_for_non_ref_pic);
                }
                // The second delta is 0 for fields.
                let top = expected.wrapping_add(header.delta_pic_order_cnt[0]);
                let bottom = top
                    .wrapping_add(*offset_for_top_to_bottom_field)
                    .wrapping_add(header.delta_pic_order_cnt[1]);
                match header.parity() {
                    None => OrderCount { top, bottom },
                    Some(0) => OrderCount { top, bottom: top },
                    Some(_) => OrderCount {
                        top: bottom,
                        bottom,
                    },
                }
            }
            PicOrderCntType::DecodingOrder => {
                let poc = abs_frame_num
                    .wrapping_mul(2)
                    .wrapping_sub(i32::from(!is_reference));
                OrderCount {
                    top: poc,
                    bottom: poc,
                }
            }
        }
    }

    /// Builds the reference lists of a slice of the current picture.
    pub fn reference_lists(
        &self,
        sps: &Sps,
        header: &SliceHeader,
        order_count: OrderCount,
        other_views: &OtherViews,
        quality: Quality,
    ) -> ReferenceLists {
        let poc = order_count.frame();
        let parity = header.parity();
        // Frames in which something is marked that can be referred to. A frame
        // needs both fields for that. IDR pictures refer to none, only to other
        // views.
        let frames = |is_long_term: bool| -> Vec<Item> {
            if header.idr {
                return Vec::new();
            }
            let entries = self
                .entries
                .iter()
                .filter(|e| self.is_of(e, quality))
                .filter(|e| match (parity, is_long_term) {
                    (Some(_), false) => e.is_short_term(),
                    (Some(_), true) => e.long_term_index().is_some(),
                    (None, _) => {
                        let frame = Item {
                            entry: e,
                            parity: None,
                        };
                        frame.marking() != Marking::Unused && frame.is_long_term() == is_long_term
                    }
                });
            let item = |entry| Item {
                entry,
                parity: None,
            };
            entries.map(item).collect()
        };
        let mut short_term = frames(false);
        let mut long_term = frames(true);
        long_term.sort_by_key(|item| item.entry.long_term_index());
        // Of missing pictures that leave no trace in the lists.
        let mut damage = Damage::NONE;
        // Where a field was lost, the next one is in its place now.
        if parity.is_some() {
            let open = self.open.and(self.entries.last()).map(|entry| entry.id);
            for Item { entry, .. } in short_term.iter().chain(&long_term) {
                let [top, bottom] = &entry.fields;
                if top.is_some() != bottom.is_some() && open != Some(entry.id) {
                    damage.add(entry.loss);
                }
            }
        }

        let initial = match header.slice_type {
            // Clause 8.2.4.2.1 and 8.2.4.2.2: from the newest picture to the
            // oldest.
            SliceType::P | SliceType::Sp => {
                short_term.sort_by_key(|i| -i.entry.frame_num_wrap(header.frame_num, sps));
                [initial_list(&short_term, &long_term, parity), Vec::new()]
            }
            // Clause 8.2.4.2.3 and 8.2.4.2.4: list 0 starts with the pictures
            // shown before the current one and list 1 with those after it,
            // nearest first.
            SliceType::B => {
                if matches!(sps.pic_order_cnt, PicOrderCntType::Lsb { .. }) {
                    // Their picture order count is not known. If they were lost,
                    // others are in their places now.
                    if !sps.gaps_in_frame_num_value_allowed_flag {
                        for item in short_term.iter().filter(|i| i.entry.fills_gap) {
                            damage.add(item.entry.damage);
                        }
                    }
                    short_term.retain(|i| !i.entry.fills_gap);
                }
                short_term.sort_by_key(|i| i.entry.poc());
                // The first field of the frame counts as before the second.
                let limit = i64::from(poc) + i64::from(parity.is_some());
                let split = short_term.partition_point(|i| i64::from(i.entry.poc()) < limit);
                let (before, after) = short_term.split_at_mut(split);
                before.reverse();
                let list_0 = initial_list(&[&*before, &*after].concat(), &long_term, parity);
                let mut list_1 = initial_list(&[&*after, &*before].concat(), &long_term, parity);
                if list_1.len() > 1 && list_0 == list_1 {
                    list_1.swap(0, 1);
                }
                [list_0, list_1]
            }
            SliceType::I | SliceType::Si => return [Vec::new(), Vec::new()],
        };
        let mut lists = [Vec::new(), Vec::new()];
        for (list, initial) in initial.into_iter().enumerate() {
            if list == 0 || header.slice_type == SliceType::B {
                lists[list] = self.modified_list(
                    sps,
                    header,
                    order_count,
                    list,
                    initial,
                    other_views,
                    quality,
                );
                for reference in lists[list].iter_mut().flatten() {
                    reference.damage.add(damage);
                }
            }
        }
        lists
    }

    /// Applies the modifications in the slice header to an initial list.
    #[allow(clippy::too_many_arguments)]
    fn modified_list(
        &self,
        sps: &Sps,
        header: &SliceHeader,
        order_count: OrderCount,
        list_number: usize,
        initial: Vec<Item>,
        other_views: &OtherViews,
        quality: Quality,
    ) -> Vec<Option<Reference>> {
        let active = usize::from(header.num_ref_idx_active[list_number]);
        let modifications = &header.ref_pic_list_modification[list_number];
        let parity = header.parity();
        let view_count = other_views.lists[list_number].len();
        let other_view = |index| other_views.item(list_number, index, parity);
        let mut list: Vec<Option<Item>> = initial.into_iter().map(Some).collect();
        let is_excluded = |index| other_views.is_excluded(list_number, index);
        list.extend((0..view_count).filter(|&i| !is_excluded(i)).map(other_view));
        list.resize(active, None);

        // Modifications (clause 8.2.4.3).
        let (current, max_pic_num) = picture_number(sps, header);
        let mut predicted = current;
        let mut predicted_view = -1;
        let mut index = 0;
        for command in modifications {
            let found = match *command {
                ListModification::LongTerm { long_term_pic_num } => {
                    self.long_term(header, long_term_pic_num, quality)
                }
                ListModification::Subtract(n) | ListModification::Add(n) => {
                    let n = i64::from(n);
                    let subtract = matches!(command, ListModification::Subtract(_));
                    predicted = (predicted + if subtract { -n } else { n }).rem_euclid(max_pic_num);
                    let wanted = if predicted > current {
                        predicted - max_pic_num
                    } else {
                        predicted
                    };
                    self.short_term(sps, header, wanted, quality)
                }
                // Clause H.8.2.2.3.
                ListModification::SubtractView(n) | ListModification::AddView(n) => {
                    let n = i64::from(n);
                    let subtract = matches!(command, ListModification::SubtractView(_));
                    let count = view_count.max(1) as i64;
                    let sum = predicted_view + if subtract { -n } else { n };
                    predicted_view = sum.rem_euclid(count);
                    let index = predicted_view as usize;
                    // This is an error, which others pass over.
                    if is_excluded(index) {
                        continue;
                    }
                    other_view(index)
                }
            };
            if index >= active {
                break;
            }
            // The picture moves here from its later place, if it has one.
            let later = list[index..]
                .iter()
                .position(|item| item.is_some() && *item == found);
            list.remove(later.map_or(active - 1, |at| index + at));
            list.insert(index, found);
            index += 1;
        }
        // Where a picture is missing, the nearest one stands in for it.
        let stand_in = match list.iter().any(|item| item.is_none()) {
            true => {
                let nearest = self.nearest(header, order_count).into_iter().next();
                let nearest = nearest.or_else(|| other_views.references(parity).next());
                let grey = || {
                    Item {
                        entry: self.grey.as_ref()?,
                        parity,
                    }
                    .reference()
                };
                nearest.or_else(grey)
            }
            false => None,
        };
        list.into_iter()
            .map(|item| match item {
                Some(item) => item.reference(),
                None => stand_in.clone().map(|mut reference| {
                    // After a loss within the stream there are gaps instead.
                    reference.damage.add(Damage::BEFORE_START);
                    reference
                }),
            })
            .collect()
    }

    /// The pictures in the buffer that show something, from the one shown
    /// closest to the current picture to the one that is furthest away. They
    /// are fields if the current picture is one.
    pub fn nearest(&self, header: &SliceHeader, order_count: OrderCount) -> Vec<Reference> {
        let entries = self.entries.iter();
        let entries = entries.filter(|e| !e.fills_gap && !e.is_empty && !e.is_base);
        let mut found: Vec<_> = entries.collect();
        // Counting starts again with an IDR picture, after all others.
        let poc = match header.idr && self.open.is_none() {
            true => i32::MAX,
            false => order_count.frame(),
        };
        found.sort_by_key(|e| e.poc().abs_diff(poc));
        let parities = match header.parity() {
            None => vec![None],
            // The other field helps when that fits better to what is known.
            Some(parity) => vec![Some(parity), Some(1 - parity)],
        };
        let mut references: Vec<Reference> = Vec::new();
        for entry in found {
            for &parity in &parities {
                let reference = Item { entry, parity }.reference();
                references.extend(reference.filter(|r| references.iter().all(|o| o.id != r.id)));
            }
        }
        references
    }

    fn is_of(&self, entry: &Entry, quality: Quality) -> bool {
        match (quality, entry.is_base) {
            (Quality::Full, is_base) => !is_base,
            (_, true) => true,
            (Quality::Base, false) => false,
            (Quality::BaseIfAny, false) => self
                .base_place(entry.id)
                .is_none_or(|place| !self.entries[place].is_reference()),
        }
    }

    /// Where the reference base picture of a frame is.
    fn base_place(&self, id: u32) -> Option<usize> {
        self.entries.iter().position(|e| e.is_base && e.id == id)
    }

    /// The frames in the buffer, or all fields if the current picture is a
    /// field.
    fn items(&self, header: &SliceHeader, quality: Quality) -> impl Iterator<Item = Item<'_>> {
        let parities: &[_] = match header.field_pic_flag {
            false => &[None],
            true => &[Some(0), Some(1)],
        };
        let items = |entry| parities.iter().map(move |&parity| Item { entry, parity });
        let entries = self.entries.iter();
        entries
            .filter(move |entry| self.is_of(entry, quality))
            .flat_map(items)
    }

    /// The short-term reference picture with a certain `PicNum`.
    fn short_term(
        &self,
        sps: &Sps,
        header: &SliceHeader,
        number: i64,
        quality: Quality,
    ) -> Option<Item<'_>> {
        self.items(header, quality).find(|item| {
            let wrap = i64::from(item.entry.frame_num_wrap(header.frame_num, sps));
            item.marking() == Marking::ShortTerm && item.number(wrap, header.parity()) == number
        })
    }

    /// The long-term reference picture with a certain `LongTermPicNum`.
    fn long_term(&self, header: &SliceHeader, number: u32, quality: Quality) -> Option<Item<'_>> {
        self.items(header, quality)
            .find(|item| match item.marking() {
                Marking::LongTerm(index) => {
                    item.number(index.into(), header.parity()) == i64::from(number)
                }
                _ => false,
            })
    }

    /// Stores a picture whose slices have all arrived: updates the reference
    /// marking and outputs the frames whose turn it is. If it is the first one
    /// of a frame of another view than the first, this returns that frame.
    pub fn finish_picture(
        &mut self,
        sps: &Sps,
        header: &SliceHeader,
        mut order_count: OrderCount,
        decoded: Decoded,
    ) -> Option<Frame> {
        let mut frame_of_other_view = None;
        let is_second = self.open.is_some();
        let mut frame_num = header.frame_num;
        let kept = usize::from(is_second);
        self.apply_base_operations(sps, header, &decoded.base.operations);
        let marking = match &header.dec_ref_pic_marking {
            RefPicMarking::NotReference => Marking::Unused,
            RefPicMarking::Idr {
                long_term_reference_flag,
                ..
            } => {
                if !is_second {
                    // `no_output_of_prior_pics_flag` is ignored: it allows
                    // frames to be dropped, and nothing is gained by that here.
                    self.output_all();
                    self.entries.clear();
                }
                if *long_term_reference_flag {
                    Marking::LongTerm(0)
                } else {
                    Marking::ShortTerm
                }
            }
            RefPicMarking::SlidingWindow => {
                self.slide_window(sps, frame_num, kept, 0);
                Marking::ShortTerm
            }
            RefPicMarking::Adaptive(operations) => {
                let marking = self.apply_operations(sps, header, operations);
                if operations.contains(&MarkingOperation::UnmarkAll) {
                    // From here on the picture counts as the first one.
                    self.output_all();
                    self.recovery.restart_counts();
                    frame_num = 0;
                    let poc = order_count.frame();
                    order_count.top = order_count.top.wrapping_sub(poc);
                    order_count.bottom = order_count.bottom.wrapping_sub(poc);
                    self.previous = Some(Previous {
                        poc_lsb: order_count.top,
                        ..Previous::default()
                    });
                }
                // Does nothing unless the operations left too many.
                self.slide_window(sps, frame_num, kept, 0);
                marking
            }
        };

        let Decoded {
            frame,
            field,
            show,
            timestamp,
            timing,
            messages,
            number,
            view_id,
            views,
            base,
        } = decoded;
        if show {
            self.grey = None;
        }
        let poc = [order_count.top, order_count.bottom];
        match (header.parity(), self.entries.last_mut()) {
            (Some(parity), Some(entry)) if is_second => {
                entry.marking[parity] = marking;
                entry.poc[parity] = Some(poc[parity]);
                entry.fields[parity] = field;
                entry.is_empty &= !show;
                if let Some(frame) = &mut entry.waiting {
                    frame.messages.extend(messages);
                    // The first field can have been lost.
                    frame.views.extend(views);
                }
            }
            (parity, _) => {
                let scan = self.scan(sps, header, order_count, timing);
                let is_there = |field: usize| parity.is_none_or(|parity| parity == field);
                let mut fields = [None, None];
                if let Some(parity) = parity {
                    fields[parity] = field;
                }
                let mut waiting = Some(Frame {
                    picture: frame.clone(),
                    crop: sps.crop,
                    timestamp,
                    display: Display::new(sps, scan),
                    messages,
                    forgiven: Damage::NONE,
                    view_id,
                    views,
                });
                if self.is_other_view {
                    frame_of_other_view = waiting.take();
                }
                self.entries.push(Entry {
                    id: self.next_id,
                    frame_num,
                    marking: [0, 1].map(|field| match is_there(field) {
                        true => marking,
                        false => Marking::Unused,
                    }),
                    poc: [0, 1].map(|field| is_there(field).then_some(poc[field])),
                    fills_gap: false,
                    damage: Damage::NONE,
                    loss: Damage::within(number),
                    picture: Some(frame),
                    fields,
                    is_empty: !show,
                    is_other_view: false,
                    is_base: false,
                    waiting,
                });
                self.next_id = self.next_id.wrapping_add(1);
            }
        }
        if let (Some(picture), true) = (base.picture, marking != Marking::Unused) {
            self.add_base(sps, header.parity(), marking, picture);
        }
        self.open = (header.field_pic_flag && !is_second).then_some(Open {
            is_reference: header.nal_ref_idc != 0,
            is_idr: header.idr,
        });
        if self.open.is_none() {
            self.output(sps);
        }
        frame_of_other_view
    }

    /// How to show a frame, given its only or first picture. Which field comes
    /// first is a guess, for the case that both have the same order count.
    fn scan(
        &mut self,
        sps: &Sps,
        header: &SliceHeader,
        order_count: OrderCount,
        timing: Option<PictureTiming>,
    ) -> Scan {
        let has_fields = header.field_pic_flag || sps.mb_adaptive_frame_field_flag;
        let is_interlaced = match timing {
            Some(timing) if timing.is_interlaced.is_some() => timing.is_interlaced,
            _ if header.field_pic_flag => Some(true),
            Some(timing) => match timing.pic_struct {
                // Two fields one after the other. This is said of interlaced
                // video, but also of films in between of the next kind.
                3 | 4 => has_fields.then_some(true),
                // Whole frames, or three fields, which stretch films from 24 to
                // 30 frames per second.
                _ => Some(false),
            },
            None if has_fields => Some(true),
            None => {
                let is_whole = sps.frame_mbs_only_flag || order_count.top == order_count.bottom;
                is_whole.then_some(false)
            }
        };
        // Interlaced video can have single frames that are coded as a whole, and
        // they do not always tell. Then they are like those before them.
        self.shows_fields = is_interlaced.or(self.shows_fields);
        let bottom_first = match header.parity() {
            Some(parity) => parity == 1,
            None => timing.is_some_and(|timing| matches!(timing.pic_struct, 4 | 6)),
        };
        match (self.shows_fields.unwrap_or(true), bottom_first) {
            (false, _) => Scan::Progressive,
            (true, false) => Scan::TopFieldFirst,
            (true, true) => Scan::BottomFieldFirst,
        }
    }

    /// Outputs the frames whose turn it is after the last one was completed.
    fn output(&mut self, sps: &Sps) {
        if let Some(entry) = self.entries.last_mut().filter(|e| e.is_empty) {
            entry.waiting = None;
        }
        let (capacity, reorder) = output_limits(sps);
        self.remove_unused();
        while self.entries.iter().filter(|e| e.waiting.is_some()).count() > reorder
            || self.entries.iter().filter(|e| !e.is_base).count() > capacity
        {
            if !self.output_first() {
                break;
            }
            self.remove_unused();
        }
    }

    /// Adaptive marking (clause 8.2.5.4). Returns that of the current picture.
    fn apply_operations(
        &mut self,
        sps: &Sps,
        header: &SliceHeader,
        operations: &[MarkingOperation],
    ) -> Marking {
        let (current_number, _) = picture_number(sps, header);
        let mut current = Marking::ShortTerm;
        for &operation in operations {
            // Finds a picture by its difference from the current one.
            let short_term = |dpb: &Dpb, difference: u32| {
                let number = current_number - i64::from(difference);
                dpb.place(dpb.short_term(sps, header, number, Quality::Full)?)
            };
            match operation {
                MarkingOperation::UnmarkShortTerm {
                    difference_of_pic_nums,
                } => {
                    let place = short_term(self, difference_of_pic_nums);
                    self.mark(place, Marking::Unused);
                }
                MarkingOperation::UnmarkLongTerm { long_term_pic_num } => {
                    let item = self.long_term(header, long_term_pic_num, Quality::Full);
                    let place = item.and_then(|item| self.place(item));
                    self.mark(place, Marking::Unused);
                }
                MarkingOperation::ShortTermToLongTerm {
                    difference_of_pic_nums,
                    long_term_frame_idx,
                } => {
                    let place = short_term(self, difference_of_pic_nums);
                    let marking = Marking::LongTerm(long_term_frame_idx);
                    if let Some((index, parity)) = place {
                        self.free_long_term_index(long_term_frame_idx, Some(index));
                        // The reference base picture goes with it.
                        if let Some(base) = self.base_place(self.entries[index].id) {
                            for (field, old) in self.entries[base].marking.iter_mut().enumerate() {
                                let is_meant = parity.is_none_or(|parity| parity == field);
                                if is_meant && *old == Marking::ShortTerm {
                                    *old = marking;
                                }
                            }
                        }
                    }
                    self.mark(place, marking);
                }
                MarkingOperation::SetMaxLongTermIndex(max) => {
                    self.unmark(|_, m| match m {
                        Marking::LongTerm(index) => max.is_none_or(|max| index > max),
                        _ => false,
                    });
                }
                MarkingOperation::UnmarkAll => self.unmark(|_, _| true),
                MarkingOperation::CurrentToLongTerm {
                    long_term_frame_idx,
                } => {
                    current = Marking::LongTerm(long_term_frame_idx);
                    let first_field = self.open.map(|_| self.entries.len() - 1);
                    self.free_long_term_index(long_term_frame_idx, first_field);
                }
            }
        }
        current
    }

    /// Clause G.8.2.4.3.
    fn apply_base_operations(
        &mut self,
        sps: &Sps,
        header: &SliceHeader,
        operations: &[BaseOperation],
    ) {
        let (current_number, _) = picture_number(sps, header);
        for &operation in operations {
            let item = match operation {
                BaseOperation::UnmarkShortTerm {
                    difference_of_base_pic_nums,
                } => {
                    let number = current_number - i64::from(difference_of_base_pic_nums);
                    self.short_term(sps, header, number, Quality::Base)
                }
                BaseOperation::UnmarkLongTerm {
                    long_term_base_pic_num,
                } => self.long_term(header, long_term_base_pic_num, Quality::Base),
            };
            let place = item.and_then(|item| self.place(item));
            self.mark(place, Marking::Unused);
        }
    }

    /// Adds the reference base picture of the picture that was added last.
    fn add_base(
        &mut self,
        sps: &Sps,
        parity: Option<usize>,
        marking: Marking,
        (frame, field): (Arc<SharedPicture>, Option<Arc<SharedPicture>>),
    ) {
        let Some(full) = self.entries.last() else {
            return;
        };
        let (id, poc) = (full.id, full.poc);
        if let (Some(parity), Some(place)) = (parity, self.base_place(id)) {
            let entry = &mut self.entries[place];
            entry.marking[parity] = marking;
            entry.poc = poc;
            entry.fields[parity] = field;
            return;
        }
        let frame_num = full.frame_num;
        self.slide_window(sps, frame_num, 1, 1);
        let Some(full) = self.entries.last() else {
            return;
        };
        let is_there = |field: usize| parity.is_none_or(|parity| parity == field);
        let mut entry = Entry {
            marking: [0, 1].map(|field| match is_there(field) {
                true => marking,
                false => Marking::Unused,
            }),
            picture: Some(frame),
            fields: [None, None],
            is_base: true,
            waiting: None,
            ..full.clone()
        };
        if let Some(parity) = parity {
            entry.fields[parity] = field;
        }
        // The last place is for the one that a second field can complete.
        self.entries.insert(self.entries.len() - 1, entry);
    }

    /// Where a picture is: the index of its entry and its parity.
    fn place(&self, item: Item) -> Option<(usize, Option<usize>)> {
        let is_same = |entry: &Entry| std::ptr::eq(entry, item.entry);
        Some((self.entries.iter().position(is_same)?, item.parity))
    }

    /// Changes the marking of a picture, if there is one.
    fn mark(&mut self, place: Option<(usize, Option<usize>)>, marking: Marking) {
        match place {
            Some((index, None)) => self.entries[index].marking = [marking; 2],
            Some((index, Some(parity))) => self.entries[index].marking[parity] = marking,
            None => {}
        }
    }

    /// Takes a `LongTermFrameIdx` away from all frames but the one in entry
    /// `except`, whose other field can have the same.
    fn free_long_term_index(&mut self, long_term_index: u32, except: Option<usize>) {
        let base = except.and_then(|index| self.base_place(self.entries[index].id));
        self.unmark(|index, m| {
            Some(index) != except && Some(index) != base && m == Marking::LongTerm(long_term_index)
        });
    }

    /// Unmarks fields, given the index of their entry and their marking.
    fn unmark(&mut self, test: impl Fn(usize, Marking) -> bool) {
        for (index, entry) in self.entries.iter_mut().enumerate() {
            for marking in entry.marking.iter_mut().filter(|m| test(index, **m)) {
                *marking = Marking::Unused;
            }
        }
    }

    /// Makes room for one more reference by dropping the oldest short-term
    /// ones (clause 8.2.5.3). The last `kept` entries stay in any case. That is
    /// for a first field, which has its place already and shares it with the
    /// second. `more` is how many others need room.
    fn slide_window(&mut self, sps: &Sps, frame_num: u32, kept: usize, more: usize) {
        let count = self.entries.len() - kept;
        let others = &mut self.entries[..count];
        let max = max_references(sps).saturating_sub(more).max(1);
        while others.iter().filter(|e| e.is_reference()).count() >= max {
            let references = others.iter_mut().filter(|e| e.is_reference());
            // Long-term pictures only go when damage left nothing else.
            // Reference base pictures go before the full ones.
            let oldest = references.min_by_key(|e| match e.is_short_term() {
                true => (false, e.frame_num_wrap(frame_num, sps), !e.is_base),
                false => (true, e.long_term_index().unwrap_or(0) as i32, false),
            });
            if let Some(entry) = oldest {
                entry.marking = [Marking::Unused; 2];
            }
        }
        self.remove_unused();
    }

    fn remove_unused(&mut self) {
        // The second field needs the entry of the first one.
        let open = self.open.and(self.entries.len().checked_sub(1));
        let mut index = 0;
        self.entries.retain(|e| {
            index += 1;
            e.is_reference() || e.waiting.is_some() || open == Some(index - 1)
        });
    }

    /// Outputs the waiting frame that comes first, if there is one.
    fn output_first(&mut self) -> bool {
        let first = self
            .entries
            .iter_mut()
            .filter(|e| e.waiting.is_some())
            .min_by_key(|e| e.poc());
        let frame = first.and_then(|entry| Some((entry.poc, entry.waiting.take()?)));
        match frame {
            Some((poc, mut frame)) => {
                if let [Some(top), Some(bottom)] = poc {
                    frame.display.scan = frame.display.scan.in_order(top, bottom);
                }
                for view in &mut frame.views {
                    view.timestamp = frame.timestamp;
                    view.display.complete(&frame.display);
                }
                self.ready.push_back(frame);
                true
            }
            None => false,
        }
    }

    /// Outputs every waiting frame.
    pub fn output_all(&mut self) {
        while self.output_first() {}
        self.remove_unused();
    }
}

#[cfg(test)]
impl Dpb {
    /// `PicNum` of each short-term and `LongTermPicNum` of each long-term
    /// reference, for making streams that refer to them. Each comes with
    /// whether it is a picture that was really decoded.
    pub fn numbers(&self, sps: &Sps, header: &SliceHeader) -> [Vec<(i64, bool)>; 2] {
        let mut numbers = [Vec::new(), Vec::new()];
        for item in self.items(header, Quality::Full) {
            let exists = item.reference().is_some_and(|r| !r.damage.is_some());
            let wrap = item.entry.frame_num_wrap(header.frame_num, sps);
            let (list, number) = match item.marking() {
                Marking::Unused => continue,
                Marking::ShortTerm => (0, i64::from(wrap)),
                Marking::LongTerm(index) => (1, i64::from(index)),
            };
            numbers[list].push((item.number(number, header.parity()), exists));
        }
        numbers
    }

    /// For each reference its `frame_num` and the marking of its fields: `None`
    /// for unused ones, -1 for short-term ones, or else the long-term index.
    /// If a second field is due, the frame of the first one comes last,
    /// whatever its marking is.
    pub fn marks(&self) -> Vec<(u32, [Option<i32>; 2])> {
        let last = self.entries.len().wrapping_sub(1);
        let entries = self.entries.iter().enumerate();
        entries
            .filter(|(i, entry)| entry.is_reference() || (*i == last && self.open.is_some()))
            .map(|(_, entry)| {
                let marks = entry.marking.map(|marking| match marking {
                    Marking::Unused => None,
                    Marking::ShortTerm => Some(-1),
                    Marking::LongTerm(index) => Some(index as i32),
                });
                (entry.frame_num, marks)
            })
            .collect()
    }

    /// Whether the second field of a frame is due.
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    pub fn apply(&mut self, sps: &Sps, header: &SliceHeader, operation: MarkingOperation) {
        self.apply_operations(sps, header, &[operation]);
    }

    /// Whether two reference pictures have the same `frame_num`.
    pub fn shares_frame_num(&self) -> bool {
        let references = self.entries.iter().filter(|e| e.is_reference());
        let mut numbers: Vec<_> = references.map(|entry| entry.frame_num).collect();
        numbers.sort();
        numbers.windows(2).any(|pair| pair[0] == pair[1])
    }
}

/// Turns lists of frames into the initial reference list for a frame or for a
/// field of a certain parity.
fn initial_list<'a>(
    short_term: &[Item<'a>],
    long_term: &[Item<'a>],
    parity: Option<usize>,
) -> Vec<Item<'a>> {
    match parity {
        None => [short_term, long_term].concat(),
        Some(parity) => {
            let mut list = alternate_fields(short_term, parity, false);
            list.extend(alternate_fields(long_term, parity, true));
            list
        }
    }
}

/// Clause 8.2.4.2.5: takes the fields of frames in turn, first one of the
/// parity `first`, then one of the other. When one kind runs out, the rest of
/// the other kind follows.
fn alternate_fields<'a>(frames: &[Item<'a>], first: usize, is_long_term: bool) -> Vec<Item<'a>> {
    let mut fields = [first, 1 - first].map(|parity| {
        let fields = frames.iter().map(move |frame| Item {
            entry: frame.entry,
            parity: Some(parity),
        });
        fields
            .filter(|field| {
                field.marking() != Marking::Unused && field.is_long_term() == is_long_term
            })
            .peekable()
    });
    let mut out = Vec::new();
    let mut turn = 0;
    loop {
        if fields[turn].peek().is_none() {
            turn = 1 - turn;
            out.extend(&mut fields[turn]);
            return out;
        }
        out.extend(fields[turn].next());
        turn = 1 - turn;
    }
}

/// `CurrPicNum` and `MaxPicNum`.
pub(crate) fn picture_number(sps: &Sps, header: &SliceHeader) -> (i64, i64) {
    let (frame_num, max) = (i64::from(header.frame_num), 1 << sps.log2_max_frame_num);
    match header.field_pic_flag {
        false => (frame_num, max),
        true => (2 * frame_num + 1, 2 * max),
    }
}

fn max_references(sps: &Sps) -> usize {
    usize::from(sps.max_num_ref_frames).max(1)
}

/// How many frames the buffer holds, and how many of them can be waiting for
/// one that comes before them.
fn output_limits(sps: &Sps) -> (usize, usize) {
    /// `MaxDpbMbs` (Table A-1).
    const MAX_DPB_MBS: [(u8, u32); 13] = [
        (10, 396),
        (11, 900),
        (20, 2376),
        (21, 4752),
        (30, 8100),
        (31, 18_000),
        (32, 20_480),
        (41, 32_768),
        (42, 34_816),
        (50, 110_400),
        (52, 184_320),
        (62, 696_320),
        (u8::MAX, u32::MAX),
    ];
    let restriction = sps.vui.as_ref().and_then(|v| v.bitstream_restriction);
    let capacity = match restriction {
        Some(r) => r.max_dec_frame_buffering,
        None => {
            let limit = MAX_DPB_MBS
                .iter()
                .find(|(level, _)| sps.level_idc <= *level);
            let frame = sps.pic_width_in_mbs * sps.frame_height_in_mbs();
            (limit.map_or(u32::MAX, |(_, mbs)| *mbs) / frame).min(16)
        }
    };
    let capacity = (capacity as usize).max(max_references(sps));
    let reorder = match restriction {
        Some(r) => r.max_num_reorder_frames as usize,
        None if sps.pic_order_cnt == PicOrderCntType::DecodingOrder => 0,
        None => capacity,
    };
    (capacity, reorder)
}
