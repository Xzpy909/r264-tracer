//! The decoded picture buffer: picture order counts (clause 8.2.1), reference
//! lists (8.2.4), reference marking (8.2.5) and output order (C.4).

use std::collections::VecDeque;
use std::sync::Arc;

use crate::frame::Frame;
use crate::sample::BitDepths;
use crate::shared::SharedPicture;
use crate::slice::{ListModification, MarkingOperation, RefPicMarking, SliceHeader, SliceType};
use crate::slice_context::ReferenceLists;
use crate::sps::{PicOrderCntType, Sps};

/// A picture that inter prediction can read from.
#[derive(Clone)]
pub(crate) struct Reference {
    /// Tells pictures apart, whatever their place in a list.
    pub id: u32,
    pub picture: Arc<SharedPicture>,
    pub poc: i32,
    pub is_long_term: bool,
    /// Whether it stands in for a picture that is missing.
    pub damaged: bool,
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

#[derive(Clone)]
struct Entry {
    frame_num: u32,
    marking: Marking,
    poc: i32,
    /// Whether it stands for a skipped value of `frame_num`.
    fills_gap: bool,
    /// `None` for a missing frame that nothing can stand in for.
    reference: Option<Reference>,
    /// Whether there is nothing to see in it, because it was lost before any
    /// other picture was there.
    is_empty: bool,
    /// The frame until it has been output.
    waiting: Option<Frame>,
}

/// Picture order counts of the two fields of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OrderCount {
    top: i32,
    bottom: i32,
}

impl OrderCount {
    pub fn frame(self) -> i32 {
        self.top.min(self.bottom)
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

#[derive(Clone, Default)]
pub(crate) struct Dpb {
    entries: Vec<Entry>,
    /// Coded size of the pictures in the buffer.
    size_in_mbs: (u32, u32),
    bit_depths: BitDepths,
    /// `None` until the first picture.
    previous: Option<Previous>,
    next_id: u32,
    ready: VecDeque<Frame>,
}

impl Dpb {
    /// The next frame in output order, unless it is still being decoded.
    pub fn next_frame(&mut self) -> Option<Frame> {
        let is_complete = self.ready.front()?.picture.is_complete();
        is_complete.then(|| self.ready.pop_front())?
    }

    /// Prepares for a new picture and derives its picture order count.
    pub fn start_picture(&mut self, sps: &Sps, header: &SliceHeader) -> OrderCount {
        let size = (sps.pic_width_in_mbs, sps.frame_height_in_mbs());
        if (self.size_in_mbs, self.bit_depths) != (size, sps.bit_depths()) {
            // Only an IDR picture may change these. Its predecessors are
            // of no more use then, and neither are they without one.
            self.output_all();
            self.entries.clear();
            self.size_in_mbs = size;
            self.bit_depths = sps.bit_depths();
        }
        if header.idr {
            self.previous = Some(Previous::default());
        } else {
            self.fill_frame_num_gap(sps, header);
        }
        self.order_count(sps, header)
    }

    /// Adds "non-existing" frames for skipped values of `frame_num`
    /// (clause 8.2.5.2). Streams that do not allow gaps have lost frames
    /// then, which are treated alike.
    fn fill_frame_num_gap(&mut self, sps: &Sps, header: &SliceHeader) {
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
                ..header.clone()
            };
            let order_count = self.order_count(sps, &missing);
            self.slide_window(sps, missing.frame_num);
            let newest = self.entries.iter().filter_map(|e| e.reference.as_ref());
            let stand_in = newest.max_by_key(|r| r.id).cloned();
            self.entries.push(Entry {
                frame_num: missing.frame_num,
                marking: Marking::ShortTerm,
                poc: order_count.frame(),
                fills_gap: true,
                reference: stand_in.map(|r| Reference { damaged: true, ..r }),
                is_empty: false,
                waiting: None,
            });
        }
        // The value in the header is not theirs.
        self.previous = self.previous.map(|p| Previous {
            poc_msb: previous.poc_msb,
            poc_lsb: previous.poc_lsb,
            ..p
        });
    }

    /// Clause 8.2.1, for frames.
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
                let top = expected.wrapping_add(header.delta_pic_order_cnt[0]);
                OrderCount {
                    top,
                    bottom: top
                        .wrapping_add(*offset_for_top_to_bottom_field)
                        .wrapping_add(header.delta_pic_order_cnt[1]),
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
    ) -> ReferenceLists {
        let poc = order_count.frame();
        let max_pic_num = 1i32 << sps.log2_max_frame_num;
        let mut short_term: Vec<_> = self.with_marking(|m| m == Marking::ShortTerm).collect();
        let mut long_term: Vec<_> = self
            .with_marking(|m| matches!(m, Marking::LongTerm(_)))
            .collect();
        long_term.sort_by_key(|e| match e.marking {
            Marking::LongTerm(index) => index,
            _ => 0,
        });

        let initial = match header.slice_type {
            // Clause 8.2.4.2.1: from the newest picture to the oldest.
            SliceType::P | SliceType::Sp => {
                short_term.sort_by_key(|e| -pic_num(e, header.frame_num, max_pic_num));
                short_term.extend(long_term);
                [short_term, Vec::new()]
            }
            // Clause 8.2.4.2.3: list 0 starts with the pictures shown before
            // the current one and list 1 with those after it, nearest first.
            SliceType::B => {
                if matches!(sps.pic_order_cnt, PicOrderCntType::Lsb { .. }) {
                    // Their picture order count is not known.
                    short_term.retain(|e| !e.fills_gap);
                }
                short_term.sort_by_key(|e| e.poc);
                let split = short_term.partition_point(|e| e.poc < poc);
                let (before, after) = short_term.split_at(split);
                let before = || before.iter().rev();
                let list_0: Vec<_> = before().chain(after).chain(&long_term).copied().collect();
                let mut list_1: Vec<_> = after
                    .iter()
                    .chain(before())
                    .chain(&long_term)
                    .copied()
                    .collect();
                let is_same = list_0
                    .iter()
                    .zip(&list_1)
                    .all(|(a, b)| std::ptr::eq(*a, *b));
                if list_1.len() > 1 && is_same {
                    list_1.swap(0, 1);
                }
                [list_0, list_1]
            }
            SliceType::I | SliceType::Si => return [Vec::new(), Vec::new()],
        };
        let mut lists = [Vec::new(), Vec::new()];
        for (list, initial) in initial.into_iter().enumerate() {
            if list == 0 || header.slice_type == SliceType::B {
                lists[list] = self.modified_list(header, order_count, list, initial, max_pic_num);
            }
        }
        lists
    }

    /// Applies the modifications in the slice header to an initial list.
    fn modified_list(
        &self,
        header: &SliceHeader,
        order_count: OrderCount,
        list: usize,
        initial: Vec<&Entry>,
        max_pic_num: i32,
    ) -> Vec<Option<Reference>> {
        let active = usize::from(header.num_ref_idx_active[list]);
        let modifications = &header.ref_pic_list_modification[list];
        let mut list: Vec<Option<&Entry>> = initial.into_iter().map(Some).collect();
        list.resize(active, None);

        // Modifications (clause 8.2.4.3).
        let mut predicted = header.frame_num as i32;
        for (index, command) in modifications.iter().enumerate() {
            let wrap = |n: i64| n.rem_euclid(i64::from(max_pic_num)) as i32;
            let found = match *command {
                ListModification::LongTerm { long_term_pic_num } => self
                    .with_marking(|m| m == Marking::LongTerm(long_term_pic_num))
                    .next(),
                ListModification::Subtract(n) | ListModification::Add(n) => {
                    let n = i64::from(n);
                    let subtract = matches!(command, ListModification::Subtract(_));
                    predicted = wrap(i64::from(predicted) + if subtract { -n } else { n });
                    let wanted = if predicted > header.frame_num as i32 {
                        predicted - max_pic_num
                    } else {
                        predicted
                    };
                    self.with_marking(|m| m == Marking::ShortTerm)
                        .find(|e| pic_num(e, header.frame_num, max_pic_num) == wanted)
                }
            };
            if index >= active {
                break;
            }
            // The picture moves here from its later place, if it has one.
            let later = list[index..].iter().position(|e| match (e, found) {
                (Some(e), Some(found)) => std::ptr::eq(*e, found),
                _ => false,
            });
            list.remove(later.map_or(active - 1, |at| index + at));
            list.insert(index, found);
        }
        // Where a picture is missing, the nearest one stands in for it.
        let stand_in = match list.iter().any(|entry| entry.is_none()) {
            true => self.nearest(header, order_count).first().copied(),
            false => None,
        };
        list.into_iter()
            .map(|entry| {
                let Some(entry) = entry else {
                    return stand_in.map(|r| Reference {
                        damaged: true,
                        ..r.clone()
                    });
                };
                Some(Reference {
                    poc: entry.poc,
                    is_long_term: entry.marking != Marking::ShortTerm,
                    ..entry.reference.clone()?
                })
            })
            .collect()
    }

    /// The pictures in the buffer that show something, from the one shown
    /// closest to the current picture to the one that is furthest away.
    pub fn nearest(&self, header: &SliceHeader, order_count: OrderCount) -> Vec<&Reference> {
        let entries = self.entries.iter().filter(|e| !e.fills_gap && !e.is_empty);
        let mut found: Vec<_> = entries
            .filter_map(|e| Some((e.poc, e.reference.as_ref()?)))
            .collect();
        // Counting starts again with an IDR picture, after all others.
        let poc = match header.idr {
            true => i32::MAX,
            false => order_count.frame(),
        };
        found.sort_by_key(|(other, _)| other.abs_diff(poc));
        found.into_iter().map(|(_, reference)| reference).collect()
    }

    fn with_marking(&self, test: impl Fn(Marking) -> bool) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(move |e| test(e.marking))
    }

    /// Stores a picture whose slices have all arrived: updates the reference marking and outputs
    /// the frames whose turn it is.
    ///
    /// `show` is false for a picture that is not worth output.
    pub fn finish_picture(
        &mut self,
        sps: &Sps,
        header: &SliceHeader,
        mut order_count: OrderCount,
        picture: Arc<SharedPicture>,
        show: bool,
        timestamp: Option<i64>,
    ) {
        let mut frame_num = header.frame_num;
        let marking = match &header.dec_ref_pic_marking {
            RefPicMarking::NotReference => Marking::Unused,
            RefPicMarking::Idr {
                long_term_reference_flag,
                ..
            } => {
                // `no_output_of_prior_pics_flag` is ignored: it allows frames
                // to be dropped, and nothing is gained by that here.
                self.output_all();
                self.entries.clear();
                if *long_term_reference_flag {
                    Marking::LongTerm(0)
                } else {
                    Marking::ShortTerm
                }
            }
            RefPicMarking::SlidingWindow => {
                self.slide_window(sps, frame_num);
                Marking::ShortTerm
            }
            RefPicMarking::Adaptive(operations) => {
                let marking = self.apply_operations(sps, header, operations);
                if operations.contains(&MarkingOperation::UnmarkAll) {
                    // From here on the picture counts as the first one.
                    self.output_all();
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
                self.slide_window(sps, frame_num);
                marking
            }
        };

        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.entries.push(Entry {
            frame_num,
            marking,
            poc: order_count.frame(),
            fills_gap: false,
            reference: Some(Reference {
                id,
                picture: picture.clone(),
                poc: order_count.frame(),
                is_long_term: false,
                damaged: false,
            }),
            is_empty: !show,
            waiting: show.then_some(Frame {
                picture,
                crop: sps.crop,
                timestamp,
            }),
        });

        let (capacity, reorder) = output_limits(sps);
        self.remove_unused();
        while self.entries.iter().filter(|e| e.waiting.is_some()).count() > reorder
            || self.entries.len() > capacity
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
        let max_pic_num = 1i32 << sps.log2_max_frame_num;
        let mut current = Marking::ShortTerm;
        for &operation in operations {
            let short_term = |entries: &[Entry], difference: u32| {
                let wanted = i64::from(header.frame_num) - i64::from(difference);
                entries.iter().position(|e| {
                    e.marking == Marking::ShortTerm
                        && i64::from(pic_num(e, header.frame_num, max_pic_num)) == wanted
                })
            };
            match operation {
                MarkingOperation::UnmarkShortTerm {
                    difference_of_pic_nums,
                } => {
                    if let Some(i) = short_term(&self.entries, difference_of_pic_nums) {
                        self.entries[i].marking = Marking::Unused;
                    }
                }
                MarkingOperation::UnmarkLongTerm { long_term_pic_num } => {
                    self.unmark(|m| m == Marking::LongTerm(long_term_pic_num));
                }
                MarkingOperation::ShortTermToLongTerm {
                    difference_of_pic_nums,
                    long_term_frame_idx,
                } => {
                    let marking = Marking::LongTerm(long_term_frame_idx);
                    if let Some(i) = short_term(&self.entries, difference_of_pic_nums) {
                        self.unmark(|m| m == marking);
                        self.entries[i].marking = marking;
                    }
                }
                MarkingOperation::SetMaxLongTermIndex(max) => {
                    self.unmark(|m| match m {
                        Marking::LongTerm(index) => max.is_none_or(|max| index > max),
                        _ => false,
                    });
                }
                MarkingOperation::UnmarkAll => self.unmark(|_| true),
                MarkingOperation::CurrentToLongTerm {
                    long_term_frame_idx,
                } => {
                    current = Marking::LongTerm(long_term_frame_idx);
                    self.unmark(|m| m == current);
                }
            }
        }
        current
    }

    fn unmark(&mut self, test: impl Fn(Marking) -> bool) {
        for entry in self.entries.iter_mut().filter(|e| test(e.marking)) {
            entry.marking = Marking::Unused;
        }
    }

    /// Makes room for one more reference by dropping the oldest short-term
    /// ones (clause 8.2.5.3).
    fn slide_window(&mut self, sps: &Sps, frame_num: u32) {
        let max_pic_num = 1i32 << sps.log2_max_frame_num;
        while self.with_marking(|m| m != Marking::Unused).count() >= max_references(sps) {
            let oldest = self
                .entries
                .iter_mut()
                .filter(|e| e.marking != Marking::Unused)
                // Long-term pictures only go when damage left nothing else.
                .min_by_key(|e| match e.marking {
                    Marking::LongTerm(index) => (true, index as i32),
                    _ => (false, pic_num(e, frame_num, max_pic_num)),
                });
            if let Some(entry) = oldest {
                entry.marking = Marking::Unused;
            }
        }
        self.remove_unused();
    }

    fn remove_unused(&mut self) {
        self.entries
            .retain(|e| e.marking != Marking::Unused || e.waiting.is_some());
    }

    /// Outputs the waiting frame that comes first, if there is one.
    fn output_first(&mut self) -> bool {
        let first = self
            .entries
            .iter_mut()
            .filter(|e| e.waiting.is_some())
            .min_by_key(|e| e.poc);
        match first.and_then(|e| e.waiting.take()) {
            Some(frame) => {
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
    /// whether it is a frame that was really decoded.
    pub fn numbers(&self, sps: &Sps, frame_num: u32) -> [Vec<(i32, bool)>; 2] {
        let max_pic_num = 1 << sps.log2_max_frame_num;
        let mut numbers = [Vec::new(), Vec::new()];
        for entry in &self.entries {
            let exists = entry.reference.as_ref().is_some_and(|r| !r.damaged);
            match entry.marking {
                Marking::Unused => {}
                Marking::ShortTerm => {
                    numbers[0].push((pic_num(entry, frame_num, max_pic_num), exists));
                }
                Marking::LongTerm(index) => numbers[1].push((index as i32, exists)),
            }
        }
        numbers
    }

    /// Whether two reference pictures have the same `frame_num`.
    pub fn shares_frame_num(&self) -> bool {
        let references = self.with_marking(|marking| marking != Marking::Unused);
        let mut numbers: Vec<_> = references.map(|entry| entry.frame_num).collect();
        numbers.sort();
        numbers.windows(2).any(|pair| pair[0] == pair[1])
    }
}

/// `PicNum` of a short-term frame, which equals `FrameNumWrap`.
fn pic_num(entry: &Entry, frame_num: u32, max_pic_num: i32) -> i32 {
    if entry.frame_num > frame_num {
        entry.frame_num as i32 - max_pic_num
    } else {
        entry.frame_num as i32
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
