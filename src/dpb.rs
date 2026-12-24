//! The decoded picture buffer: picture order counts (clause 8.2.1), reference
//! lists (8.2.4), reference marking (8.2.5) and output order (C.4).

use std::collections::VecDeque;
use std::sync::Arc;

use crate::frame::{Frame, Planes};
use crate::slice::{ListModification, MarkingOperation, RefPicMarking, SliceHeader};
use crate::sps::{PicOrderCntType, Sps};

/// A picture that inter prediction can read from.
#[derive(Debug, Clone)]
pub(crate) struct Reference {
    /// Tells pictures apart, whatever their place in a list.
    pub id: u32,
    pub planes: Arc<Planes>,
    /// Whether some of its samples are known to be wrong.
    pub damaged: bool,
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
    /// `None` for a missing frame that nothing can stand in for.
    reference: Option<Reference>,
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
    fn frame(self) -> i32 {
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
    /// `None` until the first picture.
    previous: Option<Previous>,
    next_id: u32,
    ready: VecDeque<Frame>,
}

impl Dpb {
    /// The next frame in output order.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.ready.pop_front()
    }

    /// Prepares for a new picture and derives its picture order count.
    pub fn start_picture(&mut self, sps: &Sps, header: &SliceHeader) -> OrderCount {
        let size = (sps.pic_width_in_mbs, sps.frame_height_in_mbs());
        if self.size_in_mbs != size {
            // Only an IDR picture may change the size. Its predecessors are
            // of no more use then, and neither are they without one.
            self.output_all();
            self.entries.clear();
            self.size_in_mbs = size;
        }
        if header.idr {
            self.previous = Some(Previous::default());
        } else {
            self.fill_frame_num_gap(sps, header.frame_num);
        }
        self.order_count(sps, header)
    }

    /// Adds "non-existing" frames for skipped values of `frame_num`
    /// (clause 8.2.5.2). Streams that do not allow gaps have lost frames
    /// then, which are treated alike.
    fn fill_frame_num_gap(&mut self, sps: &Sps, frame_num: u32) {
        let Some(mut previous) = self.previous else {
            return;
        };
        let max = 1 << sps.log2_max_frame_num;
        let distance = frame_num.wrapping_sub(previous.ref_frame_num) % max;
        if distance <= 1 {
            return;
        }
        // Earlier ones would leave the buffer again right away.
        let count = (distance - 1).min(max_references(sps) as u32);
        for i in (1..=count).rev() {
            self.slide_window(sps, frame_num);
            let newest = self.entries.iter().filter_map(|e| e.reference.as_ref());
            let stand_in = newest.max_by_key(|r| r.id).cloned();
            self.entries.push(Entry {
                frame_num: frame_num.wrapping_sub(i) % max,
                marking: Marking::ShortTerm,
                poc: 0,
                reference: stand_in.map(|r| Reference { damaged: true, ..r }),
                waiting: None,
            });
        }
        let last = frame_num.wrapping_sub(1) % max;
        if last < previous.frame_num {
            previous.frame_num_offset = previous.frame_num_offset.wrapping_add(max as i32);
        }
        previous.frame_num = last;
        previous.ref_frame_num = last;
        self.previous = Some(previous);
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

    /// Builds reference list 0 of a P slice. Entries without a picture are
    /// `None`.
    pub fn list_0(&self, sps: &Sps, header: &SliceHeader) -> Vec<Option<Reference>> {
        let max_pic_num = 1i32 << sps.log2_max_frame_num;
        let active = usize::from(header.num_ref_idx_active[0]);
        let pic_num = |e: &Entry| pic_num(e, header.frame_num, max_pic_num);

        // Initial order (clause 8.2.4.2.1): short-term pictures from the
        // newest, then long-term pictures by index.
        let mut short_term: Vec<_> = self.with_marking(|m| m == Marking::ShortTerm).collect();
        short_term.sort_by_key(|e| -pic_num(e));
        let mut long_term: Vec<_> = self
            .entries
            .iter()
            .filter_map(|e| match e.marking {
                Marking::LongTerm(index) => Some((index, e)),
                _ => None,
            })
            .collect();
        long_term.sort_by_key(|(index, _)| *index);
        let mut list: Vec<Option<&Entry>> = short_term
            .into_iter()
            .chain(long_term.into_iter().map(|(_, e)| e))
            .map(Some)
            .collect();
        list.resize(active, None);

        // Modifications (clause 8.2.4.3).
        let mut predicted = header.frame_num as i32;
        for (index, command) in header.ref_pic_list_modification[0].iter().enumerate() {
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
                        .find(|e| pic_num(e) == wanted)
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
        list.into_iter()
            .map(|entry| entry?.reference.clone())
            .collect()
    }

    fn with_marking(&self, test: impl Fn(Marking) -> bool) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(move |e| test(e.marking))
    }

    /// Stores a finished picture: updates the reference marking and outputs
    /// the frames whose turn it is.
    ///
    /// `show` is false for a picture that is not worth output.
    pub fn finish_picture(
        &mut self,
        sps: &Sps,
        header: &SliceHeader,
        mut order_count: OrderCount,
        frame: Frame,
        show: bool,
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
            reference: Some(Reference {
                id,
                planes: frame.planes.clone(),
                damaged: frame.is_damaged(),
            }),
            waiting: show.then_some(frame),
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
