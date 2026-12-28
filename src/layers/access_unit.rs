//! Which layers of a moment are decoded, and what they refer to.
//!
//! The slices of all layers are collected first. Only when they are all there it
//! is known which one is the highest, and only its pictures are decoded in
//! full. Of the lowest layer, later pictures also need the motion.

use std::sync::Arc;

use super::geometry::{Area, Relation, Shape};
use super::header::LayerSlice;
use super::picture::{AnySlice, Layer, shape_of};
use crate::deblock::Rules;
use crate::dpb::{Base, Decoded, Dpb, OrderCount, OtherViews, Quality};
use crate::error::{Error, Result};
use crate::job::{HalfFrame, Slice};
use crate::nal::LayerHeader;
use crate::picture::{Macroblock, Picture};
use crate::pps::Pps;
use crate::recovery::{Damage, Trust};
use crate::sample::Planes;
use crate::shared::{Outcome, Publisher, SharedPicture};
use crate::slice::{RefPicMarking, SliceHeader, SliceType};
use crate::slice_context::{ReferenceLists, SliceContext};
use crate::slice_groups::GroupMap;
use crate::sps::{PicOrderCntType, Sps};

/// A slice that waits for the others of its moment.
pub(crate) struct Pending {
    pub header: SliceHeader,
    pub layer: LayerSlice,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub rbsp: Vec<u8>,
    /// Position of the slice data in bits.
    pub start: usize,
}

impl Pending {
    fn layer_header(&self) -> &LayerHeader {
        &self.layer.header
    }

    /// `DQId`
    fn number(&self) -> u8 {
        self.layer.header.number()
    }

    /// Whether another slice, which came later, belongs to another moment.
    fn is_before(&self, next: &Pending) -> bool {
        if next.number() == self.number() {
            return !self.header.same_picture(&next.header)
                || self.header.idr != next.header.idr
                || !Arc::ptr_eq(&self.sps, &next.sps);
        }
        let bits = |sps: &Sps| match sps.pic_order_cnt {
            PicOrderCntType::Lsb {
                log2_max_pic_order_cnt_lsb,
            } => Some(log2_max_pic_order_cnt_lsb),
            _ => None,
        };
        let bits = [bits(&self.sps), bits(&next.sps)];
        // Progressive layers can count frames, and interlaced ones fields.
        let is_other_count = bits[0].is_some()
            && self.sps.frame_mbs_only_flag == next.sps.frame_mbs_only_flag
            && bits[0] == bits[1]
            && self.header.pic_order_cnt_lsb != next.header.pic_order_cnt_lsb;
        next.number() < self.number() || is_other_count
    }
}

/// What there is of a layer below the one that is shown.
#[derive(Default)]
struct Lower {
    /// Its pictures have motion only, and only in the lowest layer.
    dpb: Dpb,
    half: Option<(HalfFrame, Arc<Sps>)>,
}

/// What is known about SVC streams between their pictures.
#[derive(Default)]
pub(crate) struct Layers {
    /// Slices of the current moment.
    pending: Vec<Pending>,
    /// `dependency_id` of the layer that is shown.
    target: Option<u8>,
    /// The parameters of its pictures.
    sps: Option<Arc<Sps>>,
    /// The layers below it.
    lower: Vec<Lower>,
    /// The first field of a reference base picture.
    base_half: Option<(HalfFrame, Arc<Sps>)>,
}

/// The layers of a picture, ready to be decoded.
pub(crate) struct LayerJob {
    /// `dependency_id` of the layer that is shown.
    target: u8,
    slices: Vec<AnySlice>,
    /// The slices of each layer that is needed, from the lowest one.
    chain: Vec<Vec<usize>>,
    /// The motion of the lowest layer, if that is not the one that is shown.
    motion: Option<LowestLayer>,
    /// The slices of the lowest layer.
    lowest: Vec<usize>,
    /// Whether something is missing that another layer is predicted from.
    is_incomplete: bool,
    /// For the picture without the refinements of higher quality.
    base: Option<(Publisher, Option<HalfFrame>)>,
}

struct LowestLayer {
    publisher: Publisher,
    half: Option<HalfFrame>,
}

/// Completes a frame if a picture is its second field, or starts one if it is
/// the first. Returns the frame and, for the second field, the other one.
pub(crate) fn pair_fields(
    half: &mut Option<(HalfFrame, Arc<Sps>)>,
    picture: &Arc<SharedPicture>,
    header: &SliceHeader,
    sps: &Arc<Sps>,
    number: u64,
) -> (Option<Arc<SharedPicture>>, Option<HalfFrame>) {
    if let Some((half, _)) = half.take() {
        return (Some(half.frame.picture().clone()), Some(half));
    }
    let Some(parity) = header.parity() else {
        return (None, None);
    };
    let size = (picture.width, picture.height * 2);
    let joined = Arc::new(SharedPicture::new(size, picture.format, false, true));
    *half = Some((
        HalfFrame {
            frame: Publisher::new(joined.clone(), Damage::within(number)),
            field: picture.clone(),
            parity,
        },
        sps.clone(),
    ));
    (Some(joined), None)
}

impl Layers {
    /// Whether layers can have this format.
    pub fn supports(sps: &Sps) -> bool {
        let format = sps.format();
        sps.chroma_array_type() == 1
            && (format.luma_depth, format.chroma_depth) == (8, 8)
            && !sps.qpprime_y_zero_transform_bypass_flag
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Whether a slice belongs to another moment than those before it.
    pub fn starts_with(&self, slice: &Pending) -> bool {
        let last = self.pending.last();
        // Slices of a layer can only be compared with the first one.
        let same = (self.pending.iter()).find(|other| other.number() == slice.number());
        last.is_some_and(|last| slice.number() < last.number() || last.is_before(slice))
            || same.is_some_and(|same| same.is_before(slice))
    }

    pub fn add(&mut self, slice: Pending) {
        self.pending.push(slice);
    }

    /// Finds out which layer to show, and leaves out what is not needed for it.
    /// Returns the parameters and the header for its picture. `None` stands for a
    /// moment in which it is missing.
    pub fn choose(&mut self) -> Option<(Arc<Sps>, SliceHeader)> {
        let highest = self
            .pending
            .iter()
            .max_by_key(|slice| slice.layer_header().dependency_id)?;
        let layer = highest.layer_header().dependency_id;
        let is_new = self.target.is_none_or(|target| target != layer);
        if is_new && (highest.header.idr || self.target.is_none()) {
            self.target = Some(layer);
            self.sps = None;
            self.lower = (0..layer)
                .map(|place| Lower {
                    dpb: Dpb::for_other_view(1 + usize::from(place)),
                    half: None,
                })
                .collect();
        }
        let slices = self.pending.iter();
        let slice = slices
            .filter(|slice| Some(slice.layer_header().dependency_id) == self.target)
            .min_by_key(|slice| slice.number())?;
        let header = slice.header.clone();
        if slice.layer_header().quality_id == 0 {
            self.sps = Some(slice.sps.clone());
        }
        // Slices of higher quality have other parameters, which would look like the
        // start of another stream if the first ones are lost.
        let sps = self.sps.clone()?;
        let is_alike = Shape::new(&sps, &header) == Shape::new(&slice.sps, &header);
        is_alike.then_some((sps, header))
    }

    /// Forgets the slices of the current moment.
    pub fn clear(&mut self) {
        self.pending.clear();
    }

    /// Completes frames whose second field did not come.
    pub fn close_frames(&mut self) -> Vec<HalfFrame> {
        let mut halves = Vec::new();
        for lower in &mut self.lower {
            if let Some((half, sps)) = lower.half.take() {
                lower.dpb.close_frame(&sps);
                halves.push(half);
            }
        }
        halves.extend(self.base_half.take().map(|(half, _)| half));
        halves
    }

    /// Prepares the slices of the current moment for decoding. `picture` is the
    /// one that is shown, and `dpb` has those before it.
    pub fn prepare(&mut self, picture: &mut Picture, dpb: &Dpb) -> (LayerJob, Base) {
        let target = self.target.unwrap_or(0);
        let mut pending = std::mem::take(&mut self.pending);
        // A redundant slice would only be of use after a loss.
        pending.retain(|slice| {
            slice.header.redundant_pic_cnt == 0 && slice.layer_header().dependency_id <= target
        });
        let has = |number: u8| pending.iter().any(|slice| slice.number() == number);

        // From the highest layer down to one that needs no other.
        let mut chain = Vec::new();
        let mut is_incomplete = false;
        let of_target = pending.iter().map(|slice| slice.number());
        let mut next = of_target.filter(|number| number >> 4 == target).max();
        while let Some(number) = next {
            chain.push(number);
            let below = pending.iter().filter(|slice| slice.number() == number);
            let below = below.filter_map(|slice| {
                let inter_layer = slice.layer.inter_layer.as_ref()?;
                inter_layer.ref_layer_dq_id.or(number.checked_sub(1))
            });
            next = below.max().filter(|&below| below < number);
            if let Some(missing) = next.filter(|&below| !has(below)) {
                // The nearest one may do.
                is_incomplete = true;
                let others = pending.iter().map(|slice| slice.number());
                next = others.filter(|&other| other < missing).max();
            }
        }
        chain.reverse();
        let is_needed = |number: u8| number == 0 || chain.contains(&number);

        let mut order_counts: Vec<Option<(OrderCount, Trust)>> = vec![None; usize::from(target)];
        let mut lists: Vec<(u8, u32, ReferenceLists)> = Vec::new();
        let mut slices: Vec<AnySlice> = Vec::new();
        let mut shapes = vec![None; usize::from(target)];
        shapes.push(Some(Shape::of(picture)));
        for pending in pending {
            let number = pending.number();
            let dependency = usize::from(number >> 4);
            // Which picture it is matters for later ones even if the layer is not
            // needed.
            let is_target = number >> 4 == target;
            let shape = Shape::new(&pending.sps, &pending.header);
            if *shapes[dependency].get_or_insert(shape) != shape {
                // It does not belong here.
                is_incomplete = true;
                continue;
            }
            let started = match self.lower.get_mut(dependency) {
                Some(lower) if !is_target => *order_counts[dependency].get_or_insert_with(|| {
                    let first = &pending.header;
                    if !lower.dpb.completes_frame(&pending.sps, first) {
                        lower.half = None;
                        lower.dpb.close_frame(&pending.sps);
                    }
                    lower.dpb.start_picture(&pending.sps, first, None, None)
                }),
                _ => (picture.order_count, picture.trust),
            };
            if !is_needed(number) && number & 15 > 0 {
                continue;
            }
            let dpb = match is_target {
                true => dpb,
                false => &self.lower[dependency].dpb,
            };
            let result = any_slice(pending, started.0, dpb, &mut lists, &slices);
            is_incomplete |= result.is_err() && chain.contains(&number);
            slices.extend(result);
        }

        let group = |number: u8| -> Vec<usize> {
            let all = slices.iter().enumerate();
            let same = all.filter(|(_, slice)| slice.layer.header.number() == number);
            same.map(|(i, _)| i).collect()
        };
        let mut motion = None;
        for (dependency, started) in order_counts.iter().enumerate() {
            let number = (dependency as u8) << 4;
            let first = slices
                .iter()
                .find(|slice| slice.layer.header.number() == number);
            let (Some(first), Some((order_count, trust))) = (first, started) else {
                continue;
            };
            let header = &first.slice.header;
            let shape = shape_of(first);
            let size = (shape.width as usize, shape.height as usize);
            let shared = SharedPicture::new(size, first.sps.format(), false, !shape.is_progressive);
            let publisher = Publisher::new(Arc::new(shared), Damage::within(trust.number));
            let shared = publisher.picture().clone();
            let _ = shared.area.set(area_of(&slices, number));
            let lower = &mut self.lower[dependency];
            let (frame, half) =
                pair_fields(&mut lower.half, &shared, header, &first.sps, trust.number);
            let decoded = decoded(shared, frame, trust.number, Base::default());
            lower
                .dpb
                .finish_picture(&first.sps, header, *order_count, decoded);
            if dependency == 0 {
                motion = Some(LowestLayer { publisher, half });
            } else {
                // Nothing is ever taken from these pictures. They only show which
                // ones the slices refer to.
                let nothing = vec![Macroblock::new(None); size.0 * size.1 / 256];
                let shared = publisher.picture().clone();
                publisher.publish_motion(nothing, Damage::NONE);
                if let Some(half) = half {
                    half.complete(Some(shared));
                }
            }
        }

        let _ = picture.shared().area.set(area_of(&slices, target << 4));
        // The reference base picture of the layer that is shown.
        let mut base = Base::default();
        let mut base_part = None;
        let first = slices
            .iter()
            .find(|slice| slice.layer.header.number() == target << 4);
        if let Some(first) = first {
            let header = &first.slice.header;
            base.operations = first.layer.base_operations.clone();
            let is_reference = header.dec_ref_pic_marking != RefPicMarking::NotReference;
            if first.layer.store_ref_base_pic_flag && is_reference {
                let shape = shape_of(first);
                let size = (shape.width as usize, shape.height as usize);
                let format = first.sps.format();
                let shared = SharedPicture::new(size, format, false, !shape.is_progressive);
                let number = picture.trust.number;
                let publisher = Publisher::new(Arc::new(shared), Damage::within(number));
                let shared = publisher.picture().clone();
                let _ = shared.area.set(area_of(&slices, target << 4));
                let (frame, half) =
                    pair_fields(&mut self.base_half, &shared, header, &first.sps, number);
                base.picture = Some(match frame {
                    Some(frame) => (frame, Some(shared)),
                    None => (shared, None),
                });
                base_part = Some((publisher, half));
            }
        }
        let job = LayerJob {
            target,
            chain: chain.iter().map(|&number| group(number)).collect(),
            motion,
            lowest: group(0),
            is_incomplete,
            base: base_part,
            slices,
        };
        (job, base)
    }
}

/// What the lower layer covers of the pictures of layer `number`.
fn area_of(slices: &[AnySlice], number: u8) -> Area {
    let same = || {
        slices
            .iter()
            .filter(|slice| slice.layer.header.number() == number)
    };
    let slice = same().find(|slice| slice.layer.inter_layer.is_some());
    let slice = slice.or_else(|| same().next());
    slice.map_or(Area::default(), |slice| {
        Area::new(slice.layer.offsets(), &slice.sps)
    })
}

/// A picture that is not shown, for its buffer.
fn decoded(
    picture: Arc<SharedPicture>,
    frame: Option<Arc<SharedPicture>>,
    number: u64,
    base: Base,
) -> Decoded {
    Decoded {
        field: frame.is_some().then(|| picture.clone()),
        frame: frame.unwrap_or(picture),
        show: true,
        timestamp: None,
        timing: None,
        messages: Vec::new(),
        number,
        view_id: 0,
        views: Vec::new(),
        planes: Vec::new(),
        base,
    }
}

/// Finds what a slice refers to. `lists` are the reference lists of slices
/// before it, with their layer and first macroblock.
fn any_slice(
    pending: Pending,
    order_count: OrderCount,
    dpb: &Dpb,
    lists: &mut Vec<(u8, u32, ReferenceLists)>,
    before: &[AnySlice],
) -> Result<AnySlice> {
    let Pending {
        mut header,
        layer,
        sps,
        pps,
        rbsp,
        start,
    } = pending;
    let number = layer.header.number();
    if layer.base_pred_weight_table_flag {
        // The weights are those of the layer it is predicted from.
        let table = before.iter().rev().find_map(|slice| {
            let is_alike = slice.slice.header.slice_type == header.slice_type;
            let table = slice.slice.header.pred_weight_table.as_ref();
            table.filter(|_| is_alike && slice.layer.header.number() < number)
        });
        let count = |list: usize| usize::from(header.num_ref_idx_active[list]);
        header.pred_weight_table = table
            .filter(|table| (0..2).all(|list| table.weights[list].len() >= count(list)))
            .cloned();
    }
    let references = if layer.header.quality_id == 0 {
        let quality = match layer.header.use_ref_base_pic_flag {
            true => Quality::BaseIfAny,
            false => Quality::Full,
        };
        let views = OtherViews::default();
        let references = dpb.reference_lists(&sps, &header, order_count, &views, quality);
        lists.push((number, header.first_mb_in_slice, references.clone()));
        references
    } else {
        let below = lists.iter().filter(|(other, first, _)| {
            *other == number >> 4 << 4 && *first <= header.first_mb_in_slice
        });
        let below = below.max_by_key(|(_, first, _)| *first);
        let (_, _, lists) = below.ok_or(Error::Invalid("quality_id"))?;
        let is_empty = |list: usize| lists[list].is_empty();
        match header.slice_type {
            SliceType::P if is_empty(0) => return Err(Error::Invalid("slice_type")),
            SliceType::B if is_empty(0) || is_empty(1) => {
                return Err(Error::Invalid("slice_type"));
            }
            _ => lists.clone(),
        }
    };
    let groups = match &pps.slice_groups {
        Some(groups) => Some(GroupMap::new(&sps, groups, &header)?),
        None => None,
    };
    let context = SliceContext::new(&sps, &pps, &header, references, order_count);
    let has_pairs = sps.mb_adaptive_frame_field_flag && !header.field_pic_flag;
    let field_contexts = has_pairs.then(|| Box::new(context.for_fields(order_count)));
    Ok(AnySlice {
        slice: Slice {
            header,
            pps,
            context,
            field_contexts,
            groups,
            rbsp,
            start,
            partitions: None,
        },
        sps,
        layer,
    })
}

impl LayerJob {
    /// Decodes all layers and puts the result in `picture`.
    pub fn run(mut self, picture: &mut Picture) {
        if self.is_incomplete || self.chain.iter().any(|group| group.is_empty()) {
            picture.mark_damaged();
        }
        self.chain.retain(|group| !group.is_empty());
        let slices = &self.slices;
        let started = (picture.order_count, picture.trust);
        let new_picture = |first: &AnySlice| {
            let header = first.slice.header.clone();
            Picture::new(first.sps.clone(), header, started, false)
        };
        let mut current: Option<Layer> = None;
        let mut rules = Rules::default();
        // A slice of the last layer, and whether that one adds to levels.
        let (mut latest, mut added_levels) = (0, false);
        let count = self.chain.len();
        for (i, group) in self.chain.iter().enumerate() {
            let first = &slices[group[0]];
            let header = &first.layer.header;
            let is_last = i + 1 == count;
            let adds_levels = adds_levels(slices, group);
            // What does not fit is not used.
            let relation = current.as_ref().and_then(|current| {
                let mut group = group.iter().map(|&number| &slices[number]);
                let slice = group.find(|slice| slice.layer.inter_layer.is_some())?;
                let shape = Shape::of(&current.picture);
                Relation::new(&slice.layer, &slice.sps, &slice.slice.header, shape).ok()?
            });
            let mut below: Option<Layer> = None;
            let mut layer = match (current.take(), &relation) {
                (Some(mut layer), Some(relation)) if !relation.is_resampled => {
                    if !adds_levels {
                        layer.construct_intra(slices);
                    }
                    rules.is_enlarged = false;
                    match relation.is_shifted() {
                        true => layer.into_larger(new_picture(first), relation),
                        false => layer,
                    }
                }
                (Some(mut lower), Some(relation)) => {
                    lower.construct_for_larger(slices, latest, added_levels, rules, relation);
                    below = Some(lower);
                    rules.is_enlarged = true;
                    Layer::new(new_picture(first))
                }
                _ => {
                    rules.is_enlarged = false;
                    Layer::new(new_picture(first))
                }
            };
            let before = i
                .checked_sub(1)
                .map(|before| &slices[self.chain[before][0]]);
            layer.is_first = before
                .is_none_or(|before| before.layer.header.dependency_id != header.dependency_id);
            let first_slice = layer.picture.slices.len() as u32;
            for &number in group {
                let result = layer.decode_slice(slices, number, relation.as_ref(), below.as_ref());
                if result.is_err() {
                    layer.picture.mark_damaged();
                }
            }
            let (relation, below) = (relation.as_ref(), below.as_ref());
            layer.fill_in(slices, group, first_slice, relation, below, is_last);
            (latest, added_levels) = (group[0], adds_levels);
            if let (Some(below), Some(relation)) = (below, relation) {
                layer.take_from(below, relation);
            }
            if header.number() == 0 {
                publish_motion(&mut self.motion, &layer.picture, picture);
            }
            let is_target = header.dependency_id == self.target;
            let is_base = header.quality_id == 0 && is_target;
            if let Some((publisher, half)) = self.base.take_if(|_| is_base) {
                let mut base = layer.copy();
                base.construct(slices, group[0], adds_levels);
                base.deblock(slices, group[0], adds_levels, rules);
                base.publish(publisher, half);
            }
            if !is_last {
                current = Some(layer);
            } else if is_target {
                layer.construct(slices, group[0], adds_levels);
                layer.deblock(slices, group[0], adds_levels, rules);
                let incomplete = layer.drop_lost();
                picture.take_layer(layer.picture, incomplete);
            }
        }
        // Later pictures can need the motion of the lowest layer even if this one
        // does without that layer.
        if self.chain.iter().all(|group| *group != self.lowest) {
            if let Some(&first) = self.lowest.first() {
                let mut layer = Layer::new(new_picture(&slices[first]));
                for &number in &self.lowest {
                    if layer.decode_slice(slices, number, None, None).is_err() {
                        layer.picture.mark_damaged();
                    }
                }
                layer.fill_in(slices, &self.lowest, 0, None, None, false);
                publish_motion(&mut self.motion, &layer.picture, picture);
            }
        }
    }
}

/// Makes the motion of the lowest layer available to later pictures: as a picture
/// of its own if there is one, or else as that of the picture that is shown.
fn publish_motion(own: &mut Option<LowestLayer>, lowest: &Picture, shown: &mut Picture) {
    let macroblocks = lowest.macroblocks.clone();
    match own.take() {
        Some(LowestLayer { publisher, half }) => {
            let shared = publisher.picture().clone();
            publisher.publish_motion(macroblocks, lowest.whole_damage());
            if let Some(half) = half {
                half.complete(Some(shared));
            }
        }
        None => shown.motion = Some(macroblocks),
    }
}

impl Layer {
    /// Publishes the picture. If it is the second field of a frame, `half` has the
    /// first one.
    fn publish(mut self, mut publisher: Publisher, half: Option<HalfFrame>) {
        let shared = publisher.picture().clone();
        let incomplete = self.drop_lost();
        let macroblocks = std::mem::take(&mut self.picture.macroblocks);
        let missing = macroblocks.iter().filter(|mb| mb.slice.is_none()).count();
        let planes = std::mem::replace(&mut self.picture.planes, Planes::Eight(Default::default()));
        publisher.publish_rest(planes, macroblocks);
        publisher.finish(Outcome {
            missing_macroblocks: missing + incomplete,
            damage: self.picture.whole_damage(),
        });
        if let Some(half) = half {
            half.complete(Some(shared));
        }
    }
}

/// Whether levels and not only coefficients are predicted in a layer
/// (`MaxTCoeffLevelPredFlag`).
fn adds_levels(slices: &[AnySlice], group: &[usize]) -> bool {
    let mut layers = group.iter().map(|&number| &slices[number].layer);
    layers.any(|layer| layer.tcoeff_level_prediction_flag)
}
