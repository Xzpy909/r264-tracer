//! The pictures that others can be predicted from, as the decoder has them.

use std::sync::Arc;

use super::finish::Output;
use super::headers::{SliceKind, SliceStart};
use super::interpolated::Margins;
use super::lookahead::Role;
use super::planner::Planned;
use super::row::Origin;
use super::weights::Graded;
use super::{Common, Profile};
use crate::dpb::Reference;
use crate::recovery::Damage;
use crate::shared::{SharedPicture, View};

/// A picture that later ones can be predicted from.
#[derive(Clone)]
struct Kept {
    origin: Origin,
    /// See [`SliceStart::frame_number`].
    frame_number: u32,
    /// What it was made from.
    image: Graded,
}

/// The reference pictures before the next one.
#[derive(Clone, Default)]
pub(super) struct References {
    /// In decoding order.
    kept: Vec<Kept>,
    /// That of the next picture, see [`SliceStart::frame_number`].
    frame_number: u32,
    /// For the next picture.
    next_id: u32,
    is_odd_idr: bool,
}

/// How a picture depends on others.
pub(super) struct Ties {
    /// The quantizer and the weights are still missing.
    pub start: SliceStart,
    pub lists: [Vec<Origin>; 2],
    /// The images of those in the first list, if the picture can have weights.
    pub images: Vec<Graded>,
    /// Where it goes if others can be predicted from it.
    pub output: Option<Output>,
    /// The same for reading from it.
    #[cfg(test)]
    pub result: Origin,
}

impl References {
    /// The pictures before the one with this place in the order, and those after it,
    /// each time the nearest first. There are at most `most` of each.
    fn sides(&self, order: i32, most: usize) -> [Vec<&Kept>; 2] {
        [false, true].map(|is_after| {
            let kept = self.kept.iter();
            let mut side: Vec<&Kept> = kept
                .filter(|kept| (kept.origin.reference.poc > order) == is_after)
                .collect();
            side.sort_by_key(|kept| kept.origin.reference.poc.abs_diff(order));
            side.truncate(most);
            side
        })
    }

    /// Goes on to the picture after this one. Others can be predicted from it at once, but then
    /// they wait for what they need.
    pub fn add(&mut self, planned: &Planned, common: &Common) -> Ties {
        let &Planned { role, order, .. } = planned;
        if role == Role::Key {
            self.kept.clear();
            self.frame_number = 0;
        }
        let headers = &common.headers;
        let sides = self.sides(order, headers.references as usize);
        let kind = match role {
            Role::Key => SliceKind::Key {
                is_odd: self.is_odd_idr,
            },
            Role::P => SliceKind::P {
                references: sides[0].len() as u32,
                first: self.changed_order(&sides[0]),
                weights: None,
            },
            Role::B | Role::BReference => SliceKind::B {
                references: [0, 1].map(|list| sides[list].len() as u32),
            },
        };
        let has_weights = role == Role::P && common.settings.profile != Profile::Baseline;
        let images = match has_weights {
            true => sides[0].iter().map(|kept| kept.image.clone()).collect(),
            false => Vec::new(),
        };
        let lists = match role {
            Role::Key => Default::default(),
            _ => sides.map(|side| side.iter().map(|kept| kept.origin.clone()).collect()),
        };
        // Decoders make room by dropping the picture that they decoded first. It is
        // better to drop the one that was shown first.
        let mut dropped = None;
        if role != Role::B && self.kept.len() == headers.kept as usize {
            let places = 0..self.kept.len();
            dropped = places.min_by_key(|&place| self.kept[place].origin.reference.poc);
        }
        let start = SliceStart {
            kind,
            frame_number: self.frame_number,
            order: order as u32,
            is_reference: role != Role::B,
            unused: (dropped.filter(|&place| place > 0)).map(|place| self.kept[place].frame_number),
            qp: 0,
            default_references: headers.references,
            has_cabac: headers.has_cabac,
        };
        if role == Role::Key {
            self.is_odd_idr = !self.is_odd_idr;
        }

        // Tests look at all pictures.
        let needs_output = role != Role::B || cfg!(test);
        let new = needs_output.then(|| self.origin(order, common));
        let ties = Ties {
            start,
            lists,
            images,
            output: new.as_ref().map(|new| {
                let shared = new.reference.view.picture.clone();
                Output::new(new.margins.clone(), shared)
            }),
            #[cfg(test)]
            result: new.clone().expect("it is always there in tests"),
        };
        if let Some(origin) = new.filter(|_| role != Role::B) {
            if let Some(place) = dropped {
                self.kept.remove(place);
            }
            self.kept.push(Kept {
                origin,
                frame_number: self.frame_number,
                image: (planned.planes.clone(), planned.brightness),
            });
            self.next_id = self.next_id.wrapping_add(1);
            self.frame_number += 1;
        }
        ties
    }

    /// A picture without any contents so far.
    fn origin(&self, order: i32, common: &Common) -> Origin {
        let size = (common.size.0 * 16, common.size.1 * 16);
        let shared = SharedPicture::new(size, common.sps.format(), true, false);
        Origin {
            reference: Reference {
                id: self.next_id,
                view: View::whole(Arc::new(shared)),
                parity: None,
                fields: None,
                poc: order,
                field_pocs: [order; 2],
                is_long_term: false,
                is_other_view: false,
                damage: Damage::NONE,
            },
            margins: Arc::new(Margins::in_parts(size.0, size.1)),
        }
    }

    /// The frame numbers that the decoder has to be told because its list for a
    /// P-frame, which starts with the picture that was decoded last, is not `wanted`.
    fn changed_order(&self, wanted: &[&Kept]) -> Vec<u32> {
        let wanted: Vec<u32> = wanted.iter().map(|kept| kept.frame_number).collect();
        // The others follow those that it is told in the usual order.
        let is_enough = |count: usize| {
            let usual = self.kept.iter().rev().map(|kept| kept.frame_number);
            let (first, rest) = wanted.split_at(count);
            let others = usual.filter(|number| !first.contains(number));
            others.zip(rest).all(|(usual, wanted)| usual == *wanted)
        };
        let count = (0..wanted.len()).find(|&count| is_enough(count));
        wanted[..count.unwrap_or(wanted.len())].to_vec()
    }
}
