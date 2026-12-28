//! Which frames are right after a loss or a start in the middle of a stream.
//!
//! Damage spreads from picture to picture with inter prediction. Usually only
//! an IDR picture ends that for sure. But a stream can also refresh its pictures
//! bit by bit, and tell with a recovery point message (clause D.2.8) from which
//! frame on all is well again.

use crate::sei::RecoveryPoint;
use crate::slice::{SliceHeader, SliceType};

/// How many recovery points to keep in mind, of those that are still to come
/// and of those that are over.
const MAX_POINTS: usize = 8;

/// When damage happened, with a later time being greater. Of several damages
/// only the latest one matters, because a recovery point puts an end to all
/// that were before a certain picture.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Damage(u64);

impl Damage {
    pub const NONE: Damage = Damage(0);
    /// Something is missing from before decoding started.
    pub const BEFORE_START: Damage = Damage(1);

    /// Damage between a picture and the one before it. Pictures are counted from
    /// 1 in decoding order.
    pub fn before(picture: u64) -> Damage {
        Damage(2 * picture)
    }

    /// Damage in a picture.
    pub fn within(picture: u64) -> Damage {
        Damage(2 * picture + 1)
    }

    #[cfg(test)]
    pub fn is_some(self) -> bool {
        self != Damage::NONE
    }

    pub fn add(&mut self, other: Damage) {
        *self = other.max(*self);
    }
}

/// How far a picture can be trusted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Trust {
    /// Its number, counted from 1.
    pub number: u64,
    /// What to take for granted if the picture was predicted from any other.
    pub suspicion: Damage,
    /// Whether to do so in any case. Until a recovery point, a picture that is
    /// right by chance does not mean that those after it are.
    pub is_refreshing: bool,
    /// Damage up to this one does not matter any more.
    pub forgiven: Damage,
}

impl Trust {
    /// The damage of a picture, given what was found while decoding it.
    pub fn judge(self, damage: Damage, is_predicted: bool) -> Damage {
        let suspicion = if is_predicted || self.is_refreshing {
            self.suspicion
        } else {
            Damage::NONE
        };
        match damage.max(suspicion) {
            damage if damage <= self.forgiven => Damage::NONE,
            damage => damage,
        }
    }
}

/// A recovery point that was announced.
#[derive(Debug, Clone, Copy)]
struct Pending {
    /// Damage before this picture does not matter any more once it is reached.
    start: u64,
    /// `frame_num` of that picture.
    frame_num: u32,
    /// By how much it has to increase.
    frame_count: u32,
}

/// Follows the recovery points of a stream.
#[derive(Debug, Clone, Default)]
pub(crate) struct Recovery {
    /// Number of the latest picture.
    number: u64,
    /// Whether that is the first one.
    is_first: bool,
    pending: Vec<Pending>,
    /// The picture order counts from which on damage is forgiven.
    points: Vec<(i32, Damage)>,
    /// Set after a start without an IDR picture. Then pictures can refer to
    /// others that are missing without anyone noticing. That is over for
    /// pictures from a certain picture order count on, if there is one.
    suspicion: Option<(Damage, Option<i32>)>,
}

impl Recovery {
    /// Counts a new picture and returns its number. With several views, that is
    /// given by the first one.
    pub fn count(&mut self, number: Option<u64>) -> u64 {
        self.is_first = self.number == 0;
        self.number = number.unwrap_or(self.number + 1);
        self.number
    }

    /// Takes note of a picture that was counted, and of the recovery point that
    /// comes with it. `max_frame_num` is `MaxFrameNum`.
    pub fn start_picture(
        &mut self,
        header: &SliceHeader,
        poc: i32,
        max_frame_num: u32,
        message: Option<RecoveryPoint>,
    ) -> Trust {
        let number = self.number;
        if header.idr {
            self.pending.clear();
            self.points.clear();
            self.suspicion = None;
        } else if self.is_first {
            self.suspicion = Some((Damage::BEFORE_START, None));
        }
        if let Some(message) = message {
            if message.is_broken_link {
                self.pending.clear();
                self.points.clear();
                self.suspicion = Some((Damage::before(number), None));
            }
            if self.pending.len() < MAX_POINTS {
                self.pending.push(Pending {
                    start: number,
                    frame_num: header.frame_num,
                    frame_count: message.frame_count,
                });
            }
        }
        // The point is a reference picture. If it was lost, take the next one.
        let is_reached = |point: &Pending| {
            let distance = header.frame_num.wrapping_sub(point.frame_num) % max_frame_num;
            distance >= point.frame_count && (header.nal_ref_idc != 0 || point.start == number)
        };
        let reached = self.pending.iter().filter(|point| is_reached(point));
        // Damage before a later picture includes all that was before others.
        if let Some(start) = reached.map(|point| point.start).max() {
            self.pending.retain(|point| !is_reached(point));
            if self.points.len() == MAX_POINTS {
                self.points.remove(0);
            }
            self.points.push((poc, Damage::before(start)));
        }
        // Many streams have intra pictures without telling. References to
        // pictures before them are seldom, and noticed in most cases.
        let is_intra = matches!(header.slice_type, SliceType::I | SliceType::Si);
        let is_anchor = header.view.is_some_and(|view| view.is_anchor);
        let is_start = (is_intra || is_anchor) && header.nal_ref_idc != 0;
        let has_point = self.points.last().is_some_and(|point| point.0 == poc);
        if let Some((_, from @ None)) = &mut self.suspicion {
            let is_start = is_start && self.pending.is_empty();
            *from = (is_start || has_point).then_some(poc);
        }

        Trust {
            number,
            suspicion: match self.suspicion {
                Some((damage, from)) if from.is_none_or(|from| poc < from) => damage,
                _ => Damage::NONE,
            },
            is_refreshing: !self.pending.is_empty(),
            forgiven: self.forgiven(poc),
        }
    }

    /// The damage that does not matter any more in a picture.
    pub fn forgiven(&self, poc: i32) -> Damage {
        let points = self.points.iter().filter(|(from, _)| *from <= poc);
        points.map(|point| point.1).max().unwrap_or_default()
    }

    /// Takes note that picture order counts start again after a picture that is
    /// not an IDR picture, and `frame_num` as well.
    pub fn restart_counts(&mut self) {
        self.pending.clear();
        for (from, _) in &mut self.points {
            *from = i32::MIN;
        }
        if let Some((_, Some(from))) = &mut self.suspicion {
            *from = i32::MIN;
        }
    }

    /// Whether the stream was announced to recover without an IDR picture.
    pub fn is_announced(&self) -> bool {
        !self.pending.is_empty() || !self.points.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nal::NalUnit;
    use crate::pps::Pps;
    use crate::sps::Sps;

    /// A header to change, from a P slice of a real stream.
    fn header() -> SliceHeader {
        let stream = include_bytes!("../tests/data/refresh.h264");
        let units: Vec<_> = crate::nal::annex_b_units(stream)
            .map(|unit| NalUnit::parse(unit).unwrap())
            .collect();
        let find = |kind: u8| {
            let mut units = crate::nal::annex_b_units(stream).zip(&units);
            units.find(|(unit, _)| unit[0] & 31 == kind).unwrap().1
        };
        let sps = Sps::parse(&find(7).rbsp).unwrap();
        let pps = Pps::parse(&find(8).rbsp, |_| 1).unwrap();
        SliceHeader::parse(find(1), &sps, &pps).unwrap().0
    }

    /// `frame_num`, the picture order count, and what a recovery point says.
    type Start = (u32, i32, Option<(u32, bool)>);

    /// Starts pictures with a `MaxFrameNum` of 16. Returns whether each is right if
    /// nothing is lost, and if the picture before it is.
    fn follow(recovery: &mut Recovery, pictures: &[Start]) -> Vec<(bool, bool)> {
        let header = header();
        let start = |&(frame_num, poc, message): &Start| {
            let header = SliceHeader {
                frame_num,
                ..header.clone()
            };
            let message = message.map(|(frame_count, is_broken_link)| RecoveryPoint {
                frame_count,
                is_broken_link,
            });
            let number = recovery.count(None);
            let trust = recovery.start_picture(&header, poc, 16, message);
            let is_right = |damage| !trust.judge(damage, true).is_some();
            (
                is_right(Damage::NONE),
                is_right(Damage::before(number.saturating_sub(1))),
            )
        };
        pictures.iter().map(start).collect()
    }

    #[test]
    fn recovery_points() {
        let mut recovery = Recovery::default();
        let pictures = [
            (14, 0, None),
            // Three later, which is 2 again.
            (15, 2, Some((3, false))),
            (0, 4, None),
            (1, 6, None),
            (2, 12, None),
            // Shown before that.
            (3, 10, None),
            (3, 14, None),
        ];
        let expected = [
            (false, false),
            (false, false),
            (false, false),
            (false, false),
            // What was lost since the message does not come back.
            (true, false),
            (false, false),
            (true, false),
        ];
        assert_eq!(follow(&mut recovery, &pictures), expected);
        // All that comes later is shown later too, and only what was lost
        // before the message is forgiven.
        recovery.restart_counts();
        assert_eq!(follow(&mut recovery, &[(1, -9, None)]), [(true, false)]);
        let forgiven = recovery.forgiven(-9);
        assert_eq!(forgiven, Damage::before(2));

        // The point is lost, and the next picture takes its place.
        let pictures = [(5, 0, Some((2, false))), (6, 2, None), (8, 6, None)];
        follow(&mut recovery, &pictures);
        assert_eq!(recovery.forgiven(6), Damage::before(9));
        assert_eq!(recovery.forgiven(5), Damage::before(2));
    }

    #[test]
    fn broken_links() {
        let mut recovery = Recovery::default();
        let header = SliceHeader {
            idr: true,
            ..header()
        };
        recovery.count(None);
        let trust = recovery.start_picture(&header, 0, 16, None);
        assert_eq!(trust.judge(Damage::NONE, true), Damage::NONE);
        let pictures = [
            (1, 2, None),
            (2, 4, Some((1, true))),
            (3, 6, None),
            (4, 5, None),
        ];
        let right = follow(&mut recovery, &pictures).into_iter().map(|r| r.0);
        assert_eq!(right.collect::<Vec<_>>(), [true, false, true, false]);
    }
}
