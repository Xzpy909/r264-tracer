//! Which slice group each macroblock belongs to (clause 8.2.2).
//!
//! The macroblocks of a slice follow each other in raster order, but leave out
//! those of other groups.

use crate::error::{Error, Result};
use crate::pps::{SliceGroupMap, SliceGroups};
use crate::slice::SliceHeader;
use crate::sps::Sps;

/// The slice groups of a picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GroupMap {
    /// The group of each macroblock in decoding order, or of each pair.
    groups: Vec<u8>,
    has_pairs: bool,
}

impl GroupMap {
    pub fn new(sps: &Sps, groups: &SliceGroups, header: &SliceHeader) -> Result<GroupMap> {
        let width = sps.pic_width_in_mbs as usize;
        let height = sps.pic_height_in_map_units as usize;
        let units = map_units(groups, width, height, header.slice_group_change_cycle)?;
        // A unit is two macroblocks high in the frames of interlaced video.
        let is_frame = !sps.frame_mbs_only_flag && !header.field_pic_flag;
        let has_pairs = is_frame && sps.mb_adaptive_frame_field_flag;
        let groups = if is_frame && !has_pairs {
            repeat_rows(&units, width)
        } else {
            units
        };
        Ok(GroupMap { groups, has_pairs })
    }

    /// The group of a macroblock, given by its number in decoding order.
    pub fn group(&self, number: usize) -> usize {
        let step = 1 + usize::from(self.has_pairs);
        self.groups
            .get(number / step)
            .map_or(0, |&group| group.into())
    }

    /// Whether two macroblocks, given by their numbers in decoding order, are in
    /// the same group.
    pub fn is_same_group(&self, a: usize, b: usize) -> bool {
        self.group(a) == self.group(b)
    }

    /// The number, in decoding order, of the macroblock that follows another
    /// one in its slice (`NextMbAddress`). After the last one of the group this
    /// is the number of macroblocks in the picture.
    pub fn next(&self, number: usize) -> usize {
        let step = 1 + usize::from(self.has_pairs);
        if number % step != step - 1 {
            return number + 1;
        }
        let unit = number / step;
        let rest = self.groups.get(unit..).unwrap_or_default();
        let skipped = rest.iter().skip(1).position(|group| *group == rest[0]);
        match skipped {
            Some(skipped) => (unit + 1 + skipped) * step,
            None => self.groups.len() * step,
        }
    }
}

/// Gives each row twice.
fn repeat_rows(units: &[u8], width: usize) -> Vec<u8> {
    let rows = units.chunks_exact(width);
    rows.flat_map(|row| [row, row]).flatten().copied().collect()
}

/// `mapUnitToSliceGroupMap` for a picture of `width` by `height` units.
fn map_units(
    groups: &SliceGroups,
    width: usize,
    height: usize,
    change_cycle: u32,
) -> Result<Vec<u8>> {
    let size = width * height;
    let count = usize::from(groups.count);
    Ok(match &groups.map {
        SliceGroupMap::Interleaved { run_lengths } => {
            let runs = run_lengths.iter().zip(0..);
            runs.cycle()
                .flat_map(|(&length, group)| std::iter::repeat_n(group, length as usize))
                .take(size)
                .collect()
        }
        SliceGroupMap::Dispersed => (0..size)
            .map(|i| ((i % width + i / width * count / 2) % count) as u8)
            .collect(),
        SliceGroupMap::Foreground { rectangles } => {
            let mut map = vec![groups.count - 1; size];
            // Where they overlap, the first one counts.
            for (&(top_left, bottom_right), group) in rectangles.iter().zip(0..groups.count).rev() {
                let (first, last) = (top_left as usize, bottom_right as usize);
                let (left, right) = (first % width, last % width);
                if first > last || last >= size || left > right {
                    return Err(Error::Invalid("slice group rectangle"));
                }
                for row in map
                    .chunks_exact_mut(width)
                    .take(last / width + 1)
                    .skip(first / width)
                {
                    row[left..=right].fill(group);
                }
            }
            map
        }
        &SliceGroupMap::Changing {
            map_type,
            direction_flag,
            change_rate,
        } => {
            // `MapUnitsInSliceGroup0`
            let in_group_0 = (u64::from(change_cycle) * u64::from(change_rate)).min(size as u64);
            let in_group_0 = in_group_0 as usize;
            if map_type == 3 {
                return Ok(box_out(width, height, direction_flag, in_group_0));
            }
            // With the flag, group 0 is at the end.
            let in_first = match direction_flag {
                true => size - in_group_0,
                false => in_group_0,
            };
            let group = |i: usize| u8::from((i < in_first) == direction_flag);
            match map_type {
                4 => (0..size).map(group).collect(),
                // Column by column.
                _ => (0..size)
                    .map(|i| group(i % width * height + i / width))
                    .collect(),
            }
        }
        SliceGroupMap::Explicit { ids } => {
            if ids.len() != size {
                return Err(Error::Invalid("pic_size_in_map_units_minus1"));
            }
            ids.clone()
        }
    })
}

/// Group 0 starts in the middle and grows in a spiral (clause 8.2.2.4).
fn box_out(width: usize, height: usize, is_counter_clockwise: bool, in_group_0: usize) -> Vec<u8> {
    let mut map = vec![1; width * height];
    let flag = usize::from(is_counter_clockwise);
    let (mut x, mut y) = ((width - flag) / 2, (height - flag) / 2);
    // The part of the picture that the spiral has reached.
    let (mut left, mut right, mut top, mut bottom) = (x, x, y, y);
    #[derive(Clone, Copy)]
    enum Way {
        Left,
        Right,
        Up,
        Down,
    }
    let (mut way, after_left, after_right, after_up, after_down) = match is_counter_clockwise {
        false => (Way::Left, Way::Up, Way::Down, Way::Right, Way::Left),
        true => (Way::Down, Way::Down, Way::Up, Way::Left, Way::Right),
    };
    let mut filled = 0;
    while filled < in_group_0 {
        filled += usize::from(std::mem::take(&mut map[y * width + x]));
        match way {
            Way::Left if x == left => {
                left = left.saturating_sub(1);
                (x, way) = (left, after_left);
            }
            Way::Right if x == right => {
                right = (right + 1).min(width - 1);
                (x, way) = (right, after_right);
            }
            Way::Up if y == top => {
                top = top.saturating_sub(1);
                (y, way) = (top, after_up);
            }
            Way::Down if y == bottom => {
                bottom = (bottom + 1).min(height - 1);
                (y, way) = (bottom, after_down);
            }
            Way::Left => x -= 1,
            Way::Right => x += 1,
            Way::Up => y -= 1,
            Way::Down => y += 1,
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The map of a picture of 5 by 4 units, as rows of digits.
    fn draw(count: u8, map: SliceGroupMap, change_cycle: u32) -> String {
        let units = map_units(&SliceGroups { count, map }, 5, 4, change_cycle).unwrap();
        let row = |row: &[u8]| row.iter().map(u8::to_string).collect::<String>();
        units.chunks(5).map(row).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn fixed_maps() {
        let run_lengths = vec![2, 1, 4];
        let interleaved = SliceGroupMap::Interleaved { run_lengths };
        assert_eq!(draw(3, interleaved, 0), "00122 22001 22220 01222");
        let dispersed = |count| draw(count, SliceGroupMap::Dispersed, 0);
        assert_eq!(dispersed(2), "01010 10101 01010 10101");
        assert_eq!(dispersed(3), "01201 12012 01201 12012");
        assert_eq!(dispersed(5), "01234 23401 01234 23401");
        // Two rectangles that overlap.
        let rectangles = vec![(6, 13), (2, 9)];
        let foreground = SliceGroupMap::Foreground { rectangles };
        assert_eq!(draw(3, foreground, 0), "22111 20001 20002 22222");
    }

    #[test]
    fn changing_maps() {
        // 7 units of group 0 for each step.
        let draw = |map_type, direction_flag, cycle| {
            let map = SliceGroupMap::Changing {
                map_type,
                direction_flag,
                change_rate: 7,
            };
            draw(2, map, cycle)
        };
        assert_eq!(draw(3, false, 1), "11111 10001 10001 11101");
        assert_eq!(draw(3, false, 2), "00111 00001 00001 00001");
        assert_eq!(draw(3, true, 1), "10001 11001 11001 11111");
        assert_eq!(draw(3, true, 2), "10001 10001 10000 10000");
        assert_eq!(draw(4, false, 1), "00000 00111 11111 11111");
        assert_eq!(draw(4, true, 1), "11111 11111 11100 00000");
        assert_eq!(draw(5, false, 1), "00111 00111 00111 01111");
        assert_eq!(draw(5, true, 1), "11110 11100 11100 11100");
        for map_type in 3..=5 {
            for direction_flag in [false, true] {
                let none = draw(map_type, direction_flag, 0);
                assert_eq!(none, "11111 11111 11111 11111");
                let all = draw(map_type, direction_flag, 3);
                assert_eq!(all, "00000 00000 00000 00000");
            }
        }
    }

    #[test]
    fn spirals_end_in_any_picture() {
        for (width, height) in (1..8).flat_map(|w| (1..8).map(move |h| (w, h))) {
            for flag in [false, true] {
                for count in 0..=width * height {
                    let map = box_out(width, height, flag, count);
                    assert_eq!(map.iter().filter(|group| **group == 0).count(), count);
                }
            }
        }
    }

    #[test]
    fn invalid_maps() {
        let is_valid = |map| map_units(&SliceGroups { count: 2, map }, 5, 4, 0).is_ok();
        let rectangle = |first, last| SliceGroupMap::Foreground {
            rectangles: vec![(first, last)],
        };
        assert!(is_valid(rectangle(3, 19)));
        assert!(!is_valid(rectangle(3, 20)));
        assert!(!is_valid(rectangle(3, 7)));
        assert!(!is_valid(rectangle(9, 4)));
        let explicit = |size| SliceGroupMap::Explicit { ids: vec![0; size] };
        assert!(is_valid(explicit(20)));
        assert!(!is_valid(explicit(19)));
    }

    #[test]
    fn units_of_two_rows() {
        let rows = repeat_rows(&[0, 1, 2, 3, 4, 5], 3);
        assert_eq!(rows, [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5]);
    }

    #[test]
    fn slices_stay_in_their_group() {
        let follow = |has_pairs, first| {
            let groups = vec![0, 1, 1, 0, 2, 0];
            let map = GroupMap { groups, has_pairs };
            let step = if has_pairs { 2 } else { 1 };
            std::iter::successors(Some(first), |&number| Some(map.next(number)))
                .take_while(|&number| number < 6 * step)
                .collect::<Vec<_>>()
        };
        assert_eq!(follow(false, 0), [0, 3, 5]);
        assert_eq!(follow(false, 1), [1, 2]);
        assert_eq!(follow(false, 4), [4]);
        assert_eq!(follow(true, 0), [0, 1, 6, 7, 10, 11]);
        assert_eq!(follow(true, 8), [8, 9]);
    }
}
