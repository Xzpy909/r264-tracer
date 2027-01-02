//! Decides which pictures are encoded next, and how well. This only depends on the images,
//! so it can run ahead on other threads.

use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};

use super::clean::Other;
use super::in_order::InOrder;
use super::job::Task;
use super::lookahead::{Hints, Lookahead, Preview, Role, Step};
use super::rate::Expected;
use super::role_offset;
use super::weights::Brightness;
use crate::pool::Pool;

/// The place of a picture in the order in which they are shown has to fit into 31
/// bits, and each one counts twice.
const LONGEST_INTERVAL: u32 = 1 << 29;

/// How much the images around a picture count compared to the picture itself when its noise is taken
/// out. Those next to it come first.
const SHARES: [f32; 2] = [0.8, 0.64];

/// The same for B-frames. They also lose some of their details, and fewer frames are predicted from
/// them.
const B_SHARES: [f32; 1] = [0.4];

/// An image as it arrives.
pub(super) struct Arrived {
    /// In whole macroblocks.
    pub planes: Arc<[Vec<u8>; 3]>,
    pub timestamp: i64,
    /// How many there are before it in the whole video.
    pub total: usize,
    /// What it is going to be, if a first pass has decided about that.
    pub role: Option<Role>,
}

/// An image that waits for its turn.
struct Waiting {
    image: Arrived,
    brightness: Brightness,
    /// How many there are before it since the last flush.
    number: u64,
}

/// A picture that is next to be encoded.
pub(super) struct Planned {
    pub planes: Arc<[Vec<u8>; 3]>,
    pub brightness: Brightness,
    pub timestamp: i64,
    pub role: Role,
    /// Its place among those that are shown since the last key frame, times two.
    pub order: i32,
    /// How much coarser the quantizer of each macroblock should be.
    pub offsets: Vec<f32>,
    pub hints: Hints,
    /// What is known about it, and then about those that are likely to follow it.
    pub expected: Vec<Expected>,
    /// Those that help to take noise out of it.
    pub others: Arc<[Other]>,
}

/// Plans pictures in the order in which they are encoded.
pub(super) struct Planner {
    /// The images that are not planned yet.
    waiting: VecDeque<Waiting>,
    /// The one before them, if it is planned already.
    first: Option<Arc<[Vec<u8>; 3]>>,
    /// Has the same images.
    lookahead: Lookahead,
    /// The pictures that lose their noise.
    cleans: &'static [Role],
    /// How many of them have to wait for others.
    needed: usize,
    key_frame_interval: u32,
    /// How many images there are since the last flush.
    number: u64,
    /// The number of the last key frame.
    key_number: u64,
}

impl Planner {
    pub fn new(
        lookahead: Lookahead,
        needed: usize,
        key_frame_interval: u32,
        cleans: &'static [Role],
    ) -> Planner {
        Planner {
            waiting: VecDeque::new(),
            first: None,
            lookahead,
            cleans,
            needed,
            key_frame_interval: key_frame_interval.min(LONGEST_INTERVAL),
            number: 0,
            key_number: 0,
        }
    }

    /// Adds the next image, and plans pictures as long as more than enough images wait.
    fn add(&mut self, image: Arrived, preview: Arc<Preview>, results: &Results) {
        self.waiting.push_back(Waiting {
            image,
            brightness: preview.brightness(),
            number: self.number,
        });
        self.number += 1;
        self.lookahead.push(preview);
        while self.waiting.len() > self.needed {
            self.plan_next(results);
        }
    }

    /// Plans all that are left. The next image starts with a key frame.
    fn flush(&mut self, results: &Results) {
        while !self.waiting.is_empty() {
            self.plan_next(results);
        }
        self.forget_first();
        self.number = 0;
    }

    fn forget_first(&mut self) {
        if self.first.take().is_some() {
            self.lookahead.drop_first(1);
        }
    }

    /// The place in the lookahead of the next key frame after the first image, or the
    /// number of images if it is not among them.
    fn next_key_frame(&mut self) -> usize {
        let coded = usize::from(self.first.is_some());
        let last = match self.first {
            Some(_) => self.key_number,
            None => self.waiting[0].number,
        };
        let interval = self.key_frame_interval;
        let end = coded + self.waiting.len();
        for place in 1..end {
            let age = self.waiting[place - coded].number - last;
            let share = age as f64 / f64::from(interval);
            if age >= interval.into() || self.lookahead.is_new_scene(place, share) {
                return place;
            }
        }
        end
    }

    /// Plans the next key frame, or the next P-frame and the B-frames before it. There have
    /// to be images.
    fn plan_next(&mut self, results: &Results) {
        let mut end = self.next_key_frame();
        if self.first.is_some() && end == 1 {
            self.forget_first();
            end = self.next_key_frame();
        }
        let coded = usize::from(self.first.is_some());
        let mut plan = self.lookahead.plan(end, self.first.is_none());
        let steps = plan.steps.iter().zip(&plan.differences);
        let expected: Vec<Expected> = steps
            .map(|(step, &difference)| Expected {
                number: self.waiting[step.index - coded].image.total,
                role: step.role,
                difference: difference * f64::from(-role_offset(step.role) / 6.0).exp2(),
            })
            .collect();
        let mut count = 0;
        for (i, step) in plan.steps.iter().enumerate() {
            // A group ends where the next one starts.
            if i > 0 && matches!(step.role, Role::Key | Role::P) {
                break;
            }
            let others = self.others(step, end);
            let waiting = &self.waiting[step.index - coded];
            if step.role == Role::Key {
                self.key_number = waiting.number;
            }
            // Nobody needs it if the encoder is gone.
            let _ = results.send(Some(Planned {
                planes: waiting.image.planes.clone(),
                brightness: waiting.brightness,
                timestamp: waiting.image.timestamp,
                role: step.role,
                order: 2 * (waiting.number - self.key_number) as i32,
                offsets: std::mem::take(&mut plan.offsets[step.index]),
                hints: std::mem::take(&mut plan.hints[i]),
                expected: expected[i..].to_vec(),
                others,
            }));
            count += 1;
        }
        // The last one of them stays in the lookahead.
        let last = self.waiting.drain(..count).next_back();
        self.first = last.map(|waiting| waiting.image.planes);
        self.lookahead.drop_first(coded + count - 1);
    }

    /// The images around one of those before `end` that help to take noise out of it.
    fn others(&mut self, step: &Step, end: usize) -> Arc<[Other]> {
        let shares: &[f32] = match step.role {
            role if !self.cleans.contains(&role) => &[],
            Role::Key | Role::P => &SHARES,
            Role::BReference if step.reach() > 2 => &B_SHARES,
            Role::BReference | Role::B => &[],
        };
        let index = step.index;
        let near = index.saturating_sub(shares.len())..(index + shares.len() + 1).min(end);
        let others = near.filter(|&other| other != index).map(|other| {
            let planes = match &self.first {
                Some(first) if other == 0 => first,
                Some(_) => &self.waiting[other - 1].image.planes,
                None => &self.waiting[other].image.planes,
            };
            Other {
                planes: planes.clone(),
                motions: self.lookahead.motions(index, other),
                weight: shares[index.abs_diff(other) - 1],
            }
        });
        others.collect()
    }
}

/// Something that happens to the planner.
enum Event {
    Image(Arrived, Arc<Preview>),
    Flush,
}

/// Gets the pictures, and then `None` for each event.
type Results = Sender<Option<Planned>>;

/// Lets other threads plan while pictures are encoded.
pub(super) struct Background {
    planner: Arc<InOrder<(Planner, Results), Event>>,
    /// The last images, which the next one is compared with.
    recent: Lookahead,
    results: Receiver<Option<Planned>>,
    /// How many events there are so far.
    events: usize,
    /// How many of them have results that were not used yet.
    open: usize,
    /// How many events can stay open, so that the threads have time for them.
    delay: usize,
    is_flushed: bool,
    /// In macroblocks.
    size: (usize, usize),
    /// See [`Settings::masking`](super::Settings::masking).
    masks: bool,
}

impl Background {
    /// Pictures come `delay` images later than necessary.
    pub fn new(planner: Planner, delay: usize, size: (usize, usize), masks: bool) -> Background {
        let (sender, results) = mpsc::channel();
        Background {
            recent: planner.lookahead.clone(),
            planner: Arc::new(InOrder::new((planner, sender))),
            results,
            events: 0,
            open: 0,
            delay,
            is_flushed: false,
            size,
            masks,
        }
    }

    /// Adds the next image. Without a delay, this thread does all of it at once.
    pub fn add(&mut self, image: Arrived, pool: Option<&Pool<Task>>) {
        let (planner, number) = (self.planner.clone(), self.events);
        let preview = Preview::new(image.planes.clone(), self.size, self.masks, image.role);
        let preview = Arc::new(preview);
        self.recent.push(preview.clone());
        self.recent.keep_last();
        let recent = self.recent.clone();
        let task = move || {
            // If this fails, which would be a bug, the planner does so as well.
            let _ = panic::catch_unwind(AssertUnwindSafe(|| recent.prepare()));
            happen(&planner, number, Event::Image(image, preview));
        };
        match pool.filter(|_| self.delay > 0) {
            Some(pool) => pool.submit(Task::planning(task)),
            None => task(),
        }
        self.events += 1;
        self.open += 1;
        self.is_flushed = false;
    }

    /// Plans all images that are left. The next one starts with a key frame.
    pub fn flush(&mut self) {
        self.recent.clear();
        happen(&self.planner, self.events, Event::Flush);
        self.events += 1;
        self.open += 1;
        self.is_flushed = true;
    }

    /// The next picture to encode, if it is time for one.
    pub fn next(&mut self) -> Option<Planned> {
        let delay = if self.is_flushed { 0 } else { self.delay };
        while self.open > delay {
            let result = self.results.recv();
            match result.expect("a thread of the encoder has failed") {
                Some(picture) => return Some(picture),
                None => self.open -= 1,
            }
        }
        None
    }
}

fn happen(planner: &InOrder<(Planner, Results), Event>, number: usize, event: Event) {
    planner.add(number, event, |(planner, results), event| {
        match event {
            Event::Image(image, preview) => planner.add(image, preview, results),
            Event::Flush => planner.flush(results),
        }
        let _ = results.send(None);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// See also [`no_thread_waits_for_one_that_failed`](super::super::tests).
    #[test]
    #[should_panic(expected = "a thread of the encoder has failed")]
    fn a_failure_is_noticed() {
        let lookahead = Lookahead::new((1, 1), 3, 1, true, false, None);
        let mut background = Background::new(Planner::new(lookahead, 4, 250, &[]), 4, (1, 1), true);
        // There cannot be an image without samples.
        let planes: Arc<[Vec<u8>; 3]> = Default::default();
        let preview = Arc::new(Preview::new(planes.clone(), (1, 1), true, None));
        let image = Arrived {
            planes,
            timestamp: 0,
            total: 0,
            role: None,
        };
        let planner = background.planner.clone();
        let event = Event::Image(image, preview);
        let thread = std::thread::spawn(move || happen(&planner, 0, event));
        assert!(thread.join().is_err());
        background.events += 1;
        background.open += 1;
        background.flush();
        background.next();
    }
}
