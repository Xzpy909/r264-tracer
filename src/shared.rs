//! Decoded pictures as other pictures and the user of the library see them.
//!
//! With several threads, a picture can be read from while it is still being
//! decoded. Its samples come in chunks for that, which never change once they
//! are there. Reading from a later one waits until it is.

use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use crate::layers::Area;
use crate::picture::Macroblock;
use crate::recovery::Damage;
use crate::sample::{Format, Planes, Sample};

/// Height of a chunk in luma lines when there are several.
const CHUNK_LINES: usize = 64;
/// Each chunk goes on for this many luma lines into the next one, so that any
/// block with its margin for interpolation lies within a single chunk.
const OVERLAP: usize = 24;
/// The same where single fields of the picture can be read, which takes twice
/// as many of its lines.
const FIELD_OVERLAP: usize = 48;

struct Chunk {
    planes: Planes,
    macroblocks: Vec<Macroblock>,
}

/// What is known about a picture once all of it has been decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub missing_macroblocks: usize,
    /// The latest one, here or in a picture that this one was predicted from.
    pub damage: Damage,
}

pub(crate) struct SharedPicture {
    /// Coded size in luma samples.
    pub width: usize,
    pub height: usize,
    pub format: Format,
    chunk_lines: usize,
    overlap: usize,
    chunks: Vec<OnceLock<Chunk>>,
    outcome: OnceLock<Outcome>,
    /// What the lower layer covers of a picture in an SVC stream.
    pub area: OnceLock<Area>,
    /// For waiting until one of these is there.
    lock: Mutex<()>,
    changed: Condvar,
}

impl SharedPicture {
    /// `in_chunks` is needed to read from the picture before it is complete,
    /// and `has_fields` to read from single fields of it.
    pub fn new(
        (width, height): (usize, usize),
        format: Format,
        in_chunks: bool,
        has_fields: bool,
    ) -> SharedPicture {
        let chunk_lines = if in_chunks { CHUNK_LINES } else { height };
        SharedPicture {
            width,
            height,
            format,
            chunk_lines,
            overlap: if has_fields { FIELD_OVERLAP } else { OVERLAP },
            chunks: (0..height.div_ceil(chunk_lines))
                .map(|_| OnceLock::new())
                .collect(),
            outcome: OnceLock::new(),
            area: OnceLock::new(),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// A picture that is all grey, in place of one from before the start.
    pub fn grey(size: (usize, usize), format: Format, has_fields: bool) -> Arc<SharedPicture> {
        let picture = Arc::new(SharedPicture::new(size, format, false, has_fields));
        // It is grey if nothing is published.
        drop(Publisher::new(picture.clone(), Damage::BEFORE_START));
        picture
    }

    pub fn stride(&self, plane: usize) -> usize {
        self.width >> self.format.shifts(plane).0
    }

    /// Number of lines in a plane.
    pub fn lines(&self, plane: usize) -> usize {
        self.height >> self.format.shifts(plane).1
    }

    /// The samples of a plane from the start of line `y` on. At least as many
    /// lines follow as the interpolation of a block needs.
    #[inline]
    pub fn samples<S: Sample>(&self, plane: usize, y: usize) -> &[S] {
        let chunk_lines = self.chunk_lines >> self.format.shifts(plane).1;
        let chunk = self.wait_for(&self.chunks[y / chunk_lines]);
        &S::planes(&chunk.planes)[plane][y % chunk_lines * self.stride(plane)..]
    }

    pub fn macroblock(&self, address: usize) -> &Macroblock {
        let chunk_size = self.chunk_lines / 16 * (self.width / 16);
        &self
            .wait_for(&self.chunks[address / chunk_size])
            .macroblocks[address % chunk_size]
    }

    /// See [`Publisher::publish_motion`].
    fn has_only_motion(&self) -> bool {
        let planes = &self.wait_for(&self.chunks[0]).planes;
        matches!(planes, Planes::Eight([luma, ..]) if luma.is_empty())
    }

    /// Waits for the end of decoding.
    pub fn outcome(&self) -> Outcome {
        *self.wait_for(&self.outcome)
    }

    pub fn is_complete(&self) -> bool {
        self.outcome.get().is_some()
    }

    #[inline]
    fn wait_for<'a, T>(&'a self, part: &'a OnceLock<T>) -> &'a T {
        match part.get() {
            Some(part) => part,
            None => self.wait_longer_for(part),
        }
    }

    #[cold]
    fn wait_longer_for<'a, T>(&'a self, part: &'a OnceLock<T>) -> &'a T {
        let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(part) = part.get() {
                return part;
            }
            let woken = self.changed.wait(guard);
            guard = woken.unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn set<T>(&self, part: &OnceLock<T>, value: T) {
        if part.set(value).is_err() {
            unreachable!("each part is only set once");
        }
        // Whoever has just found the part missing holds the lock until they
        // can be notified.
        drop(self.lock.lock());
        self.changed.notify_all();
    }
}

/// What inter prediction reads from: a picture, or one field of a frame.
#[derive(Clone)]
pub(crate) struct View {
    pub picture: Arc<SharedPicture>,
    /// The first line and the distance between lines.
    first: usize,
    step: usize,
}

impl View {
    /// All of a picture, which can be a field that was coded on its own.
    pub fn whole(picture: Arc<SharedPicture>) -> View {
        View {
            picture,
            first: 0,
            step: 1,
        }
    }

    /// The top (0) or bottom (1) field of a frame.
    pub fn field(picture: Arc<SharedPicture>, parity: usize) -> View {
        View {
            picture,
            first: parity,
            step: 2,
        }
    }

    /// Whether it is a field that was coded as a part of a frame.
    pub fn is_field_of_frame(&self) -> bool {
        self.step == 2
    }

    /// Width of a plane in samples.
    pub fn width(&self, plane: usize) -> usize {
        self.picture.stride(plane)
    }

    /// Number of lines in a plane.
    pub fn lines(&self, plane: usize) -> usize {
        self.picture.lines(plane) / self.step
    }

    pub fn stride(&self, plane: usize) -> usize {
        self.picture.stride(plane) * self.step
    }

    /// Like [`SharedPicture::samples`].
    #[inline]
    pub fn samples<S: Sample>(&self, plane: usize, y: usize) -> &[S] {
        self.picture.samples(plane, y * self.step + self.first)
    }
}

/// Makes a frame available that was coded as two fields, the top field first
/// here. If only one of them was in the stream, its lines are doubled.
pub(crate) fn join_fields(mut frame: Publisher, fields: [Option<Arc<SharedPicture>>; 2]) {
    let size = frame.picture.width * frame.picture.height;
    let mut outcome = Outcome {
        missing_macroblocks: 0,
        damage: Damage::NONE,
    };
    for field in &fields {
        match field.as_ref().map(|field| field.outcome()) {
            Some(field) => {
                outcome.missing_macroblocks += field.missing_macroblocks;
                outcome.damage.add(field.damage);
            }
            None => {
                outcome.missing_macroblocks += size / 512;
                outcome.damage.add(frame.damage);
            }
        }
    }
    let [top, bottom] = &fields;
    if let (Some(top), Some(bottom)) = (
        top.as_ref().or(bottom.as_ref()),
        bottom.as_ref().or(top.as_ref()),
    ) {
        let planes = if top.has_only_motion() || bottom.has_only_motion() {
            Planes::Eight(Default::default())
        } else if frame.picture.format.is_eight() {
            Planes::Eight(join_planes(top, bottom))
        } else {
            Planes::Sixteen(join_planes(top, bottom))
        };
        // Whoever needs these gets them from the fields.
        frame.publish_rest(planes, Vec::new());
        frame.finish(outcome);
    }
}

fn join_planes<S: Sample>(top: &SharedPicture, bottom: &SharedPicture) -> [Vec<S>; 3] {
    [0, 1, 2].map(|plane| {
        let (width, lines) = (top.stride(plane), top.lines(plane));
        let mut out = Vec::with_capacity(2 * width * lines);
        for y in 0..lines {
            for field in [top, bottom] {
                out.extend_from_slice(&field.samples(plane, y)[..width]);
            }
        }
        out
    })
}

/// The side that makes a [`SharedPicture`] available. If it goes away early,
/// because of a panic, the rest of the picture is grey and nobody waits for it
/// forever.
pub(crate) struct Publisher {
    picture: Arc<SharedPicture>,
    /// How many chunks are there already.
    published: usize,
    /// What it means if this goes away early.
    damage: Damage,
}

impl Publisher {
    /// `damage` is what it means for the picture to be lost.
    pub fn new(picture: Arc<SharedPicture>, damage: Damage) -> Publisher {
        Publisher {
            picture,
            published: 0,
            damage,
        }
    }

    pub fn picture(&self) -> &Arc<SharedPicture> {
        &self.picture
    }

    /// Publishes the chunks that lie within the first `lines` luma lines.
    pub fn publish(&mut self, planes: &Planes, macroblocks: &[Macroblock], lines: usize) {
        let picture = &*self.picture;
        while let Some(chunk) = picture.chunks.get(self.published) {
            let start = self.published * picture.chunk_lines;
            let next = (start + picture.chunk_lines).min(picture.height);
            let end = (next + picture.overlap).min(picture.height);
            if end > lines {
                break;
            }
            let range = |plane: usize| {
                let (_, shift) = picture.format.shifts(plane);
                let stride = picture.stride(plane);
                (start >> shift) * stride..(end >> shift) * stride
            };
            let part = match planes {
                Planes::Eight(p) => Planes::Eight([0, 1, 2].map(|i| p[i][range(i)].to_vec())),
                Planes::Sixteen(p) => Planes::Sixteen([0, 1, 2].map(|i| p[i][range(i)].to_vec())),
            };
            let width_in_mbs = picture.width / 16;
            let chunk_macroblocks =
                &macroblocks[start / 16 * width_in_mbs..next / 16 * width_in_mbs];
            let value = Chunk {
                planes: part,
                macroblocks: chunk_macroblocks.to_vec(),
            };
            picture.set(chunk, value);
            self.published += 1;
        }
    }

    /// Publishes what is left of the picture.
    pub fn publish_rest(&mut self, planes: Planes, macroblocks: Vec<Macroblock>) {
        if let [chunk] = &self.picture.chunks[..] {
            // No need for copies.
            let value = Chunk {
                planes,
                macroblocks,
            };
            self.picture.set(chunk, value);
            self.published = 1;
        } else {
            self.publish(&planes, &macroblocks, self.picture.height);
        }
    }

    /// Finishes a picture that has no samples, because only its motion is needed.
    pub fn publish_motion(mut self, macroblocks: Vec<Macroblock>, damage: Damage) {
        self.publish_rest(Planes::Eight(Default::default()), macroblocks);
        self.finish(Outcome {
            missing_macroblocks: 0,
            damage,
        });
    }

    pub fn finish(self, outcome: Outcome) {
        self.picture.set(&self.picture.outcome, outcome);
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        if self.picture.is_complete() || Arc::strong_count(&self.picture) == 1 {
            return;
        }
        let size = self.picture.width * self.picture.height;
        let count = size / 256;
        if self.published < self.picture.chunks.len() {
            let planes = Planes::grey(size, self.picture.format);
            self.publish_rest(planes, vec![Macroblock::new(None); count]);
        }
        let outcome = Outcome {
            missing_macroblocks: count,
            damage: self.damage,
        };
        self.picture.set(&self.picture.outcome, outcome);
    }
}
