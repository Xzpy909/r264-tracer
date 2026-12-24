//! Decoding a whole picture, on this thread or on another one.

use std::panic::{self, AssertUnwindSafe};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use crate::bits::BitReader;
use crate::dpb::Reference;
use crate::error::Result;
use crate::macroblock;
use crate::picture::Picture;
use crate::pps::Pps;
use crate::slice::SliceHeader;
use crate::slice_context::SliceContext;

/// All that is needed to decode the macroblocks of a slice.
pub(crate) struct Slice {
    pub header: SliceHeader,
    pub pps: Arc<Pps>,
    pub context: SliceContext,
    pub rbsp: Vec<u8>,
    /// Position of the slice data in bits.
    pub start: usize,
}

impl Slice {
    pub fn decode(&self, picture: &mut Picture) -> Result<()> {
        let mut reader = BitReader::new(&self.rbsp);
        reader.skip(self.start as u32)?;
        macroblock::decode_slice(picture, &self.header, &self.pps, &self.context, reader)
    }
}

/// A picture whose slices have all arrived.
pub(crate) struct Job {
    pub picture: Picture,
    /// Slices that are not decoded yet.
    pub slices: Vec<Slice>,
    /// Pictures that can help to conceal losses, the best one first.
    pub references: Vec<Reference>,
}

impl Job {
    pub fn run(self) {
        let Job {
            mut picture,
            slices,
            references,
        } = self;
        let first = |slice: &Slice| slice.header.first_mb_in_slice as usize;
        if slices
            .windows(2)
            .all(|pair| first(&pair[0]) < first(&pair[1]))
        {
            picture.publish_early();
        }
        for (i, slice) in slices.iter().enumerate() {
            picture.start_slice(first(slice), slices.get(i + 1).map(first));
            // Errors show in the frame, as missing macroblocks.
            let _ = slice.decode(&mut picture);
        }
        picture.finish(&references);
    }
}

/// Threads that decode pictures.
pub(crate) struct Pool {
    /// `None` only while the pool is being dropped.
    sender: Option<Sender<Job>>,
    threads: Vec<JoinHandle<()>>,
}

impl Pool {
    pub fn new(count: usize) -> Pool {
        let (sender, receiver) = mpsc::channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        let work = |receiver: Arc<Mutex<mpsc::Receiver<Job>>>| {
            move || loop {
                let next = receiver.lock().unwrap_or_else(PoisonError::into_inner);
                let Ok(job) = next.recv() else { return };
                drop(next);
                // After a panic, which would be a bug, the picture is grey.
                // The thread goes on with the next one.
                let _ = panic::catch_unwind(AssertUnwindSafe(|| job.run()));
            }
        };
        Pool {
            sender: Some(sender),
            threads: (0..count)
                .map(|_| thread::spawn(work(receiver.clone())))
                .collect(),
        }
    }

    pub fn size(&self) -> usize {
        self.threads.len()
    }

    /// Jobs start in the order they come in. Each depends on earlier ones only,
    /// so the threads can never all wait for each other.
    pub fn submit(&self, job: Job) {
        if let Some(sender) = &self.sender {
            // Without a thread left, the job is dropped and its picture grey.
            let _ = sender.send(job);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sender = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
