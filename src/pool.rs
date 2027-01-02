//! Threads that wait for work.

use std::panic::{self, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

/// Something that a thread can do on its own.
pub(crate) trait Work: Send + 'static {
    fn run(self);
}

pub(crate) struct Pool<W> {
    /// `None` only while the pool is being dropped.
    sender: Option<Sender<W>>,
    threads: Vec<JoinHandle<()>>,
}

impl<W: Work> Pool<W> {
    pub fn new(count: usize) -> Pool<W> {
        let (sender, receiver) = mpsc::channel();
        let receiver = Arc::new(Mutex::new(receiver));
        let work = |receiver: Arc<Mutex<Receiver<W>>>| {
            move || loop {
                let next = receiver.lock().unwrap_or_else(PoisonError::into_inner);
                let Ok(work) = next.recv() else { return };
                drop(next);
                // A panic would be a bug. Whoever waits for the result finds out, and the
                // thread goes on with the next one.
                let _ = panic::catch_unwind(AssertUnwindSafe(|| work.run()));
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

    /// Work starts in the order it comes in. As long as each depends on earlier work only,
    /// the threads can never all wait for each other.
    pub fn submit(&self, work: W) {
        if let Some(sender) = &self.sender {
            // Without a thread left, it is dropped.
            let _ = sender.send(work);
        }
    }
}

impl<W> Drop for Pool<W> {
    fn drop(&mut self) {
        self.sender = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
