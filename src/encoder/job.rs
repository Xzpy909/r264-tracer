//! Encodes a picture with all threads that there are.
//!
//! [`RowCoder`] makes the decisions for a row of macroblocks. All it needs of the row above
//! is its end, and only a few macroblocks ahead, so several threads can work on rows that
//! follow each other. [`SliceWriter`] and [`Finisher`] then take the rows in order. They do
//! not need each other, and any thread can go on with them. What comes out does not depend
//! on the number of threads.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};

use super::finish::Finisher;
use super::in_order::InOrder;
use super::row::{self, Bottom, Input, Row, RowCoder};
use super::write::SliceWriter;
use crate::pool::{Pool, Work};

/// Something for another thread.
pub(super) type Task = Box<dyn FnOnce() + Send>;

impl Work for Task {
    fn run(self) {
        self();
    }
}

struct Job {
    input: Arc<Input>,
    next: Mutex<Next>,
    writing: InOrder<SliceWriter, Arc<Row>>,
    finishing: InOrder<Finisher, Arc<Row>>,
}

/// The next row that a thread can start with.
struct Next {
    number: usize,
    /// From the one above it.
    above: Option<Receiver<Bottom>>,
}

impl Job {
    /// Works on one row after the other until none is left.
    fn work(&self) {
        let mut coder = RowCoder::new(&self.input);
        while let Some(task) = self.next_row() {
            let number = task.number;
            let Some(row) = coder.run(task) else { return };
            let row = Arc::new(row);
            self.writing
                .add(number, row.clone(), |writer, row| writer.add(&row));
            self.finishing
                .add(number, row, |finisher, row| finisher.add(&row));
        }
    }

    fn next_row(&self) -> Option<row::Task> {
        let mut next = self.next.lock().unwrap_or_else(PoisonError::into_inner);
        let number = next.number;
        if number == self.input.rows {
            return None;
        }
        next.number += 1;
        let above = next.above.take();
        let below = (next.number < self.input.rows).then(|| {
            let (sender, receiver) = mpsc::channel();
            next.above = Some(receiver);
            sender
        });
        Some(row::Task {
            number,
            above,
            below,
        })
    }
}

/// Passes all rows of a picture through `writer` and `finisher`.
pub(super) fn run(
    input: Arc<Input>,
    writer: SliceWriter,
    finisher: Finisher,
    pool: Option<&Pool<Task>>,
) -> (SliceWriter, Finisher) {
    let rows = input.rows;
    let (writing, written) = InOrder::new(writer, rows);
    let (finishing, finished) = InOrder::new(finisher, rows);
    let job = Arc::new(Job {
        input,
        next: Mutex::new(Next {
            number: 0,
            above: None,
        }),
        writing,
        finishing,
    });
    if let Some(pool) = pool {
        for _ in 0..pool.size().min(rows - 1) {
            let job = job.clone();
            pool.submit(Box::new(move || job.work()));
        }
    }
    job.work();
    drop(job);
    // The last rows may still be on other threads. If one of them has failed, which would be a
    // bug, this fails as well.
    let results = written.recv().ok().zip(finished.recv().ok());
    results.expect("a thread of the encoder has failed")
}

/// Does something for each number below `count`. Returns the results in order.
pub(super) fn for_each<T: Send + 'static>(
    count: usize,
    pool: Option<&Pool<Task>>,
    work: impl Fn(usize) -> T + Send + Sync + 'static,
) -> Vec<T> {
    let (sender, receiver) = mpsc::channel();
    let shared = Arc::new((AtomicUsize::new(0), work));
    let run = move |sender: Sender<(usize, T)>| {
        let (next, work) = &*shared;
        loop {
            let number = next.fetch_add(1, Ordering::Relaxed);
            if number >= count {
                return;
            }
            // Nobody needs it if another thread has failed.
            let _ = sender.send((number, work(number)));
        }
    };
    if let Some(pool) = pool {
        for _ in 1..count.min(pool.size() + 1) {
            let (run, sender) = (run.clone(), sender.clone());
            pool.submit(Box::new(move || run(sender)));
        }
    }
    run(sender);
    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for _ in 0..count {
        let (number, result) = receiver.recv().expect("a thread of the encoder has failed");
        results[number] = Some(result);
    }
    results.into_iter().flatten().collect()
}
