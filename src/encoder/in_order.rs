//! Steps that have to come one after the other, although what they need comes from several
//! threads at any time.

use std::collections::BTreeMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Something that changes with each item. The items have numbers, and have to come in that
/// order.
pub(super) struct InOrder<S, T>(Mutex<Progress<S, T>>);

struct Progress<S, T> {
    /// `None` while a thread is at work with it, if that has failed, and at the end.
    state: Option<S>,
    /// The number of the next item.
    next: usize,
    /// Those that are there already.
    items: BTreeMap<usize, T>,
    /// How many items there are going to be, and who gets the state then.
    end: Option<(usize, Sender<S>)>,
}

impl<S, T> InOrder<S, T> {
    /// For any number of items.
    pub fn endless(state: S) -> InOrder<S, T> {
        InOrder::with(state, None)
    }

    /// The receiver gets the state after this number of items. It gets an error if all others
    /// are gone before that.
    pub fn new(state: S, count: usize) -> (InOrder<S, T>, Receiver<S>) {
        let (sender, receiver) = mpsc::channel();
        (InOrder::with(state, Some((count, sender))), receiver)
    }

    fn with(state: S, end: Option<(usize, Sender<S>)>) -> InOrder<S, T> {
        InOrder(Mutex::new(Progress {
            state: Some(state),
            next: 0,
            items: BTreeMap::new(),
            end,
        }))
    }

    /// Adds an item. If no other thread is at work, this one does it for all items that
    /// are next. Otherwise the other one does.
    pub fn add(&self, number: usize, item: T, mut work: impl FnMut(&mut S, T)) {
        let mut progress = self.lock();
        progress.items.insert(number, item);
        let Some(mut state) = progress.state.take() else {
            return;
        };
        loop {
            let next = progress.next;
            let Some(item) = progress.items.remove(&next) else {
                break;
            };
            progress.next += 1;
            drop(progress);
            work(&mut state, item);
            progress = self.lock();
        }
        match &progress.end {
            Some((count, receiver)) if *count == progress.next => {
                // If nobody waits for it any more, something has failed.
                let _ = receiver.send(state);
            }
            _ => progress.state = Some(state),
        }
    }

    /// Nobody works while holding the lock, so a panic does no harm to what is in it.
    fn lock(&self) -> MutexGuard<'_, Progress<S, T>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn items_of_several_threads_come_in_order() {
        const COUNT: usize = 1000;
        let (steps, end) = InOrder::new(Vec::new(), COUNT);
        let shared = Arc::new((steps, AtomicUsize::new(0)));
        for _ in 0..4 {
            let shared = shared.clone();
            thread::spawn(move || {
                let (steps, next) = &*shared;
                loop {
                    // Two at once, the second one first.
                    let number = next.fetch_add(1, Ordering::Relaxed) ^ 1;
                    if number >= COUNT {
                        return;
                    }
                    steps.add(number, number * number, |all, item| all.push(item));
                }
            });
        }
        let all = end.recv().unwrap();
        assert!(all.into_iter().eq((0..COUNT).map(|i| i * i)));
    }

    /// Whoever waits for the result notices.
    #[test]
    fn nothing_is_left_after_a_panic() {
        let (steps, end) = InOrder::new((), 2);
        let steps = Arc::new(steps);
        let other = steps.clone();
        let thread = thread::spawn(move || {
            other.add(0, (), |_, ()| std::panic::resume_unwind(Box::new(())));
        });
        assert!(thread.join().is_err());
        steps.add(1, (), |_, ()| ());
        drop(steps);
        assert!(end.recv().is_err());
    }
}
