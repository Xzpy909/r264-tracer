//! Steps that have to come one after the other, although what they need comes from several
//! threads at any time.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Something that changes with each item. The items have numbers, and have to come in that
/// order.
pub(super) struct InOrder<S, T>(Mutex<Progress<S, T>>);

struct Progress<S, T> {
    /// `None` while a thread is at work with it, and if that has failed.
    state: Option<S>,
    /// The number of the next item.
    next: usize,
    /// Those that are there already.
    items: BTreeMap<usize, T>,
}

impl<S, T> InOrder<S, T> {
    pub fn new(state: S) -> InOrder<S, T> {
        InOrder(Mutex::new(Progress {
            state: Some(state),
            next: 0,
            items: BTreeMap::new(),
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
        progress.state = Some(state);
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
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn items_of_several_threads_come_in_order() {
        const COUNT: usize = 1000;
        let (sender, results) = mpsc::channel();
        let shared = Arc::new((InOrder::new(sender), AtomicUsize::new(0)));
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
                    steps.add(number, number * number, |sender, item| {
                        sender.send(item).unwrap();
                    });
                }
            });
        }
        drop(shared);
        assert!(results.into_iter().eq((0..COUNT).map(|i| i * i)));
    }

    /// Whoever waits for results notices.
    #[test]
    fn nothing_is_left_after_a_panic() {
        let (sender, results) = mpsc::channel::<()>();
        let steps = Arc::new(InOrder::new(sender));
        let other = steps.clone();
        let thread = thread::spawn(move || {
            other.add(0, (), |_, ()| std::panic::resume_unwind(Box::new(())));
        });
        assert!(thread.join().is_err());
        steps.add(1, (), |_, ()| ());
        assert!(results.recv().is_err());
    }
}
