//! Things that are there one after the other, while other threads wait for them.

use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use crate::pool::let_others_work;

/// A number of parts. None of them changes any more once it is there.
pub(crate) struct Parts<T> {
    parts: Vec<OnceLock<T>>,
    /// For waiting until one of them is there.
    lock: Mutex<()>,
    changed: Condvar,
}

impl<T> Parts<T> {
    /// None of them is there yet.
    pub fn new(count: usize) -> Parts<T> {
        Parts {
            parts: (0..count).map(|_| OnceLock::new()).collect(),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// How many there are going to be.
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    /// Whether one of them is there.
    pub fn has(&self, number: usize) -> bool {
        self.parts[number].get().is_some()
    }

    /// Waits for one of them.
    #[inline]
    pub fn get(&self, number: usize) -> &T {
        let part = &self.parts[number];
        match part.get() {
            Some(part) => part,
            None => self.wait_for(part),
        }
    }

    #[cold]
    fn wait_for<'a>(&'a self, part: &'a OnceLock<T>) -> &'a T {
        let_others_work(|| {
            let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(part) = part.get() {
                    return part;
                }
                let woken = self.changed.wait(guard);
                guard = woken.unwrap_or_else(PoisonError::into_inner);
            }
        })
    }

    pub fn set(&self, number: usize, part: T) {
        if self.parts[number].set(part).is_err() {
            unreachable!("each part is only set once");
        }
        // Whoever has just found the part missing holds the lock until they
        // can be notified.
        drop(self.lock.lock());
        self.changed.notify_all();
    }
}
