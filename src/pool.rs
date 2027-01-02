//! Threads that wait for work.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::panic::{self, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

/// How urgent some work is. The lowest one comes first.
pub(crate) type Urgency = (u8, u64);

/// Something that a thread can do on its own.
pub(crate) trait Work: Send + 'static {
    /// This matters if more threads have work than may work at the same time.
    fn urgency(&self) -> Urgency {
        (0, 0)
    }

    fn run(self);
}

pub(crate) struct Pool<W> {
    /// `None` only while the pool is being dropped.
    sender: Option<Sender<W>>,
    threads: Vec<JoinHandle<()>>,
}

impl<W: Work> Pool<W> {
    pub fn new(count: usize) -> Pool<W> {
        Pool::with_others(count, 0)
    }

    /// `count` of the threads can work at the same time, and a number of `others` only while
    /// some of those wait for each other. See [`let_others_work`].
    pub fn with_others(count: usize, others: usize) -> Pool<W> {
        let (sender, receiver) = mpsc::channel();
        let receiver = Arc::new(Mutex::new(receiver));
        let turns = Arc::new(Turns::new(count, count + others));
        let work = |thread: usize, receiver: Arc<Mutex<Receiver<W>>>, turns: Arc<Turns>| {
            move || loop {
                let next = receiver.lock().unwrap_or_else(PoisonError::into_inner);
                let Ok(work) = next.recv() else { return };
                drop(next);
                let turn = Turn {
                    turns: turns.clone(),
                    thread,
                    urgency: work.urgency(),
                };
                turn.take();
                TURN.with(|current| current.replace(Some(turn)));
                // A panic would be a bug. Whoever waits for the result finds out, and the
                // thread goes on with the next one.
                let _ = panic::catch_unwind(AssertUnwindSafe(|| work.run()));
                TURN.with(|current| current.replace(None));
                turns.pass_on();
            }
        };
        Pool {
            sender: Some(sender),
            threads: (0..count + others)
                .map(|thread| thread::spawn(work(thread, receiver.clone(), turns.clone())))
                .collect(),
        }
    }

    pub fn size(&self) -> usize {
        self.threads.len()
    }

    /// Threads take work in the order it comes in. As long as each depends on earlier work only,
    /// they can never all wait for each other.
    pub fn submit(&self, work: W) {
        if let Some(sender) = &self.sender {
            // Without a thread left, it is dropped.
            let _ = sender.send(work);
        }
    }

    /// For giving work to the pool from elsewhere. Its threads wait for more until all of these
    /// are gone as well, so they have to go before the pool.
    #[cfg(feature = "unstable-encoder")]
    pub fn entrance(&self) -> Option<Sender<W>> {
        self.sender.clone()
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

/// Decides which threads may work.
struct Turns {
    state: Mutex<TurnState>,
    /// One for each thread, to tell it that it is its turn.
    called: Vec<Condvar>,
}

struct TurnState {
    /// How many more may work.
    free: usize,
    /// The threads that wait for their turn.
    waiting: BTreeSet<(Urgency, usize)>,
}

impl Turns {
    fn new(free: usize, threads: usize) -> Turns {
        Turns {
            state: Mutex::new(TurnState {
                free,
                waiting: BTreeSet::new(),
            }),
            called: (0..threads).map(|_| Condvar::new()).collect(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, TurnState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Lets another thread work in place of this one.
    fn pass_on(&self) {
        let mut state = self.lock();
        match state.waiting.pop_first() {
            Some((_, thread)) => self.called[thread].notify_one(),
            None => state.free += 1,
        }
    }
}

/// The right of a thread to work.
#[derive(Clone)]
struct Turn {
    turns: Arc<Turns>,
    thread: usize,
    urgency: Urgency,
}

impl Turn {
    /// Waits until it is its turn.
    fn take(&self) {
        let mut state = self.turns.lock();
        if state.free > 0 {
            state.free -= 1;
            return;
        }
        let this = (self.urgency, self.thread);
        state.waiting.insert(this);
        // Whoever passes on a turn takes it out.
        while state.waiting.contains(&this) {
            let woken = self.turns.called[self.thread].wait(state);
            state = woken.unwrap_or_else(PoisonError::into_inner);
        }
    }
}

thread_local! {
    /// That of the current thread while it works, if it belongs to a pool.
    static TURN: RefCell<Option<Turn>> = const { RefCell::new(None) };
}

/// Waits for something that another thread does. Meanwhile, one more of the same pool may work.
pub(crate) fn let_others_work<T>(wait: impl FnOnce() -> T) -> T {
    let turn = TURN.with(|turn| turn.borrow().clone());
    if let Some(turn) = &turn {
        turn.turns.pass_on();
    }
    let result = wait();
    if let Some(turn) = &turn {
        turn.take();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parts::Parts;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Step {
        number: usize,
        shared: Arc<Shared>,
    }

    /// Each step waits for the next one.
    struct Shared {
        parts: Parts<usize>,
        at_work: AtomicUsize,
        most: AtomicUsize,
    }

    impl Work for Step {
        fn urgency(&self) -> Urgency {
            (0, self.number as u64)
        }

        fn run(self) {
            let Shared {
                parts,
                at_work,
                most,
            } = &*self.shared;
            let start = || {
                let now = at_work.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
            };
            let stop = || at_work.fetch_sub(1, Ordering::SeqCst);
            start();
            let mut value = 1;
            if self.number + 1 < parts.len() {
                stop();
                value += parts.get(self.number + 1);
                start();
            }
            parts.set(self.number, value);
            stop();
        }
    }

    /// With two threads alone, both would wait forever.
    #[test]
    fn threads_that_wait_let_others_work() {
        const COUNT: usize = 10;
        let pool = Pool::with_others(2, COUNT - 2);
        let shared = Arc::new(Shared {
            parts: Parts::new(COUNT),
            at_work: AtomicUsize::new(0),
            most: AtomicUsize::new(0),
        });
        for number in 0..COUNT {
            pool.submit(Step {
                number,
                shared: shared.clone(),
            });
        }
        assert_eq!(*shared.parts.get(0), COUNT);
        drop(pool);
        assert!(shared.most.load(Ordering::SeqCst) <= 2);
    }
}
