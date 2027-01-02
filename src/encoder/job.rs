//! Encodes a picture on a single thread, while others do the same with those before and after
//! it. What it needs of earlier pictures may not be there yet. Then it waits.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};

use super::approximate::exp2;
use super::bits::write_nal;
use super::cabac::CabacEncoder;
use super::cavlc::CavlcEncoder;
use super::clean::clean;
use super::finish::Finisher;
use super::headers::{PPS_HEADER, SPS_HEADER, SliceKind};
use super::lookahead::Role;
use super::planner::Planned;
use super::references::Ties;
use super::row::{Input, RowCoder};
use super::syntax::Entropy;
use super::weights::choose_weights;
use super::write::SliceWriter;
use super::{Common, StreamFormat, role_offset};
use crate::dpb::{Dpb, OrderCount};
use crate::macroblock::slice_contexts;
use crate::nal::NalUnit;
use crate::pool::{Urgency, Work, let_others_work};
use crate::slice::SliceHeader;
use crate::slice_context::SliceContext;

/// Something for another thread.
pub(super) struct Task {
    urgency: Urgency,
    work: Box<dyn FnOnce() + Send>,
}

impl Task {
    /// Pictures can only start after they are planned, so that comes first.
    pub fn planning(work: impl FnOnce() + Send + 'static) -> Task {
        Task {
            urgency: (0, 0),
            work: Box::new(work),
        }
    }

    /// For the picture with a number in decoding order. Most others wait for those that are not
    /// B-frames.
    pub fn picture(number: u64, role: Role, work: impl FnOnce() + Send + 'static) -> Task {
        let level = match role {
            Role::Key | Role::P => 1,
            Role::BReference | Role::B => 2,
        };
        Task {
            urgency: (level, number),
            work: Box::new(work),
        }
    }
}

impl Work for Task {
    fn urgency(&self) -> Urgency {
        self.urgency
    }

    fn run(self) {
        (self.work)();
    }
}

/// Does something for each number below `count`, with the help of other threads if there are any.
/// Returns the results in order.
pub(super) fn for_each<T: Send + 'static>(
    count: usize,
    others: Option<&Sender<Task>>,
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
    if let Some(others) = others {
        for _ in 1..count {
            let (run, sender) = (run.clone(), sender.clone());
            // They only help. If they are gone, this thread does all of it.
            let _ = others.send(Task::planning(move || run(sender)));
        }
    }
    run(sender);
    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for _ in 0..count {
        let result = receiver.try_recv().ok();
        let result = result.or_else(|| let_others_work(|| receiver.recv().ok()));
        let (number, result) = result.expect("a thread of the encoder has failed");
        results[number] = Some(result);
    }
    results.into_iter().flatten().collect()
}

/// A picture to encode, after all decisions that depend on those before it.
pub(super) struct Job {
    pub common: Arc<Common>,
    pub planned: Arc<Planned>,
    /// Without what the role adds.
    pub quantizer: f64,
    pub ties: Ties,
    /// Whether nobody needs it any more.
    pub is_cancelled: Arc<AtomicBool>,
}

impl Job {
    /// Returns the data of the packet, unless the picture is not needed any more.
    pub fn run(self) -> Option<Vec<u8>> {
        let Job {
            common,
            planned,
            quantizer,
            ties,
            is_cancelled,
        } = self;
        let Ties {
            mut start,
            lists,
            images,
            output,
            ..
        } = ties;
        let is_cancelled = || is_cancelled.load(Ordering::Relaxed);
        if is_cancelled() {
            return None;
        }
        let settings = &common.settings;
        let format = settings.stream_format;
        let mut data = Vec::new();
        if planned.role == Role::Key && format == StreamFormat::StartCodes {
            write_nal(&mut data, format, SPS_HEADER, &common.headers.sps);
            write_nal(&mut data, format, PPS_HEADER, &common.headers.pps);
        }

        let (width, height) = common.size;
        let mut source = planned.planes.clone();
        if !planned.others.is_empty() {
            let step = 0.625 * exp2(quantizer as f32 / 6.0);
            let cleaned = clean(&source, &planned.others, (width, height), step);
            source = cleaned.map_or(source, Arc::new);
        }
        if let SliceKind::P { weights, .. } = &mut start.kind {
            let graded = (source.clone(), planned.brightness);
            *weights = (!images.is_empty()).then(|| choose_weights(&graded, &images, width * 16));
        }
        let base = quantizer as f32 + role_offset(planned.role);
        let qp = |offset: f32| (base + offset).round().clamp(0.0, 51.0) as u8;
        let offsets = planned.offsets.iter();
        let qps: Vec<u8> = match settings.is_even() {
            true => offsets.map(|_| qp(0.0)).collect(),
            false => offsets.map(|&offset| qp(offset)).collect(),
        };
        let sum: usize = qps.iter().map(|&qp| usize::from(qp)).sum();
        start.qp = (sum / qps.len()) as u8;

        // The decoder's view of the picture, which deblocking needs.
        let nal = [&[start.nal_header()], &*start.write().finish()].concat();
        let nal = NalUnit::parse(&nal).expect("the encoder writes valid headers");
        let header = SliceHeader::parse(&nal, &common.sps, &common.pps);
        let (header, _) = header.expect("the encoder writes valid headers");
        let (_, trust) = Dpb::default().start_picture(&common.sps, &header, None, None);
        let order = start.order as i32;
        let order_count = OrderCount {
            top: order,
            bottom: order,
        };
        let references = [0, 1].map(|list: usize| {
            let origins = lists[list].iter();
            origins
                .map(|origin| Some(origin.reference.clone()))
                .collect()
        });
        let context = SliceContext::new(&common.sps, &common.pps, &header, references, order_count);

        let input = Input {
            common: common.clone(),
            header,
            started: (order_count, trust),
            source,
            context,
            references: lists,
            qps,
            hints: planned.hints.clone(),
        };
        let writer = start.write();
        let entropy = match common.headers.has_cabac {
            true => {
                let contexts = slice_contexts(&input.header);
                Entropy::Cabac(CabacEncoder::new(writer.align_with_ones(), contexts))
            }
            false => Entropy::Cavlc(CavlcEncoder::new(writer, input.has_8x8())),
        };
        let mut finisher = output.map(|output| {
            let mut picture = input.two_rows();
            picture.add_slice(&input.header, &common.pps);
            Finisher::new(picture, height, output)
        });
        let mut coder = RowCoder::new(&input);
        let mut writer = SliceWriter::new(&input, entropy, start.qp);
        for row in 0..height {
            if is_cancelled() {
                return None;
            }
            coder.start_row(row);
            writer.start_row(row);
            for x in 0..width {
                let coded = coder.macroblock(x);
                if !writer.add(x, &coded) {
                    let fits = writer.add(x, &coder.stored_instead(x));
                    debug_assert!(fits, "I_PCM is small enough");
                }
            }
            if let Some(finisher) = &mut finisher {
                finisher.add(&coder, &writer);
            }
        }
        if let Some(finisher) = finisher {
            finisher.finish();
        }
        write_nal(&mut data, format, start.nal_header(), &writer.finish());
        Some(data)
    }
}
