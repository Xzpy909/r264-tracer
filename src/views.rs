//! The views of MVC streams, which show a scene from several cameras at once
//! (Annex H).

use std::sync::Arc;

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::layers::LayerSps;
use crate::nal::ViewHeader;
use crate::sps::Sps;

/// More than any profile for 3D video needs. Each view costs as much memory and
/// time as the first one.
pub(crate) const MAX_VIEWS: usize = 16;

/// A sequence parameter set for the other views or layers (clause 7.3.2.1.3).
pub(crate) struct SubsetSps {
    pub sps: Arc<Sps>,
    /// `None` if it is not for MVC, or for a kind of it that is not supported.
    pub views: Option<Arc<Views>>,
    /// `None` if it is not for SVC.
    pub layers: Option<LayerSps>,
}

/// Which views there are and what they are predicted from
/// (clause H.7.3.2.1.4), in decoding order.
pub(crate) struct Views(Vec<View>);

struct View {
    id: u16,
    /// Places of other views, for either list: first for anchor pictures and
    /// then for others.
    references: [[Vec<usize>; 2]; 2],
}

impl SubsetSps {
    pub fn parse(rbsp: &[u8]) -> Result<SubsetSps> {
        let r = &mut BitReader::new(rbsp);
        let sps = Sps::read(r)?;
        // Scalable Baseline and Scalable High, which only have 4:2:0.
        let layers = match (sps.profile_idc, sps.chroma_array_type()) {
            (83 | 86, 1) => Some(LayerSps::read(r)?),
            _ => None,
        };
        // Multiview High and Stereo High. MFC High has a prediction from
        // converted pictures.
        let views = match sps.profile_idc {
            118 | 128 => {
                r.skip(1)?; // bit_equal_to_one
                Some(Arc::new(Views::parse(r)?))
            }
            _ => None,
        };
        Ok(SubsetSps {
            sps: Arc::new(sps),
            views,
            layers,
        })
    }
}

impl Views {
    fn parse(r: &mut BitReader) -> Result<Views> {
        let count = 1 + r.ue_max(1023, "num_views_minus1")? as usize;
        let read_id = |r: &mut BitReader| Ok(r.ue_max(1023, "view_id")? as u16);
        let ids = (0..count).map(|_| read_id(r)).collect::<Result<Vec<_>>>()?;
        let mut views: Vec<_> = ids
            .iter()
            .map(|&id| View {
                id,
                references: Default::default(),
            })
            .collect();
        for kind in 0..2 {
            for (place, view) in views.iter_mut().enumerate().skip(1) {
                for list in &mut view.references[kind] {
                    for _ in 0..r.ue_max(15, "number of inter-view references")? {
                        let id = read_id(r)?;
                        // It has to be decoded before this one.
                        let found = ids[..place].iter().position(|&other| other == id);
                        list.push(found.ok_or(Error::Invalid("inter-view reference"))?);
                    }
                }
            }
        }
        Ok(Views(views))
    }

    /// The place of a view in decoding order (`VOIdx`).
    pub fn place(&self, view_id: u16) -> Option<usize> {
        self.0.iter().position(|view| view.id == view_id)
    }

    /// The places of the views that a picture can be predicted from, for either
    /// list.
    pub fn references(&self, place: usize, header: ViewHeader) -> &[Vec<usize>; 2] {
        &self.0[place].references[usize::from(!header.is_anchor)]
    }
}
